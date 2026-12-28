"""Export all `material_type == "bubble"` crops from `data/stage2_5src/manifest.jsonl`
into an interactive HTML gallery so vacuum-packed bags can be clicked/Shift-clicked
and exported as `data/stage2_5src/vacuum_ids.json`.

Similar visual appearances (glossy creases, color, aspect ratio) are clustered via
k-means so vacuum bags sit next to each other for fast batch selection.

Usage:
  python3 tools/build_stage2_vacuum_reviewer.py
  python3 tools/build_stage2_vacuum_reviewer.py --materials bubble plastic
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def extract_feature(crop_bgr: np.ndarray, mask: np.ndarray, area_ratio: float, aspect: float) -> np.ndarray:
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    m = mask > 0
    if m.sum() < 10:
        m = np.ones(mask.shape, dtype=bool)
    bgr_mean = crop_bgr[m].mean(axis=0) / 255.0
    bgr_std = crop_bgr[m].std(axis=0) / 255.0
    hsv_mean = hsv[m].mean(axis=0) / np.array([180.0, 255.0, 255.0])
    hsv_std = hsv[m].std(axis=0) / np.array([180.0, 255.0, 255.0])
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float((edges[m] > 0).mean())
    return np.concatenate([
        bgr_mean, bgr_std, hsv_mean, hsv_std,
        [edge_density, min(area_ratio * 10.0, 3.0), min(aspect, 4.0) / 4.0],
    ]).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "stage2_5src" / "manifest.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "stage2_5src" / "vacuum_review"))
    ap.add_argument("--materials", nargs="+", default=["bubble"], help="Material types to include (default: bubble)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    crop_dir = out_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for old in crop_dir.glob("*.jpg"):
        old.unlink()

    allowed = set(args.materials) | {"vacuum"}
    by_img: dict[str, list[dict]] = defaultdict(list)
    with Path(args.manifest).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["attributes"]["material_type"] in allowed:
                by_img[r["image_path"]].append(r)

    items = []
    feats = []
    preselected = []

    for rel_img, recs in sorted(by_img.items()):
        img = cv2.imread(str(ROOT / rel_img))
        if img is None:
            raise RuntimeError(f"Failed to read {ROOT / rel_img}")
        h, w = img.shape[:2]

        for r in recs:
            poly = np.asarray(r["polygon"], dtype=np.float64).reshape(-1, 2)
            poly[:, 0] = poly[:, 0].clip(0, w - 1)
            poly[:, 1] = poly[:, 1].clip(0, h - 1)
            x0, y0 = poly.min(axis=0)
            x1, y1 = poly.max(axis=0)
            bw, bh = max(float(x1 - x0), 1.0), max(float(y1 - y0), 1.0)
            pad_x, pad_y = bw * 0.18 + 12.0, bh * 0.18 + 12.0
            cx0, cy0 = max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y))
            cx1, cy1 = min(w, int(x1 + pad_x)), min(h, int(y1 + pad_y))

            crop = img[cy0:cy1, cx0:cx1].copy()
            local_poly = np.round(poly - np.array([cx0, cy0])).astype(np.int32)
            mask = np.zeros(crop.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [local_poly], 255)
            area_ratio = float(r["area"]) / float(w * h)
            aspect = max(bw / bh, bh / bw)
            feat = extract_feature(crop, mask, area_ratio, aspect)

            cv2.polylines(crop, [local_poly], True, (0, 255, 120), 2, cv2.LINE_AA)
            ch, cw = crop.shape[:2]
            scale = min(256.0 / max(ch, cw), 1.0)
            if scale < 1.0:
                crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)

            key = r.get("vacuum_key") or f"{r['source']}|{Path(r['image_path']).name}|{r['orig_ann_id']}"
            if r["attributes"]["material_type"] == "vacuum":
                preselected.append(key)
            items.append({
                "id": int(r["id"]),
                "key": key,
                "src": r["source"],
                "mat": r["attributes"]["material_type"],
                "pkg": r["attributes"]["package_type"],
                "ann_id": int(r["orig_ann_id"]),
                "size": f"{int(round(bw))}x{int(round(bh))}",
                "crop": crop,
            })
            feats.append(feat)

    X = np.stack(feats, axis=0)
    X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
    k = min(16, len(items))
    _, labels, centers = cv2.kmeans(
        X_norm, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1.0), 8, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.reshape(-1)
    cluster_order = sorted(range(k), key=lambda c: float(centers[c, -2]), reverse=True)
    cluster_rank = {c: r for r, c in enumerate(cluster_order)}
    order = sorted(
        range(len(items)),
        key=lambda i: (cluster_rank[int(labels[i])], float(np.linalg.norm(X_norm[i] - centers[int(labels[i])]))),
    )

    manifest = []
    for idx, orig_i in enumerate(order):
        it = items[orig_i]
        fname = f"{idx:04d}_{it['src']}_id{it['id']}.jpg"
        cv2.imwrite(str(crop_dir / fname), it["crop"], [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        manifest.append({
            "idx": idx,
            "id": it["id"],
            "key": it["key"],
            "src": it["src"],
            "mat": it["mat"],
            "pkg": it["pkg"],
            "ann_id": it["ann_id"],
            "size": it["size"],
            "cluster": cluster_rank[int(labels[orig_i])],
            "img": f"crops/{fname}",
        })

    html_out = (
        HTML_TEMPLATE
        .replace("__MANIFEST_JSON__", json.dumps(manifest, ensure_ascii=False))
        .replace("__PRESELECTED_JSON__", json.dumps(preselected, ensure_ascii=False))
    )
    (out_dir / "index.html").write_text(html_out, encoding="utf-8")
    print(f"Exported {len(manifest)} crops ({', '.join(args.materials)}) -> {out_dir / 'index.html'}")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>Stage 2 Bubble → Vacuum 筛选工具</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; background: #14161a; color: #e6e8ec; }
  header { position: sticky; top: 0; z-index: 100; background: #1d2027; border-bottom: 1px solid #2e3340; padding: 10px 16px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  header h1 { font-size: 16px; margin: 0 8px 0 0; color: #fff; }
  .stat { font-size: 13px; color: #9aa4b2; background: #262b35; padding: 5px 10px; border-radius: 6px; }
  .stat b { color: #ff8a3d; }
  button, select { background: #2a303d; color: #e6e8ec; border: 1px solid #3c4456; border-radius: 6px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
  button:hover, select:hover { background: #363e4f; }
  button.primary { background: #e85d04; border-color: #f48c06; color: #fff; font-weight: 600; }
  button.primary:hover { background: #f48c06; }
  .hint { width: 100%; font-size: 12px; color: #8c96a6; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 10px; padding: 14px; }
  .card { background: #1e222a; border: 2px solid #2b303c; border-radius: 8px; overflow: hidden; cursor: pointer; position: relative; transition: transform 0.08s, border-color 0.08s; user-select: none; }
  .card:hover { border-color: #5b667d; transform: translateY(-1px); }
  .card.selected { border-color: #ff6b00; box-shadow: 0 0 0 2px rgba(255, 107, 0, 0.35); background: #2d1f16; }
  .card .img-wrap { width: 100%; height: 185px; display: flex; align-items: center; justify-content: center; background: #0f1115; overflow: hidden; }
  .card img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }
  .card .meta { padding: 6px 8px; font-size: 11px; color: #9aa4b2; display: flex; justify-content: space-between; }
  .badge { position: absolute; top: 6px; right: 6px; background: #ff6b00; color: #fff; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 4px; display: none; }
  .card.selected .badge { display: block; }
  .src-tag { position: absolute; top: 6px; left: 6px; background: rgba(0,0,0,0.72); color: #d8dee9; font-size: 11px; padding: 2px 6px; border-radius: 4px; }
</style>
</head>
<body>
<header>
  <h1>Bubble → Vacuum 筛选</h1>
  <span class="stat">已选 vacuum: <b id="cnt">0</b> / <span id="tot">0</span></span>
  <select id="srcFilter">
    <option value="all">全部来源 (5源)</option>
    <option value="bs">bs (601)</option>
    <option value="aq">aq (安庆)</option>
    <option value="cx">cx (长兴)</option>
    <option value="d3">d3 (3d转2d)</option>
    <option value="nc">nc (91)</option>
  </select>
  <select id="selFilter">
    <option value="all">显示全部</option>
    <option value="selected">仅看已选 (vacuum)</option>
    <option value="unselected">仅看未选 (bubble)</option>
  </select>
  <select id="sizeSel">
    <option value="195">中等卡片</option>
    <option value="150">小卡片(更快)</option>
    <option value="260">大卡片</option>
  </select>
  <button id="importBtn">导入 JSON</button>
  <input type="file" id="fileInput" accept=".json" style="display:none" />
  <button id="clearBtn">清空当前页</button>
  <button class="primary" id="exportBtn">导出 vacuum_ids.json</button>
  <div class="hint">操作：点击卡片标为 <b>vacuum</b>；按住 <b>Shift + 点击</b> 可区间连选（外观相似的已自动聚在一起）；进度自动保存在浏览器。完成后导出保存到 <code>data/stage2_5src/vacuum_ids.json</code> 即可一键更新数据集。</div>
</header>
<div class="grid" id="grid"></div>

<script>
const MANIFEST = __MANIFEST_JSON__;
const PRESELECTED = __PRESELECTED_JSON__;
const STORAGE_KEY = "stage2_5src_vacuum_v1";
const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
let selected = new Set(saved !== null ? saved : PRESELECTED);
let lastClickedVisibleIdx = null;
let visibleItems = [];

const grid = document.getElementById("grid");
const cntEl = document.getElementById("cnt");
const totEl = document.getElementById("tot");
const srcFilter = document.getElementById("srcFilter");
const selFilter = document.getElementById("selFilter");
const sizeSel = document.getElementById("sizeSel");

totEl.textContent = MANIFEST.length;

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify([...selected]));
  cntEl.textContent = selected.size;
}

function render() {
  const sf = srcFilter.value;
  const self = selFilter.value;
  visibleItems = MANIFEST.filter(it => {
    if (sf !== "all" && it.src !== sf) return false;
    const isSel = selected.has(it.key);
    if (self === "selected" && !isSel) return false;
    if (self === "unselected" && isSel) return false;
    return true;
  });

  grid.style.gridTemplateColumns = `repeat(auto-fill, minmax(${sizeSel.value}px, 1fr))`;
  const frag = document.createDocumentFragment();
  visibleItems.forEach((it, vIdx) => {
    const card = document.createElement("div");
    card.className = "card" + (selected.has(it.key) ? " selected" : "");
    card.dataset.vidx = vIdx;
    card.innerHTML = `
      <span class="src-tag">${it.src} · ${it.pkg} · G${it.cluster}</span>
      <span class="badge">VACUUM</span>
      <div class="img-wrap"><img loading="lazy" src="${it.img}" /></div>
      <div class="meta"><span>id:${it.id} (ann:${it.ann_id})</span><span>${it.size}</span></div>
    `;
    card.addEventListener("click", (e) => {
      const targetState = !selected.has(it.key);
      if (e.shiftKey && lastClickedVisibleIdx !== null) {
        const a = Math.min(lastClickedVisibleIdx, vIdx);
        const b = Math.max(lastClickedVisibleIdx, vIdx);
        for (let i = a; i <= b; i++) {
          const k = visibleItems[i].key;
          if (targetState) selected.add(k); else selected.delete(k);
        }
        save();
        render();
      } else {
        if (targetState) selected.add(it.key); else selected.delete(it.key);
        card.classList.toggle("selected", targetState);
        save();
      }
      lastClickedVisibleIdx = vIdx;
    });
    frag.appendChild(card);
  });
  grid.innerHTML = "";
  grid.appendChild(frag);
  cntEl.textContent = selected.size;
}

srcFilter.onchange = () => { lastClickedVisibleIdx = null; render(); };
selFilter.onchange = () => { lastClickedVisibleIdx = null; render(); };
sizeSel.onchange = render;

document.getElementById("clearBtn").onclick = () => {
  if (!confirm("确定清空当前筛选视图下的已选项吗？")) return;
  visibleItems.forEach(it => selected.delete(it.key));
  save();
  render();
};

document.getElementById("importBtn").onclick = () => document.getElementById("fileInput").click();
document.getElementById("fileInput").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const data = JSON.parse(reader.result);
      const arr = Array.isArray(data) ? data : (data.vacuum_keys || []);
      selected = new Set(arr);
      save();
      render();
      alert(`已导入 ${selected.size} 条 vacuum 记录`);
    } catch (err) {
      alert("JSON 解析失败: " + err);
    }
  };
  reader.readAsText(f);
};

document.getElementById("exportBtn").onclick = () => {
  const keyToId = new Map(MANIFEST.map(m => [m.key, m.id]));
  const keys = [...selected].sort();
  const ids = keys.map(k => keyToId.get(k)).filter(v => v !== undefined).sort((a, b) => a - b);
  const payload = {
    material_type: "vacuum",
    count: keys.length,
    total_reviewed: MANIFEST.length,
    vacuum_keys: keys,
    vacuum_ids: ids,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "vacuum_ids.json";
  a.click();
};

render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
