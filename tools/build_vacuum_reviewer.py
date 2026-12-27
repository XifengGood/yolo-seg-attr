"""Export all bubble_bag crops + an interactive local HTML gallery to re-label vacuum_bag.

Output:
  tools/vacuum_review/crops/*.jpg   cropped bubble_bag instances with polygon contour
  tools/vacuum_review/index.html    standalone browser UI (click / Shift+click, auto-save, export vacuum_ids.json)

Usage:
  .\\.env\\python.exe tools\\build_vacuum_reviewer.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tools" / "vacuum_review"
CROP_DIR = OUT_DIR / "crops"

SOURCES = {
    "2d-安庆-402张": "aq",
    "2d新规则-长兴-785张": "cx",
    "3d转2d-545": "d3",
    "nc-91张": "nc",
}


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read {path}")
    return img


def poly_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def extract_feature(crop_bgr: np.ndarray, mask: np.ndarray, area_ratio: float, aspect: float) -> np.ndarray:
    """Compact visual descriptor (color + texture + size) so vacuum bags cluster together."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    m = mask > 0
    if m.sum() < 10:
        m = np.ones(mask.shape, dtype=bool)
    bgr_mean = crop_bgr[m].mean(axis=0) / 255.0
    bgr_std = crop_bgr[m].std(axis=0) / 255.0
    hsv_mean = hsv[m].mean(axis=0) / np.array([180.0, 255.0, 255.0])
    hsv_std = hsv[m].std(axis=0) / np.array([180.0, 255.0, 255.0])
    # Edge density inside mask (vacuum bags often have distinctive glossy creases)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float((edges[m] > 0).mean())
    return np.concatenate([
        bgr_mean, bgr_std, hsv_mean, hsv_std,
        [edge_density, min(area_ratio * 10.0, 3.0), min(aspect, 4.0) / 4.0],
    ]).astype(np.float32)


def main():
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    for old in CROP_DIR.glob("*.jpg"):
        old.unlink()

    items = []
    feats = []

    for dir_name, prefix in SOURCES.items():
        src_dir = ROOT / dir_name
        jf = list(src_dir.rglob("annotations/*.json"))[0]
        img_dir = jf.parent.parent / "images" / "Train"
        d = json.loads(jf.read_text(encoding="utf-8"))
        cat_name = {c["id"]: c["name"] for c in d["categories"]}
        im_map = {im["id"]: im for im in d["images"]}

        anns_by_img = defaultdict(list)
        for a in d["annotations"]:
            cname = cat_name.get(a["category_id"])
            if cname in ("bubble_bag", "bag", "box_in_bag"):
                anns_by_img[a["image_id"]].append((a, cname))

        for img_id, anns in anns_by_img.items():
            im_info = im_map[img_id]
            img_path = img_dir / im_info["file_name"]
            img = imread_unicode(img_path)
            h, w = img.shape[:2]

            for a, cname in anns:
                polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in a["segmentation"] if len(p) >= 6]
                if not polys:
                    continue
                poly = max(polys, key=poly_area)
                poly[:, 0] = poly[:, 0].clip(0, w - 1)
                poly[:, 1] = poly[:, 1].clip(0, h - 1)

                x0, y0 = poly.min(axis=0)
                x1, y1 = poly.max(axis=0)
                bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
                pad_x, pad_y = bw * 0.18 + 12, bh * 0.18 + 12
                cx0, cy0 = max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y))
                cx1, cy1 = min(w, int(x1 + pad_x)), min(h, int(y1 + pad_y))

                crop = img[cy0:cy1, cx0:cx1].copy()
                local_poly = (poly - np.array([cx0, cy0])).astype(np.int32)

                mask = np.zeros(crop.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [local_poly], 255)
                area_ratio = poly_area(poly) / float(w * h)
                aspect = max(bw / bh, bh / bw)
                feat = extract_feature(crop, mask, area_ratio, aspect)

                # Draw crisp contour so target instance is unambiguous in dense scenes
                cv2.polylines(crop, [local_poly], True, (0, 255, 120), 2, cv2.LINE_AA)

                # Resize to fit 256x256 thumbnail
                ch, cw = crop.shape[:2]
                scale = min(256.0 / max(ch, cw), 1.0)
                if scale < 1.0:
                    crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)

                key = f"{prefix}|{im_info['file_name']}|{a['id']}"
                items.append({
                    "key": key,
                    "src": prefix,
                    "orig_cls": "bag" if cname == "box_in_bag" else cname,
                    "file": im_info["file_name"],
                    "ann_id": int(a["id"]),
                    "w": int(round(bw)),
                    "h": int(round(bh)),
                    "crop": crop,
                })
                feats.append(feat)

    # Cluster with k-means (k=12) + sort clusters & within-cluster by 1st PC so similar vacuum bags sit side-by-side
    X = np.stack(feats, axis=0)
    X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
    k = min(20, len(items))
    _, labels, centers = cv2.kmeans(
        X_norm, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1.0), 8, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.reshape(-1)
    # Order clusters by mean area/brightness so glossy/large vacuum bags group cleanly
    cluster_order = sorted(range(k), key=lambda c: float(centers[c, -2]), reverse=True)
    cluster_rank = {c: r for r, c in enumerate(cluster_order)}

    # Sort items by (cluster_rank, distance to cluster center)
    order = sorted(
        range(len(items)),
        key=lambda i: (cluster_rank[int(labels[i])], float(np.linalg.norm(X_norm[i] - centers[int(labels[i])]))),
    )

    manifest = []
    for idx, orig_i in enumerate(order):
        it = items[orig_i]
        fname = f"{idx:04d}_{it['src']}_{it['ann_id']}.jpg"
        cv2.imwrite(str(CROP_DIR / fname), it["crop"], [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        manifest.append({
            "idx": idx,
            "key": it["key"],
            "src": it["src"],
            "orig_cls": it["orig_cls"],
            "file": it["file"],
            "ann_id": it["ann_id"],
            "size": f"{it['w']}x{it['h']}",
            "cluster": cluster_rank[int(labels[orig_i])],
            "img": f"crops/{fname}",
        })

    html = HTML_TEMPLATE.replace("__MANIFEST_JSON__", json.dumps(manifest, ensure_ascii=False))
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"Exported {len(manifest)} bag+bubble_bag crops -> {OUT_DIR / 'index.html'}")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>vacuum_bag 快速筛选工具 (bubble_bag + bag)</title>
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
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(185px, 1fr)); gap: 10px; padding: 14px; }
  .card { background: #1e222a; border: 2px solid #2b303c; border-radius: 8px; overflow: hidden; cursor: pointer; position: relative; transition: transform 0.08s, border-color 0.08s; user-select: none; }
  .card:hover { border-color: #5b667d; transform: translateY(-1px); }
  .card.selected { border-color: #ff6b00; box-shadow: 0 0 0 2px rgba(255, 107, 0, 0.35); background: #2d1f16; }
  .card .img-wrap { width: 100%; height: 170px; display: flex; align-items: center; justify-content: center; background: #0f1115; overflow: hidden; }
  .card img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }
  .card .meta { padding: 6px 8px; font-size: 11px; color: #9aa4b2; display: flex; justify-content: space-between; }
  .badge { position: absolute; top: 6px; right: 6px; background: #ff6b00; color: #fff; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 4px; display: none; }
  .card.selected .badge { display: block; }
  .src-tag { position: absolute; top: 6px; left: 6px; background: rgba(0,0,0,0.68); color: #d8dee9; font-size: 11px; padding: 2px 6px; border-radius: 4px; }
</style>
</head>
<body>
<header>
  <h1>vacuum_bag 筛选</h1>
  <span class="stat">已选真空件: <b id="cnt">0</b> / <span id="tot">0</span></span>
  <select id="clsFilter">
    <option value="all">全部原类别 (bubble_bag + bag)</option>
    <option value="bubble_bag">仅原 bubble_bag</option>
    <option value="bag">仅原 bag</option>
  </select>
  <select id="srcFilter">
    <option value="all">全部来源</option>
    <option value="aq">aq (安庆)</option>
    <option value="cx">cx (长兴)</option>
    <option value="d3">d3 (3d转2d)</option>
    <option value="nc">nc</option>
  </select>
  <select id="selFilter">
    <option value="all">显示全部</option>
    <option value="selected">仅看已选 (vacuum_bag)</option>
    <option value="unselected">仅看未选 (bubble_bag)</option>
  </select>
  <select id="sizeSel">
    <option value="185">中等卡片</option>
    <option value="140">小卡片(更快)</option>
    <option value="250">大卡片</option>
  </select>
  <button id="importBtn">导入已有 JSON</button>
  <input type="file" id="fileInput" accept=".json" style="display:none" />
  <button id="clearBtn">清空当前页已选</button>
  <button class="primary" id="exportBtn">导出 vacuum_ids.json</button>
  <div class="hint">操作提示：点击卡片切换 vacuum_bag；按住 <b>Shift + 点击</b> 可批量连选区间（相似外观已自动聚在一起）；勾选进度自动保存在浏览器本地。导出后保存到项目 <code>data/vacuum_ids.json</code> 即可。</div>
</header>
<div class="grid" id="grid"></div>

<script>
const MANIFEST = __MANIFEST_JSON__;
const STORAGE_KEY = "vacuum_bag_selected_v1";
let selected = new Set(JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]"));
let lastClickedVisibleIdx = null;
let visibleItems = [];

const grid = document.getElementById("grid");
const cntEl = document.getElementById("cnt");
const totEl = document.getElementById("tot");
const clsFilter = document.getElementById("clsFilter");
const srcFilter = document.getElementById("srcFilter");
const selFilter = document.getElementById("selFilter");
const sizeSel = document.getElementById("sizeSel");

totEl.textContent = MANIFEST.length;

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify([...selected]));
  cntEl.textContent = selected.size;
}

function render() {
  const cf = clsFilter.value;
  const sf = srcFilter.value;
  const self = selFilter.value;
  visibleItems = MANIFEST.filter(it => {
    if (cf !== "all" && it.orig_cls !== cf) return false;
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
      <span class="src-tag">${it.src} · ${it.orig_cls} · G${it.cluster}</span>
      <span class="badge">VACUUM</span>
      <div class="img-wrap"><img loading="lazy" src="${it.img}" /></div>
      <div class="meta"><span>#${it.idx} (id:${it.ann_id})</span><span>${it.size}</span></div>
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

clsFilter.onchange = () => { lastClickedVisibleIdx = null; render(); };
srcFilter.onchange = () => { lastClickedVisibleIdx = null; render(); };
selFilter.onchange = () => { lastClickedVisibleIdx = null; render(); };
sizeSel.onchange = render;

document.getElementById("clearBtn").onclick = () => {
  if (!confirm(`确定清空当前筛选视图下的已选项吗？`)) return;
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
      alert(`已导入 ${selected.size} 条 vacuum_bag 记录`);
    } catch (err) {
      alert("JSON 解析失败: " + err);
    }
  };
  reader.readAsText(f);
};

document.getElementById("exportBtn").onclick = () => {
  const payload = {
    new_class: "vacuum_bag",
    count: selected.size,
    total_bubble_bag_reviewed: MANIFEST.length,
    vacuum_keys: [...selected].sort(),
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
