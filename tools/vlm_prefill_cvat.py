"""Resumable dual-view VLM auto-prefill tool for CVAT 1.1 XML (`package` + 6 attributes).

Generates a 768x384 dual-view crop per instance:
  - Left  (384x384): context crop (+35% margin, min 40px) with target polygon in RED
  - Right (384x384): tight close-up crop (+8% margin, clean edges for texture inspection)

Supported backends:
  - openai : zero-dependency stdlib urllib client for Ollama / vLLM / LM Studio / OpenAI-compatible APIs
  - hf     : local HuggingFace Qwen2.5-VL (requires torch + transformers)
  - dry-run: offline pipeline check; saves dual-view crops and echoes existing attributes (conf=0.90)

Examples:
  # Offline dry-run check
  .\\.env\\python.exe tools\\vlm_prefill_cvat.py --xml data\\cvat_prefill\\nc\\annotations.xml ^
      --img-dir raw\\nc-91张\\images\\Train --out-xml data\\cvat_prefill\\nc\\dry.xml ^
      --backend dry-run --limit 12

  # Local Ollama (qwen2.5vl:7b)
  .\\.env\\python.exe tools\\vlm_prefill_cvat.py --xml data\\cvat_prefill\\nc\\annotations.xml ^
      --img-dir raw\\nc-91张\\images\\Train --out-xml data\\cvat_prefill\\nc\\vlm.xml ^
      --backend openai --base-url http://localhost:11434/v1 --model qwen2.5vl:7b --workers 2
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from cvat_io import BOOL_ATTRS, LABEL_NAME, SELECT_ATTRS, format_bool, parse_bool  # noqa: E402

SYSTEM_PROMPT = (
    "You are an expert logistics parcel inspection annotator for top-down conveyor belt images. "
    "You always receive a single 768x384 side-by-side dual-view image of ONE target parcel:\n"
    "- LEFT panel 'CONTEXT (target=RED)': zoomed-out view showing neighboring parcels; the target parcel is outlined in RED.\n"
    "- RIGHT panel 'CLOSE-UP': clean tight crop of the target parcel for inspecting material texture, creases, and damage.\n\n"
    "Classify the TARGET parcel (outlined in RED on the left) strictly according to these rules and tie-breaking priorities:\n"
    "1. package_type (select ONE): box | bag | mail | cylindrical | irregular\n"
    "   - Priority: cylindrical > mail > box > bag > irregular.\n"
    "   - cylindrical: obvious curved/tubular surface prone to rolling (rolled-up plastic bags MUST be cylindrical).\n"
    "   - mail: thin flat rectangular envelope/mailer with sealed edges (regardless of paper, bubble, or plastic material).\n"
    "   - box: rigid box shape with clear flat faces and edges (includes rigid boxes wrapped in plastic bag: box_in_bag -> box).\n"
    "   - bag: flexible soft bag/pouch whose contour follows its contents without rigid box edges or ultra-thin sealed envelope shape.\n"
    "   - irregular: rigid or non-standard shape fitting none of the above.\n"
    "2. material_type (select ONE): paper | cardboard | plastic | bubble | foam | vacuum | other\n"
    "   - Priority: vacuum > plastic. Outer visible layer wins (box wrapped in plastic -> plastic).\n"
    "   - vacuum: tightly vacuum-sealed glossy plastic bag hugging contents tightly.\n"
    "   - plastic: standard courier poly bag / film (PE/PVC).\n"
    "   - bubble: bubble mailer or thick bubble wrap layer.\n"
    "   - foam: white/light-colored granular EPS foam box.\n"
    "   - cardboard: corrugated rigid carton.\n"
    "   - paper: thin kraft/envelope paper without corrugated thickness.\n"
    "   - other: woven sack, wood, metal, bare unpackaged item.\n"
    "3. occluded (boolean): true ONLY if physically covered/pressed underneath ANOTHER parcel. "
    "Frame-edge truncation alone is NOT occluded (must be false).\n"
    "4. damage (boolean): true if surface integrity is compromised (torn, ripped, punctured, tape split open exposing contents).\n"
    "5. deformed (boolean): true if geometric integrity is compromised (crushed, collapsed, bent, dented) even if not torn.\n\n"
    "Respond with STRICT JSON ONLY (no markdown prose outside JSON):\n"
    '{"package_type":"...","material_type":"...",'
    '"occluded":false,"damage":false,"deformed":false,"confidence":0.92,"reason":"brief rationale"}'
)

USER_PROMPT = "Inspect the target parcel outlined in RED (left) and zoomed in (right). Output the JSON object only."


def imread_unicode(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG for {path}")
    enc.tofile(str(path))


def letterbox_square(img: np.ndarray, size: int = 384, color: tuple[int, int, int] = (114, 114, 114)) -> np.ndarray:
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.full((size, size, 3), color, dtype=np.uint8)
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    dx = (size - nw) // 2
    dy = (size - nh) // 2
    canvas[dy : dy + nh, dx : dx + nw] = resized
    return canvas


def _add_label(panel: np.ndarray, text: str) -> np.ndarray:
    out = panel.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(out, (0, 0), (tw + 12, th + 10), (0, 0, 0), -1)
    cv2.putText(out, text, (6, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_dual_view_crop(img_bgr: np.ndarray, poly: np.ndarray, panel_size: int = 384) -> np.ndarray:
    """Create 768x384 dual-view crop: left=context with RED target contour, right=clean close-up."""
    h, w = img_bgr.shape[:2]
    x0, y0 = poly.min(axis=0)
    x1, y1 = poly.max(axis=0)
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)

    # Left panel: context (+35% margin, min +40px)
    ctx_mx = max(bw * 0.35, 40.0)
    ctx_my = max(bh * 0.35, 40.0)
    cx0, cy0 = max(0, int(round(x0 - ctx_mx))), max(0, int(round(y0 - ctx_my)))
    cx1, cy1 = min(w, int(round(x1 + ctx_mx))), min(h, int(round(y1 + ctx_my)))
    ctx = img_bgr[cy0:cy1, cx0:cx1].copy()
    local_poly = np.round(poly - np.array([cx0, cy0])).astype(np.int32)
    cv2.polylines(ctx, [local_poly], True, (0, 0, 255), 2, cv2.LINE_AA)
    left = _add_label(letterbox_square(ctx, panel_size), "CONTEXT (target=RED)")

    # Right panel: close-up (+8% margin, no overlay covering edges)
    cls_mx = bw * 0.08
    cls_my = bh * 0.08
    tx0, ty0 = max(0, int(round(x0 - cls_mx))), max(0, int(round(y0 - cls_my)))
    tx1, ty1 = min(w, int(round(x1 + cls_mx))), min(h, int(round(y1 + cls_my)))
    tight = img_bgr[ty0:ty1, tx0:tx1]
    right = _add_label(letterbox_square(tight, panel_size), "CLOSE-UP")

    return np.hstack([left, right])


def encode_jpeg_b64(img_bgr: np.ndarray, quality: int = 90) -> str:
    ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(enc.tobytes()).decode("ascii")


def extract_and_validate_json(text: str) -> dict[str, Any]:
    """Extract JSON object (even if wrapped in markdown fences) and validate strictly against schema."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    obj = json.loads(cleaned)

    out: dict[str, Any] = {}
    for k, allowed in SELECT_ATTRS.items():
        if k not in obj:
            raise ValueError(f"Missing select field '{k}'")
        val = str(obj[k]).strip().lower()
        if val not in allowed:
            raise ValueError(f"Invalid {k}={val!r}; allowed={allowed}")
        out[k] = val

    for k in ("occluded", "damage", "deformed"):
        if k not in obj:
            raise ValueError(f"Missing bool field '{k}'")
        out[k] = obj[k] if isinstance(obj[k], bool) else parse_bool(str(obj[k]))

    conf = float(obj.get("confidence", 0.5))
    out["confidence"] = max(0.0, min(1.0, conf))
    out["reason"] = str(obj.get("reason", ""))[:200]
    return out


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class OpenAIBackend:
    """Zero-dependency OpenAI-compatible chat completions client (Ollama/vLLM/LM Studio/API)."""

    def __init__(self, base_url: str, model: str, api_key: str, timeout: int):
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def predict(self, crop_bgr: np.ndarray, old_attrs: dict[str, Any]) -> dict[str, Any]:
        b64 = encode_jpeg_b64(crop_bgr, quality=90)
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": USER_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "ignore")
            raise RuntimeError(f"HTTP {exc.code} from {self.endpoint}: {body[:300]}") from exc
        content = data["choices"][0]["message"]["content"]
        return extract_and_validate_json(content)


class HuggingFaceBackend:
    """Local HuggingFace Qwen2.5-VL backend (lazy-imports torch + transformers)."""

    def __init__(self, model_id: str, load_in_4bit: bool = False, load_in_8bit: bool = False):
        try:
            import torch
            from PIL import Image
            from transformers import AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFace backend requires `transformers` (and `accelerate`, optionally `bitsandbytes`).\n"
                "Install in .env with:\n"
                "  .\\.env\\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "
                "transformers accelerate qwen-vl-utils\n"
                "Or use `--backend openai` with Ollama / vLLM / LM Studio."
            ) from exc

        try:
            from transformers import AutoModelForImageTextToText as ModelCls
        except ImportError:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls

        self.torch = torch
        self.PILImage = Image
        self.processor = AutoProcessor.from_pretrained(model_id)
        kwargs: dict[str, Any] = {"device_map": "auto", "use_kernels": False}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            print(f"Loading HF VLM (4-bit NF4): {model_id}")
        elif load_in_8bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            print(f"Loading HF VLM (8-bit): {model_id}")
        else:
            kwargs["dtype"] = torch.bfloat16
            kwargs["max_memory"] = {0: "14GiB", "cpu": "32GiB"}
            print(f"Loading HF VLM (BF16 auto, max VRAM 14GiB): {model_id}")

        try:
            self.model = ModelCls.from_pretrained(model_id, **kwargs).eval()
        except TypeError:
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
                self.model = ModelCls.from_pretrained(model_id, **kwargs).eval()
            else:
                raise

        if torch.cuda.is_available():
            mem_gb = torch.cuda.memory_allocated() / (1024**3)
            print(f"Model loaded. GPU allocated: {mem_gb:.2f} GiB")

    def predict(self, crop_bgr: np.ndarray, old_attrs: dict[str, Any]) -> dict[str, Any]:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = self.PILImage.fromarray(rgb)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[pil_img], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            gen_ids = self.model.generate(**inputs, max_new_tokens=192, do_sample=False)
        trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return extract_and_validate_json(text)


class DryRunBackend:
    """Offline test backend: echoes existing attributes with confidence=0.90."""

    def predict(self, crop_bgr: np.ndarray, old_attrs: dict[str, Any]) -> dict[str, Any]:
        return {
            "package_type": old_attrs["package_type"],
            "material_type": old_attrs["material_type"],
            "occluded": bool(old_attrs["occluded"]),
            "damage": bool(old_attrs["damage"]),
            "deformed": bool(old_attrs["deformed"]),
            "confidence": 0.90,
            "reason": "dry-run echo",
        }


# ---------------------------------------------------------------------------
# CVAT XML helpers & conflict-aware patching
# ---------------------------------------------------------------------------
def parse_poly_attrs(poly_el: ET.Element) -> dict[str, Any]:
    raw: dict[str, str] = {}
    for a_el in poly_el.findall("attribute"):
        raw[a_el.attrib["name"]] = (a_el.text or "").strip()
    out: dict[str, Any] = {}
    for k in SELECT_ATTRS:
        out[k] = raw.get(k, "")
    out["occluded"] = poly_el.attrib.get("occluded", "0").strip() in ("1", "true", "True")
    if "occluded" in raw and poly_el.attrib.get("occluded") is None:
        out["occluded"] = parse_bool(raw["occluded"])
    for k in BOOL_ATTRS:
        out[k] = parse_bool(raw[k]) if k in raw else False
    return out


def set_poly_attrs(poly_el: ET.Element, new_attrs: dict[str, Any]) -> None:
    attr_nodes = {a_el.attrib["name"]: a_el for a_el in poly_el.findall("attribute")}
    for k in SELECT_ATTRS:
        node = attr_nodes.get(k)
        if node is None:
            node = ET.SubElement(poly_el, "attribute", name=k)
        node.text = str(new_attrs[k])
    for k in BOOL_ATTRS:
        node = attr_nodes.get(k)
        if node is None:
            node = ET.SubElement(poly_el, "attribute", name=k)
        node.text = format_bool(bool(new_attrs[k]))
    poly_el.attrib["occluded"] = "1" if new_attrs["occluded"] else "0"


def should_keep_needs_review(
    old_attrs: dict[str, Any],
    pred: dict[str, Any],
    auto_accept_conf: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if pred["confidence"] < auto_accept_conf:
        reasons.append("low_conf")
    if pred["damage"]:
        reasons.append("pred_damage")
    if pred["deformed"]:
        reasons.append("pred_deformed")
    if pred["package_type"] in ("cylindrical", "irregular"):
        reasons.append(f"rare_pkg:{pred['package_type']}")
    if pred["material_type"] in ("foam", "vacuum", "other"):
        reasons.append(f"rare_mat:{pred['material_type']}")

    trusted_old = (not old_attrs["needs_review"]) or (old_attrs["material_type"] in ("foam", "vacuum"))
    if trusted_old:
        for k in (*SELECT_ATTRS.keys(), "occluded", "damage", "deformed"):
            if pred[k] != old_attrs[k]:
                reasons.append(f"conflict:{k}")
                break

    return (len(reasons) > 0), reasons


def find_image_path(img_name: str, img_dirs: list[Path]) -> Path:
    for d in img_dirs:
        p = d / img_name
        if p.exists():
            return p
    raise FileNotFoundError(f"Image '{img_name}' not found under {[str(d) for d in img_dirs]}")


def load_cache(cache_path: Path | None) -> dict[tuple[str, int], dict[str, Any]]:
    cache: dict[tuple[str, int], dict[str, Any]] = {}
    if cache_path and cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            cache[(rec["image_name"], int(rec["poly_index"]))] = rec
    return cache


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Dual-view VLM auto-prefill for CVAT 1.1 XML")
    ap.add_argument("--xml", required=True, help="Input CVAT 1.1 XML path")
    ap.add_argument("--img-dir", nargs="+", required=True, help="One or more directories containing the images")
    ap.add_argument("--out-xml", required=True, help="Output patched CVAT 1.1 XML path")
    ap.add_argument("--backend", choices=("openai", "hf", "dry-run"), default="openai")
    ap.add_argument("--base-url", default="http://localhost:11434/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="qwen2.5vl:7b", help="Model name (openai) or HF model id (hf)")
    ap.add_argument("--api-key", default="", help="Optional API key for openai backend")
    ap.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit NF4 quantization for HF backend")
    ap.add_argument("--load-in-8bit", action="store_true", help="Use 8-bit quantization for HF backend")
    ap.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds (openai backend)")
    ap.add_argument("--workers", type=int, default=1, help="Concurrent workers (openai backend)")
    ap.add_argument("--cache", default="", help="Resumable JSONL cache path (default: <out-xml>.cache.jsonl)")
    ap.add_argument("--all-instances", action="store_true", help="Process all polygons instead of only needs_review=true")
    ap.add_argument("--limit", type=int, default=0, help="Max instances to process (0 = all)")
    ap.add_argument("--auto-accept-conf", type=float, default=0.85, help="Min confidence to clear needs_review")
    ap.add_argument("--panel-size", type=int, default=384, help="Side length of each panel in dual-view crop")
    ap.add_argument("--save-crops-dir", default="", help="Optional directory to save dual-view JPEG crops")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    xml_path = Path(args.xml)
    out_xml = Path(args.out_xml)
    img_dirs = [Path(d) for d in args.img_dir]
    cache_path = Path(args.cache) if args.cache else out_xml.with_suffix(".cache.jsonl")
    crops_dir = Path(args.save_crops_dir) if args.save_crops_dir else None
    only_needs_review = not args.all_instances

    if args.backend == "openai":
        backend: Any = OpenAIBackend(args.base_url, args.model, args.api_key, args.timeout)
    elif args.backend == "hf":
        backend = HuggingFaceBackend(args.model, load_in_4bit=args.load_in_4bit, load_in_8bit=args.load_in_8bit)
    else:
        backend = DryRunBackend()

    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    cache = load_cache(cache_path)
    if cache:
        print(f"loaded {len(cache)} cached predictions from {cache_path}")

    # Collect target polygon tasks
    targets: list[tuple[str, int, ET.Element, dict[str, Any]]] = []
    for img_el in root.findall("image"):
        img_name = img_el.attrib["name"]
        for p_idx, poly_el in enumerate(img_el.findall("polygon")):
            if poly_el.attrib.get("label") != LABEL_NAME:
                continue
            old_attrs = parse_poly_attrs(poly_el)
            if only_needs_review and not old_attrs["needs_review"]:
                continue
            targets.append((img_name, p_idx, poly_el, old_attrs))
            if args.limit > 0 and len(targets) >= args.limit:
                break
        if args.limit > 0 and len(targets) >= args.limit:
            break

    print(f"selected {len(targets)} target polygon(s) (only_needs_review={only_needs_review}, backend={args.backend})")

    # Separate cached vs pending
    pending = [(n, i, el, oa) for (n, i, el, oa) in targets if (n, i) not in cache]
    print(f"cached: {len(targets) - len(pending)}, to predict: {len(pending)}")

    # Group pending by image so each source image is decoded only once
    img_cache: dict[str, np.ndarray] = {}
    errors = 0
    t_start = time.perf_counter()

    def _run_one(item: tuple[str, int, ET.Element, dict[str, Any]]) -> dict[str, Any]:
        img_name, p_idx, poly_el, old_attrs = item
        if img_name not in img_cache:
            img_cache[img_name] = imread_unicode(find_image_path(img_name, img_dirs))
        img_bgr = img_cache[img_name]
        pts = np.array(
            [[float(x), float(y)] for x, y in (p.split(",") for p in poly_el.attrib["points"].split(";") if p.strip())],
            dtype=np.float64,
        )
        crop = make_dual_view_crop(img_bgr, pts, panel_size=args.panel_size)
        if crops_dir is not None:
            safe_name = Path(img_name).stem.replace(" ", "_")
            imwrite_unicode(crops_dir / f"{safe_name}_p{p_idx:02d}.jpg", crop, quality=90)
        pred = backend.predict(crop, old_attrs)
        return {"image_name": img_name, "poly_index": p_idx, "pred": pred}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cf:
        if args.backend == "openai" and args.workers > 1 and pending:
            # Preload unique images to avoid concurrent dict writes
            for img_name in {it[0] for it in pending}:
                img_cache[img_name] = imread_unicode(find_image_path(img_name, img_dirs))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(_run_one, it): it for it in pending}
                for done_i, fut in enumerate(as_completed(futs), 1):
                    it = futs[fut]
                    try:
                        rec = fut.result()
                        cache[(rec["image_name"], int(rec["poly_index"]))] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                    except Exception as exc:
                        errors += 1
                        print(f"[ERR] {it[0]}#{it[1]}: {exc}", file=sys.stderr)
                    if done_i % 10 == 0 or done_i == len(pending):
                        avg_s = (time.perf_counter() - t_start) / done_i
                        print(f"  progress: {done_i}/{len(pending)} ({avg_s:.2f}s/inst, errors={errors})", flush=True)
        else:
            for done_i, it in enumerate(pending, 1):
                try:
                    rec = _run_one(it)
                    cache[(rec["image_name"], int(rec["poly_index"]))] = rec
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cf.flush()
                except Exception as exc:
                    errors += 1
                    print(f"[ERR] {it[0]}#{it[1]}: {exc}", file=sys.stderr)
                if done_i % 10 == 0 or done_i == len(pending):
                    avg_s = (time.perf_counter() - t_start) / done_i
                    print(f"  progress: {done_i}/{len(pending)} ({avg_s:.2f}s/inst, errors={errors})", flush=True)

    # Patch CVAT XML
    patched = 0
    auto_accepted = 0
    kept_review = 0
    reason_cnt: Counter[str] = Counter()
    attr_cnt: dict[str, Counter[str]] = {k: Counter() for k in (*SELECT_ATTRS.keys(), "occluded", "damage", "deformed")}

    for img_name, p_idx, poly_el, old_attrs in targets:
        rec = cache.get((img_name, p_idx))
        if rec is None:
            continue
        pred = rec["pred"]
        keep_rev, rev_reasons = should_keep_needs_review(old_attrs, pred, args.auto_accept_conf)
        new_attrs = {
            "package_type": pred["package_type"],
            "material_type": pred["material_type"],
            "occluded": bool(pred["occluded"]),
            "damage": bool(pred["damage"]),
            "deformed": bool(pred["deformed"]),
            "needs_review": keep_rev,
        }
        set_poly_attrs(poly_el, new_attrs)
        patched += 1
        if keep_rev:
            kept_review += 1
            for r in rev_reasons:
                reason_cnt[r] += 1
        else:
            auto_accepted += 1
        for k in attr_cnt:
            v = new_attrs[k]
            attr_cnt[k][format_bool(v) if isinstance(v, bool) else str(v)] += 1

    ET.indent(root, space="  ")
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_xml), encoding="utf-8", xml_declaration=True)

    # Write summary report
    report_path = out_xml.with_name(out_xml.stem + "_report.md")
    lines = [
        "# VLM Prefill Report",
        "",
        f"- Input XML: `{xml_path.as_posix()}`",
        f"- Output XML: `{out_xml.as_posix()}`",
        f"- Backend: `{args.backend}` (`{args.model}`)",
        f"- Auto-accept confidence: `{args.auto_accept_conf}`",
        f"- Targets selected: **{len(targets)}**",
        f"- Patched: **{patched}** (auto-accepted: **{auto_accepted}**, kept `needs_review=true`: **{kept_review}**)",
        f"- Errors: **{errors}**",
        "",
        "## Reasons `needs_review=true` was kept",
        "| reason | count |",
        "|---|---:|",
    ]
    for r, c in reason_cnt.most_common():
        lines.append(f"| `{r}` | {c} |")
    if not reason_cnt:
        lines.append("| (none) | 0 |")
    lines.append("")
    lines.append("## Patched attribute distributions")
    for k, cnt in attr_cnt.items():
        lines.append(f"\n### `{k}`")
        lines.append("| value | count |")
        lines.append("|---|---:|")
        for v, c in cnt.most_common():
            lines.append(f"| `{v}` | {c} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"patched {patched}/{len(targets)} polygons (auto_accepted={auto_accepted}, kept_review={kept_review}, errors={errors})")
    print(f"  out XML -> {out_xml}")
    print(f"  report  -> {report_path}")
    print(f"  cache   -> {cache_path}")


if __name__ == "__main__":
    main()
