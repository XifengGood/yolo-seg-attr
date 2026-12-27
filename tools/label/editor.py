#!/usr/bin/env python3
"""在浏览器里修正 YOLO 分割标注，并可复制、拣选、剔除样本。

同一物体的多块轮廓用实例号写在一起：``class id=N x y ...``。没有 ``id=`` 的行仍是独立实例。

用法:
  PYTHONPATH=. python tools/label/editor.py --root dataset/
  PYTHONPATH=. python tools/label/editor.py --dataset sf-huaxin
  python -m core.cli serve --tool label --port 8765
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.label.services.catalog import configure_catalog, get_catalog, get_default_dataset_id


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO 分割标注编辑器（FastAPI）")
    parser.add_argument("--root", type=Path, default=Path("dataset/"), help="数据集目录或多数据集上层目录")
    parser.add_argument("--dataset", default=None, help="启动时打开的数据集，相对 --root")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reload", action="store_true", help="开发模式热重载")
    args = parser.parse_args()

    try:
        found = configure_catalog(args.root, args.dataset)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    os.environ.setdefault("LABEL_CATALOG", str(get_catalog()))
    os.environ.setdefault("LABEL_DEFAULT_DATASET", get_default_dataset_id())

    import uvicorn

    print(f"标注工具 http://127.0.0.1:{args.port}", flush=True)
    print(f"扫描目录 {get_catalog()}", flush=True)
    print(f"当前数据集 {get_default_dataset_id()}（共 {len(found)} 个，可在页面切换）", flush=True)
    print("保存写回 labels/<split>/*.txt。", flush=True)

    if args.reload:
        uvicorn.run("tools.label.backend.app:app", host=args.host, port=args.port, reload=True)
    else:
        uvicorn.run("tools.label.backend.app:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()