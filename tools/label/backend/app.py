"""
YOLO 分割标注 Web API。

启动:
  cd /ml && PYTHONPATH=. python tools/label/editor.py --root dataset/
  cd /ml && PYTHONPATH=. uvicorn tools.label.backend.app:app --host 0.0.0.0 --port 8765
  python -m core.cli serve --tool label
"""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from tools.label.backend.schemas import (
    DatasetCopyBody,
    DatasetPickBody,
    DatasetRemoveBody,
    ExportCvatBody,
    InstancesBody,
    LabelSaveBody,
    label_objects_to_dict,
)
from tools.label.services.catalog import (
    bootstrap_from_env,
    dataset_id,
    dataset_records,
    get_catalog,
    get_default_dataset_id,
    image_file,
    list_splits,
    load_names,
    resolve_dataset,
)
from tools.label.services.coco_attrs import coco_attribute_keys
from tools.label.services.constants import EDITOR_HTML
from tools.label.services.dataset_ops import copy_dataset, pick_samples, remove_samples
from tools.label.services.image_index import list_images
from tools.label.services.labels_io import parse_objects, read_objects, write_label
from tools.label.services.v2_attrs import V2_SCHEMA_META, export_dataset_to_cvat_xml, has_v2_attrs
from tools.label.yolo_loader import instance_summary


def _imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail={"error": message})


@asynccontextmanager
async def _lifespan(_application: FastAPI):
    bootstrap_from_env()
    yield


app = FastAPI(title="YOLO Label Editor", version="2.0", lifespan=_lifespan)


@app.exception_handler(HTTPException)
async def _http_error(_request: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        payload = exc.detail
    else:
        payload = {"error": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=payload)


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, _exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": "body"})
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def index() -> FileResponse:
    if not EDITOR_HTML.is_file():
        raise HTTPException(status_code=500, detail={"error": "editor.html missing"})
    return FileResponse(EDITOR_HTML, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})


@app.get("/api/meta")
def api_meta(dataset: str | None = Query(None)) -> dict[str, Any]:
    try:
        root = resolve_dataset(dataset or get_default_dataset_id())
        names = load_names(root)
        attributes: list[str] = []
        for split in list_splits(root):
            for key in coco_attribute_keys(root, split):
                if key not in attributes:
                    attributes.append(key)
        return {
            "datasets": dataset_records(),
            "current": dataset_id(root),
            "names": [{"id": key, "name": names[key]} for key in sorted(names)],
            "splits": list_splits(root),
            "attributes": [] if has_v2_attrs(root) else attributes,
            "v2_schema": V2_SCHEMA_META if has_v2_attrs(root) else None,
            "root": str(root),
        }
    except (ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.get("/api/images")
def api_images(
    dataset: str | None = Query(None),
    split: str = Query("train"),
) -> dict[str, Any]:
    try:
        root = resolve_dataset(dataset or get_default_dataset_id())
        return {"images": list_images(root, split)}
    except (ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.get("/api/label")
def api_label_get(
    name: str = Query(...),
    dataset: str | None = Query(None),
    split: str = Query("train"),
) -> dict[str, Any]:
    try:
        root = resolve_dataset(dataset or get_default_dataset_id())
        objects = read_objects(root, split, name)
        return {"objects": objects}
    except (KeyError, ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.get("/api/instances")
def api_instances_get(
    name: str = Query(...),
    dataset: str | None = Query(None),
    split: str = Query("train"),
) -> dict[str, Any]:
    try:
        root = resolve_dataset(dataset or get_default_dataset_id())
        image = _imread_unicode(image_file(root, split, name))
        if image is None:
            raise ValueError("name")
        height, width = image.shape[:2]
        objects = read_objects(root, split, name)
        return {"instances": instance_summary(objects, width, height)}
    except (KeyError, ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.get("/img")
def serve_image(
    name: str = Query(...),
    dataset: str | None = Query(None),
    split: str = Query("train"),
) -> FileResponse:
    try:
        root = resolve_dataset(dataset or get_default_dataset_id())
        path = image_file(root, split, name)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(
            path,
            media_type=mime,
            headers={"Cache-Control": "private, max-age=3600"},
        )
    except (ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.post("/api/label")
def api_label_save(body: LabelSaveBody) -> dict[str, Any]:
    try:
        root = resolve_dataset(body.dataset or get_default_dataset_id())
        names = load_names(root)
        payload = {
            "objects": label_objects_to_dict(body.objects),
        }
        objects = parse_objects(payload, names)
        image_file(root, body.split, body.name)
        write_label(root, body.split, body.name, objects)
        return {"ok": True, "count": len(objects)}
    except (KeyError, ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.post("/api/instances")
def api_instances_post(body: InstancesBody) -> dict[str, Any]:
    try:
        root = resolve_dataset(body.dataset or get_default_dataset_id())
        width = int(body.width or 0)
        height = int(body.height or 0)
        if width < 2 or height < 2:
            image = _imread_unicode(image_file(root, body.split, body.name))
            if image is None:
                raise ValueError("name")
            height, width = image.shape[:2]
        names = load_names(root)
        if body.objects is not None:
            objects = parse_objects({"objects": label_objects_to_dict(body.objects)}, names)
        else:
            objects = read_objects(root, body.split, body.name)
        return {"instances": instance_summary(objects, width, height)}
    except (KeyError, ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.post("/api/dataset/copy")
def api_dataset_copy(body: DatasetCopyBody) -> dict[str, Any]:
    try:
        new_id = copy_dataset(body.source or get_default_dataset_id(), body.name)
        return {"ok": True, "id": new_id}
    except (KeyError, ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.post("/api/dataset/pick")
def api_dataset_pick(body: DatasetPickBody) -> dict[str, Any]:
    try:
        result = pick_samples(
            body.source or get_default_dataset_id(),
            body.split,
            body.names,
            body.target,
            body.target_split or body.split,
        )
        return {"ok": True, **result}
    except (KeyError, ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.post("/api/dataset/remove")
def api_dataset_remove(body: DatasetRemoveBody) -> dict[str, Any]:
    try:
        result = remove_samples(
            body.dataset or get_default_dataset_id(),
            body.split,
            body.names,
        )
        return {"ok": True, **result}
    except (KeyError, ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.post("/api/export_cvat")
def api_export_cvat(body: ExportCvatBody) -> dict[str, Any]:
    try:
        root = resolve_dataset(body.dataset or get_default_dataset_id())
        safe_name = Path(body.filename).name
        if not safe_name.endswith(".xml"):
            safe_name += ".xml"
        out_xml = root / safe_name
        result = export_dataset_to_cvat_xml(root, body.split, out_xml)
        return {"ok": True, **result}
    except (KeyError, ValueError, OSError) as error:
        raise _bad_request(str(error)) from error


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "catalog": str(get_catalog()),
        "default_dataset": get_default_dataset_id(),
    }