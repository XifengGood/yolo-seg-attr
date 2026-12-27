from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LabelObject(BaseModel):
    cls: int
    points: list[list[float]]
    id: int | None = None
    occ: float | None = None
    broken: bool | None = None
    roll: bool | None = None
    v2: dict[str, Any] | None = None


class ExportCvatBody(BaseModel):
    dataset: str | None = None
    split: str = "train"
    filename: str = "annotations_reviewed.xml"


class LabelSaveBody(BaseModel):
    dataset: str | None = None
    split: str
    name: str
    objects: list[LabelObject]


class InstancesBody(BaseModel):
    dataset: str | None = None
    split: str
    name: str
    width: int | None = None
    height: int | None = None
    objects: list[LabelObject] | None = None


class DatasetCopyBody(BaseModel):
    source: str | None = None
    name: str


class DatasetPickBody(BaseModel):
    source: str | None = None
    split: str
    names: list[str] = Field(..., min_length=1)
    target: str
    target_split: str | None = None


class DatasetRemoveBody(BaseModel):
    dataset: str | None = None
    split: str
    names: list[str] = Field(..., min_length=1)


def label_objects_to_dict(objects: list[LabelObject]) -> list[dict[str, Any]]:
    return [item.model_dump(exclude_none=True) for item in objects]