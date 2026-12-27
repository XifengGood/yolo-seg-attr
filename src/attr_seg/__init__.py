"""5-class 2-attribute real-time instance segmentation built on Ultralytics YOLO11-seg."""
from .dataset import ATTR_NAMES, AttrYOLODataset
from .head import AttrSegment
from .loss import AttrSegmentationLoss
from .trainer import AttrSegmentationModel, AttrSegmentationTrainer, AttrSegmentationValidator

__all__ = [
    "ATTR_NAMES",
    "AttrSegment",
    "AttrSegmentationLoss",
    "AttrSegmentationModel",
    "AttrSegmentationTrainer",
    "AttrSegmentationValidator",
    "AttrYOLODataset",
]
