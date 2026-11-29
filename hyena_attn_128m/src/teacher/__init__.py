"""Frozen open-world video segmentation teachers (`SAM-2.1 Hiera-Large` + `DINOv2-Large`)."""

from .dinov2_teacher import (
    DEFAULT_DINOV2_HW,
    DEFAULT_DINOV2_REPO,
    DinoV2Teacher,
    build_dinov2_teacher,
)
from .teacher_wrapper import (
    DEFAULT_TEACHER_REPO,
    NEG_INF_LOGIT,
    NO_OBJ_SCORE,
    TEACHER_FEATURE_DIMS,
    Sam2VideoTeacher,
    build_teacher,
    soft_aggregate_logits,
)

__all__ = [
    "DEFAULT_TEACHER_REPO",
    "DEFAULT_DINOV2_REPO",
    "DEFAULT_DINOV2_HW",
    "NEG_INF_LOGIT",
    "NO_OBJ_SCORE",
    "TEACHER_FEATURE_DIMS",
    "Sam2VideoTeacher",
    "DinoV2Teacher",
    "build_teacher",
    "build_dinov2_teacher",
    "soft_aggregate_logits",
]
