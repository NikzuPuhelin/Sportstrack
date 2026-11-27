"""Scoring of multi-target tracking: identity, collisions, coverage and smoothness."""

from .diagnostics import Diagnosis, Suspect, diagnose, format_diagnosis
from .jitter import IdentityJitter, jitter_stats, summarise
from .loaders import (
    boxes_from_log,
    load_ground_truth,
    predicted_from_log,
    read_mot_txt,
    save_ground_truth,
    tables_from_log,
    write_mot_txt,
)
from .mot import (
    IdentityStats,
    MotResult,
    SwitchEvent,
    contact_map,
    euclid_distance,
    evaluate_tracks,
    iou_distance,
)
from .report import class_report, format_class, save_json, to_markdown

__all__ = [
    "Diagnosis",
    "IdentityJitter",
    "IdentityStats",
    "MotResult",
    "Suspect",
    "SwitchEvent",
    "boxes_from_log",
    "class_report",
    "contact_map",
    "diagnose",
    "euclid_distance",
    "evaluate_tracks",
    "format_class",
    "format_diagnosis",
    "iou_distance",
    "jitter_stats",
    "load_ground_truth",
    "predicted_from_log",
    "read_mot_txt",
    "save_ground_truth",
    "save_json",
    "summarise",
    "tables_from_log",
    "to_markdown",
    "write_mot_txt",
]
