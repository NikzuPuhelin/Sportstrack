"""Human-readable and machine-readable reports of an evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .jitter import IdentityJitter, summarise
from .mot import MotResult


def class_report(
    name: str,
    result: MotResult,
    jitter: Mapping[int, IdentityJitter] | None = None,
    *,
    unit: str = "m",
) -> dict[str, Any]:
    """One target class (players, ball...) as a JSON-ready dict."""
    d = result.to_dict()
    d["class"] = name
    d["unit"] = unit
    if jitter is not None:
        d["jitter"] = summarise(jitter)
        by_id = {j.gt_id: j.to_dict() for j in jitter.values()}
        for row in d["per_identity"]:
            row["smoothness"] = by_id.get(row["gt_id"])
    return d


def format_class(report: Mapping[str, Any], *, per_identity: bool = True) -> str:
    unit = report.get("unit", "m")
    lines = [
        f"== {report['class']} ==  ({report['identities']} identities, {report['frames']} frames, "
        f"match threshold {report['threshold']} {unit})",
        f"  MOTA {_p(report['MOTA'])}   IDF1 {_p(report['IDF1'])}   IDP {_p(report['IDP'])}   IDR {_p(report['IDR'])}"
        f"   MOTP {report['MOTP']} {unit}",
        f"  ID switches {report['id_switches']} ({report['id_switches_in_contact']} while in contact, "
        f"{report['contact_episodes']} contact episodes)   fragmentations {report['fragmentations']}",
        f"  misses {report['misses']}   false positives {report['false_positives']}   "
        f"mostly tracked {report['mostly_tracked']}/{report['identities']}   mostly lost {report['mostly_lost']}",
        f"  identities followed >=98% of the time with no switch: {report['identities_fully_tracked']}/{report['identities']}"
        f"   worst coverage {_p(report['min_coverage'])}",
    ]
    j = report.get("jitter")
    if j:
        lines.append(
            f"  jitter {j.get('jitter_median', '-')} {unit} typical / {j.get('jitter_worst', '-')} worst   "
            f"position error {j.get('rmse_median', '-')} typical / {j.get('rmse_worst', '-')} worst   "
            f"impossible jumps {j.get('jump_frames', 0)}"
            + (
                f"   speed error {j['speed_rmse_median']} m/s typical, {j['speed_spikes']} spikes"
                if "speed_rmse_median" in j
                else ""
            )
        )
    if per_identity and report["per_identity"]:
        lines.append(
            f"  {'id':>4} {'coverage':>9} {'switch':>6} {'frag':>4} {'miss':>6} {'err':>7} {'p95':>7} {'purity':>7}  hyp ids"
        )
        for r in report["per_identity"]:
            lines.append(
                f"  {r['gt_id']:>4} {_p(r['coverage']):>9} {r['id_switches']:>6} {r['fragments']:>4} "
                f"{r.get('longest_miss_s', r['longest_miss_frames']):>6} {_f(r['mean_error']):>7} {_f(r['p95_error']):>7} "
                f"{_p(r['purity']):>7}  {r['hyp_ids']}"
            )
    for s in report["switch_events"][:12]:
        near = (
            ""
            if s["nearest_gt_id"] is None
            else f", nearest target {s['nearest_gt_id']} at {_f(s['nearest_gt_dist'])} {unit}"
        )
        lines.append(
            f"  switch @frame {s['frame']}: target {s['gt_id']} {s['old_hyp']} -> {s['new_hyp']}{near}{' [contact]' if s['in_contact'] else ''}"
        )
    if len(report["switch_events"]) > 12:
        lines.append(f"  ... and {len(report['switch_events']) - 12} more switches")
    return "\n".join(lines)


def _p(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def _f(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def save_json(path: str | Path, reports: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(reports, indent=2), encoding="utf-8")


def to_markdown(
    title: str, reports: list[Mapping[str, Any]], meta: Mapping[str, Any] | None = None
) -> str:
    out = [f"# {title}", ""]
    if meta:
        out += [f"- **{k}:** {v}" for k, v in meta.items()] + [""]
    out += [
        "| class | identities | MOTA | IDF1 | ID switches | in contact | fragments | worst coverage | jitter (typ / worst) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        j = r.get("jitter", {})
        out.append(
            f"| {r['class']} | {r['identities']} | {_p(r['MOTA'])} | {_p(r['IDF1'])} | {r['id_switches']} | "
            f"{r['id_switches_in_contact']} | {r['fragmentations']} | {_p(r['min_coverage'])} | "
            f"{j.get('jitter_median', '-')} / {j.get('jitter_worst', '-')} {r['unit']} |"
        )
    return "\n".join(out) + "\n"
