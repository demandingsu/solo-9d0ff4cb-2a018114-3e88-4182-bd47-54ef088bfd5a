"""Photo replacement logic: rescale boxes to a retouched PNG of the same ratio.

Pure functions only (no IO here, see ``app.app`` for the HTTP transaction and
``app.storage`` for the crash-safe file layout).

Background
----------
The editor replaces an annotated group photo with a retouched PNG taken from
the same viewpoint.  The new file may have a different pixel size but must keep
the same width/height ratio; every face box and candidate crop box is then
converted to the new dimensions and rounded to whole pixels.

A replacement is refused *before* anything is written when:

* the aspect ratio differs;
* a scaled box leaves the image or collapses to zero area; or
* the relation between any face box and any crop box changes.

The three relations for a face/crop pair are:

* ``"contained"`` -- the crop fully contains the face (完整包含);
* ``"truncated"`` -- they intersect but the crop cuts the face (截断);
* ``"disjoint"``  -- they do not intersect at all (互不相交).
"""
from __future__ import annotations

import math
from typing import Any

from .solver import contains, intersects, valid_rect

# Relation codes -> Chinese labels used in API diagnostics and the UI.
RELATION_LABELS = {
    "contained": "完整包含",
    "truncated": "截断",
    "disjoint": "互不相交",
}


class ReplacementError(Exception):
    """Raised when a replacement cannot be applied safely.

    ``problems`` carries structured, box-level details so the UI can point at
    every offending box instead of a single generic message.
    """

    def __init__(self, message: str, problems: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.message = message
        self.problems = problems or []


def round_half_up(value: float) -> int:
    """四舍五入到非负整数像素（0.5 向上取整，而非 Python 默认的银行家舍入）。"""
    return int(math.floor(float(value) + 0.5))


def scale_rect(rect: dict, sx: float, sy: float) -> dict:
    """Scale one rectangle; positions and sizes are each rounded independently."""
    return {
        "x": round_half_up(int(rect["x"]) * sx),
        "y": round_half_up(int(rect["y"]) * sy),
        "w": round_half_up(int(rect["w"]) * sx),
        "h": round_half_up(int(rect["h"]) * sy),
    }


def same_aspect_ratio(old_w: int, old_h: int, new_w: int, new_h: int) -> bool:
    """True when both sizes share one width/height ratio (cross multiply)."""
    return old_w * new_h == old_h * new_w


def face_crop_relation(face: dict, crop: dict) -> str:
    """Classify how *crop* treats *face*: contained / truncated / disjoint."""
    if not intersects(crop, face):
        return "disjoint"
    if contains(crop, face):
        return "contained"
    return "truncated"


def _box_label(kind: str, box: dict) -> str:
    if kind == "face":
        return f"人脸框「{box.get('name', '?')}」({box['id']})"
    return f"候选裁切框({box['id']})"


def plan_replacement(image: dict, new_w: int, new_h: int) -> dict[str, Any]:
    """Compute the scaled boxes for *image* at the new size.

    Returns ``{"width", "height", "faces", "crops"}`` with every id/name kept
    and coordinates rescaled.  Raises :class:`ReplacementError` listing every
    problem found (out-of-bounds / zero-area boxes and relation changes).
    """
    old_w, old_h = int(image["width"]), int(image["height"])
    if old_w <= 0 or old_h <= 0 or new_w <= 0 or new_h <= 0:
        raise ReplacementError("图片尺寸无效，无法换图。")
    if not same_aspect_ratio(old_w, old_h, new_w, new_h):
        raise ReplacementError(
            f"宽高比不一致：原图 {old_w}×{old_h}，修图版 {new_w}×{new_h}，"
            "请上传同一取景、宽高比相同的 PNG。")

    sx, sy = new_w / old_w, new_h / old_h
    problems: list[dict[str, Any]] = []

    def rescale(kind: str, boxes: list[dict]) -> list[dict]:
        scaled: list[dict] = []
        for box in boxes:
            new_rect = scale_rect(box, sx, sy)
            label = _box_label(kind, box)
            if new_rect["w"] <= 0 or new_rect["h"] <= 0:
                problems.append({
                    "kind": kind, "id": box.get("id"),
                    "name": box.get("name") if kind == "face" else None,
                    "reason": f"{label}换算后宽或高缩成 0（新框 "
                              f"{new_rect['x']},{new_rect['y']},"
                              f"{new_rect['w']},{new_rect['h']}），已取消换图。",
                    "box": new_rect,
                })
            elif not valid_rect(new_rect, new_w, new_h):
                problems.append({
                    "kind": kind, "id": box.get("id"),
                    "name": box.get("name") if kind == "face" else None,
                    "reason": f"{label}换算后越界（新框 "
                              f"{new_rect['x']},{new_rect['y']},"
                              f"{new_rect['w']},{new_rect['h']} 超出 {new_w}×{new_h}），"
                              "已取消换图。",
                    "box": new_rect,
                })
            new_box = {k: v for k, v in box.items() if k not in ("x", "y", "w", "h")}
            new_box.update(new_rect)
            scaled.append(new_box)
        return scaled

    old_faces = image.get("faces", [])
    old_crops = image.get("crops", [])
    new_faces = rescale("face", old_faces)
    new_crops = rescale("crop", old_crops)

    # Relation matrix must be invariant: every face/crop pair keeps the same
    # class (完整包含 / 截断 / 互不相交) after rescaling.
    old_by_id_face = {f["id"]: f for f in old_faces}
    new_by_id_face = {f["id"]: f for f in new_faces}
    for old_crop, new_crop in zip(old_crops, new_crops):
        for face_id, old_face in old_by_id_face.items():
            new_face = new_by_id_face[face_id]
            before = face_crop_relation(old_face, old_crop)
            after = face_crop_relation(new_face, new_crop)
            if before != after:
                problems.append({
                    "kind": "relation",
                    "face_id": face_id, "face_name": old_face.get("name"),
                    "crop_id": old_crop.get("id"),
                    "from": before, "to": after,
                    "reason": f"人脸框「{old_face.get('name', '?')}」({face_id}) 与候选裁切框"
                              f"({old_crop.get('id')}) 的关系由"
                              f"「{RELATION_LABELS[before]}」变成"
                              f"「{RELATION_LABELS[after]}」，已取消换图。",
                })

    if problems:
        raise ReplacementError(
            f"换图校验未通过：{len(problems)} 处框存在问题，原图与原框均未改动。",
            problems)

    return {"width": new_w, "height": new_h,
            "faces": new_faces, "crops": new_crops}
