"""ズーム・パン: 指定した範囲に、画面の一部へ寄っていく (または戻る) 動きを付ける。

FCP の「切り抜き」の Ken Burns (adjust-crop の pan モード) を使う。開始と終わりの 2 つの
切り抜きの枠 (pan-rect: 上下左右を何ピクセル切るか) を書くと、FCP がその間を動かす。
動きはクリップ全体にかかるので、範囲だけに付けるため、クリップを前・範囲・後ろに分割する
(スローと同じ分割)。範囲の外は、元のまま。

寄り先は、画面の中心 (x, y: 0〜1、左上が 0, 0) と倍率 (scale: 1 より大きい) で指定する。
枠は、元の画面の縦横比のまま、画面の外にはみ出さないように置く。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET  # noqa: S405
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..errors import FcpAssistError
from .slowmo import check_splittable, find_clip, set_times, split_piece
from .timecode import format_time, parse_time, snap_to_frame
from .timeline import MARKER_TAGS, SequenceInfo, item_duration, pick_sequence

MAX_RANGES_PER_CALL = 100
MIN_SCALE = Fraction(1)
MAX_SCALE = Fraction(4)
# adjust-crop より前に置く要素 (DTD の並び: note, conform-rate, timeMap, object-tracker の次)
_BEFORE_CROP_TAGS = frozenset({"note", "conform-rate", "timeMap", "object-tracker"})


@dataclass(frozen=True)
class Region:
    """画面の中の、見せたい枠。x, y は中心 (0〜1)、scale は倍率 (1 = 全体)。"""

    x: Fraction = Fraction(1, 2)
    y: Fraction = Fraction(1, 2)
    scale: Fraction = Fraction(1)


FULL = Region()


@dataclass(frozen=True)
class ZoomSpec:
    """ズームを付けたい範囲。start / end は、タイムライン先頭からの時間。"""

    start: Fraction
    end: Fraction
    to: Region
    start_from: Region = FULL


def validate_region(region: Region, where: str) -> None:
    if not (0 <= region.x <= 1 and 0 <= region.y <= 1):
        raise FcpAssistError(
            f"{where}: 中心 (x, y) が範囲外です。", hint="0〜1 で指定してください (左上が 0, 0)。"
        )
    if not MIN_SCALE <= region.scale <= MAX_SCALE:
        raise FcpAssistError(
            f"{where}: 倍率 {float(region.scale):g} は指定できません。",
            hint=f"{float(MIN_SCALE):g}〜{float(MAX_SCALE):g} の倍率で指定してください。",
        )


def _frame_size(root: ET.Element, clip: ET.Element, seq: SequenceInfo) -> tuple[Fraction, Fraction]:
    """切り抜きの単位 (ピクセル) の元になる、クリップの画面の大きさ。"""
    resources = root.find("resources")
    formats = {
        f.get("id"): f for f in (resources.findall("format") if resources is not None else [])
    }
    fmt = formats.get(clip.get("format"))
    if fmt is None:
        asset = next(
            (a for a in (resources.findall("asset") if resources is not None else [])
             if a.get("id") == clip.get("ref")),
            None,
        )  # fmt: skip
        fmt = formats.get(asset.get("format")) if asset is not None else None
    if fmt is None:
        fmt = formats.get(seq.element.get("format"))
    try:
        return Fraction(fmt.get("width", "")), Fraction(fmt.get("height", ""))  # type: ignore[union-attr]
    except (AttributeError, ValueError, ZeroDivisionError):
        raise FcpAssistError(
            f"クリップ「{clip.get('name', '')}」の画面の大きさ (width / height) が分かりません。",
            hint="書き出した FCPXML の resources の format に、width と height が必要です。",
        ) from None


def crop_insets(
    region: Region, width: Fraction, height: Fraction
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """枠 (中心と倍率) を、(左, 上, 右, 下) を切るピクセル数にする。画面の外にはみ出さない。"""
    visible_w, visible_h = width / region.scale, height / region.scale
    left = min(max(region.x * width - visible_w / 2, Fraction(0)), width - visible_w)
    top = min(max(region.y * height - visible_h / 2, Fraction(0)), height - visible_h)
    return left, top, width - visible_w - left, height - visible_h - top


def _number(value: Fraction) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _crop_element(start: tuple[Fraction, ...], end: tuple[Fraction, ...]) -> ET.Element:
    crop = ET.Element("adjust-crop", {"mode": "pan"})
    for rect in (start, end):
        left, top, right, bottom = rect
        ET.SubElement(
            crop,
            "pan-rect",
            {
                "left": _number(left),
                "top": _number(top),
                "right": _number(right),
                "bottom": _number(bottom),
            },
        )
    return crop


def _insert_crop(piece: ET.Element, crop: ET.Element) -> None:
    """adjust-crop を、DTD で決まった位置 (note・conform-rate・timeMap などの次) に入れる。"""
    index = 0
    for i, child in enumerate(piece):
        if child.tag in _BEFORE_CROP_TAGS:
            index = i + 1
    if len(piece) > 0:  # 見た目の整形 (意味は変わらない): 隣の要素と同じ空白にする
        crop.tail = piece[min(index, len(piece) - 1)].tail
    piece.insert(index, crop)


def snap_range(start: Fraction, end: Fraction, fd: Fraction) -> tuple[Fraction, Fraction]:
    """範囲を、フレーム境界の (開始, 長さ) にする。apply_zoom が実際に使う規則と同じ。"""
    t0 = snap_to_frame(start, fd)
    return t0, max(1, round((end - t0) / fd)) * fd


def plan_ranges(
    root: ET.Element, seq: SequenceInfo, specs: list[ZoomSpec]
) -> list[tuple[Fraction, Fraction, ZoomSpec]]:
    """各範囲を、フレーム境界の (開始, 長さ) に確定する。重なりは断る。"""
    fd = seq.frame_duration
    planned = []
    for number, spec in enumerate(specs, start=1):
        validate_region(spec.to, f"{number} 件目 (寄り先)")
        validate_region(spec.start_from, f"{number} 件目 (寄る前)")
        if spec.end <= spec.start:
            raise FcpAssistError(
                f"{number} 件目: 終わりが開始より後ではありません。",
                hint="end を start より大きくしてください。",
            )
        if spec.start < 0:
            raise FcpAssistError(f"{number} 件目: 開始がクリップの前 (負の時刻) です。")
        t0, span = snap_range(spec.start, spec.end, fd)
        planned.append((t0, span, spec))
    planned.sort(key=lambda p: p[0])
    for earlier, later in zip(planned, planned[1:], strict=False):
        if later[0] < earlier[0] + earlier[1]:
            raise FcpAssistError(
                "ズームの範囲が重なっています。",
                hint="範囲どうしが重ならないように指定してください。",
            )
    return planned


def apply_zoom(
    root: ET.Element, specs: list[ZoomSpec], project_name: str | None = None
) -> list[dict[str, Any]]:
    """root (FCPXML) の spine のクリップを分割して、指定範囲にズームを付ける。

    root は呼び出し側が読み込んだ複製。1 件でも失敗したら例外にし、呼び出し側は保存しない。
    長さは変わらない (位置は、ずれない)。
    """
    if not specs:
        raise FcpAssistError(
            "ズームを付ける範囲がありません。", hint="ranges を 1 件以上指定してください。"
        )
    if len(specs) > MAX_RANGES_PER_CALL:
        raise FcpAssistError(
            f"範囲が多すぎます ({len(specs)} 件)。",
            hint=f"1 回あたり {MAX_RANGES_PER_CALL} 件までです。",
        )
    seq = pick_sequence(root, project_name)
    grid = seq.timebase
    planned = plan_ranges(root, seq, specs)
    result: list[dict[str, Any]] = []
    for number, (t0, span, spec) in enumerate(planned, start=1):
        result.append(_apply_one(root, seq, number, t0, span, spec, grid))
    return result


def _apply_one(
    root: ET.Element,
    seq: SequenceInfo,
    number: int,
    t0: Fraction,
    span: Fraction,
    spec: ZoomSpec,
    grid: int,
) -> dict[str, Any]:
    spine = seq.spine
    absolute = seq.tc_start + t0
    children = list(spine)
    clip = find_clip(root, children, absolute)
    if clip is None:
        raise FcpAssistError(
            f"{number} 件目: 時刻 {format_time(t0)} はタイムラインの範囲外です。",
            hint=f"範囲は 0 〜 {format_time(seq.duration)} です。",
        )
    check_splittable(clip, number, "ズーム")
    if clip.find("adjust-crop") is not None:
        raise FcpAssistError(
            f"{number} 件目: クリップ「{clip.get('name', '')}」には、すでに切り抜きがあります。",
            hint="切り抜きのないクリップの範囲を指定してください。",
        )
    offset = parse_time(clip.get("offset", "0s"))
    source_start = parse_time(clip.get("start", "0s"))
    clip_end = source_start + item_duration(root, clip)
    a = source_start + (absolute - offset)
    b = a + span
    if b > clip_end:
        raise FcpAssistError(
            f"{number} 件目: 範囲がクリップの終わりを超えます。",
            hint="範囲を短くするか、1 つのクリップの中に収めてください (またがる範囲は未対応)。",
        )
    # トランジション (クリップの境目の重なり) にかかる範囲は、分割すると重なりが変わるので扱わない
    for child in children:
        if child.tag != "transition":
            continue
        t_start = parse_time(child.get("offset", "0s"))
        t_end = t_start + parse_time(child.get("duration", "0s"))
        if absolute < t_end and t_start < absolute + span:
            raise FcpAssistError(
                f"{number} 件目: 範囲がトランジションにかかっています (未対応)。",
                hint="トランジションの重なりを避けた範囲を指定してください。",
            )
    width, height = _frame_size(root, clip, seq)
    start_rect = crop_insets(spec.start_from, width, height)
    end_rect = crop_insets(spec.to, width, height)

    markers = [c for c in clip if c.tag in MARKER_TAGS]
    has_before = a > source_start
    has_after = b < clip_end
    before = split_piece(
        clip, markers, lambda s: source_start <= s < a, keep_without_start=has_before
    )
    middle = split_piece(clip, markers, lambda s: a <= s < b, keep_without_start=not has_before)
    after = split_piece(clip, markers, lambda s: b <= s < clip_end, keep_without_start=False)
    pieces: list[ET.Element] = []
    if has_before:
        set_times(before, offset, source_start, a - source_start, grid)
        pieces.append(before)
    set_times(middle, offset + (a - source_start), a, span, grid)
    _insert_crop(middle, _crop_element(start_rect, end_rect))
    pieces.append(middle)
    if has_after:
        set_times(after, offset + (b - source_start), b, clip_end - b, grid)
        pieces.append(after)

    index = children.index(clip)
    tail = clip.tail
    spine.remove(clip)
    for i, piece in enumerate(pieces):
        piece.tail = tail
        spine.insert(index + i, piece)
    return {
        "range_number": number,
        "clip_name": clip.get("name", ""),
        "timeline_seconds": round(float(t0), 3),
        "seconds": round(float(span), 3),
        "from": {
            "x": float(spec.start_from.x),
            "y": float(spec.start_from.y),
            "scale": float(spec.start_from.scale),
        },
        "to": {"x": float(spec.to.x), "y": float(spec.to.y), "scale": float(spec.to.scale)},
        "crop_start": [round(float(v), 3) for v in start_rect],
        "crop_end": [round(float(v), 3) for v in end_rect],
    }
