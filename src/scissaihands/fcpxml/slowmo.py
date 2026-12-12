"""クリップの一部にスロー再生 (速度変更) を付ける。

FCP が書く形に合わせる: 素材 (asset) 全体を「素材の長さ ÷ 速度」に割り当てる 2 点の timeMap を
付けたクリップを、元のクリップを分割して作る。

    元:   [        クリップ        ]
    後:   [前][ スロー (timeMap) ][後]   以降のクリップは、延びた分だけ後ろへずれる

- 時間はすべて分数 (Fraction) で計算し、浮動小数を使わない。
- 境界はすべてフレーム境界に揃える。スローの長さが整数フレームになるよう、素材側の長さを
  速度に合わせて調整する (速度 p/q なら、素材側が p の倍数、タイムライン側が q の倍数のフレーム数)。
- 最初の版は、安全のために対応範囲を絞る。対応しない構造は、黙って壊さず、理由つきで拒否する。
"""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET  # noqa: S405
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..errors import FcpAssistError
from .timecode import format_time, format_time_on_grid, parse_time, snap_to_frame
from .timeline import (
    MARKER_TAGS,
    SequenceInfo,
    has_time_remap,
    insert_marker,
    item_duration,
    media_time_origin,
    pick_sequence,
)

MAX_RANGES_PER_CALL = 100
MIN_SPEED = Fraction(1, 20)  # 5%
_PERCENT = re.compile(r"[0-9]{1,3}(\.[0-9]{1,6})?")  # \d は全角やアラビア数字も通すので使わない
# クリップの子要素にあると「接続されたもの」になるタグ (字幕、重ねたクリップなど)。
# 最初の版は、これらが付いたクリップは扱わない (分割すると位置の換算が必要になるため)。
_CONNECTED_TAGS = frozenset(
    {
        "asset-clip",
        "clip",
        "video",
        "audio",
        "title",
        "ref-clip",
        "mc-clip",
        "sync-clip",
        "gap",
        "caption",
        "spine",
        "audition",
        "live-drawing",
    }
)
# timeMap の置き場所 (DTD: note?, conform-rate?, timeMap?, ...)
_BEFORE_TIMEMAP_TAGS = frozenset({"note", "conform-rate"})
FRAME_SAMPLING = {"floor", "nearest-neighbor", "frame-blending", "optical-flow-classic",
                  "optical-flow", "optical-flow-frc", "vsa-motion-blur"}  # fmt: skip
DEFAULT_FRAME_SAMPLING = "optical-flow-frc"  # ユーザーの完成プロジェクトと同じ (滑らかなスロー)


@dataclass(frozen=True)
class SlowSpec:
    """スローにしたい範囲。start / end は、タイムライン先頭からの時間か、素材の時間。"""

    start: Fraction
    end: Fraction
    speed: Fraction  # 0 < speed < 1 (0.5 = 50%)


def speed_from_percent(percent: str | float | int) -> Fraction:
    """パーセント (例: 50, 30, 33.3) を分数にする。10 進数として厳密に変換する。"""
    text = str(percent).strip()
    try:
        if not _PERCENT.fullmatch(text):  # "1e1" や "5/3" のような書き方は受け付けない
            raise ValueError(text)
        value = Fraction(text) / 100
    except (ValueError, ZeroDivisionError):
        raise FcpAssistError(
            f"速度の形式を読めません: {percent!r}",
            hint="5〜99 の数値 (パーセント) で指定してください。",
        ) from None
    if not MIN_SPEED <= value < 1:
        raise FcpAssistError(
            f"速度 {percent}% は指定できません。",
            hint="スロー再生なので、5〜99 (パーセント) で指定してください。",
        )
    return value


def apply_slowmo(
    root: ET.Element,
    specs: list[SlowSpec],
    project_name: str | None = None,
    *,
    time_basis: str = "timeline",
    clip_index: int | None = None,
    frame_sampling: str = DEFAULT_FRAME_SAMPLING,
) -> list[dict[str, Any]]:
    """root (FCPXML) の spine のクリップを分割して、指定範囲にスローを付ける。

    root は呼び出し側が読み込んだ複製。1 件でも失敗したら例外にし、呼び出し側は保存しない。
    """
    if not specs:
        raise FcpAssistError(
            "スローにする範囲がありません。", hint="ranges を 1 件以上指定してください。"
        )
    if len(specs) > MAX_RANGES_PER_CALL:
        raise FcpAssistError(
            f"範囲が多すぎます ({len(specs)} 件)。",
            hint=f"1 回あたり {MAX_RANGES_PER_CALL} 件までです。",
        )
    if frame_sampling not in FRAME_SAMPLING:
        raise FcpAssistError(
            f"frame_sampling が不正です: {frame_sampling!r}",
            hint="、".join(sorted(FRAME_SAMPLING)) + " のどれかを指定してください。",
        )
    if time_basis not in ("timeline", "media"):
        raise FcpAssistError(
            f"time_basis が不正です: {time_basis!r}",
            hint='"timeline" か "media" を指定してください。',
        )

    seq = pick_sequence(root, project_name)
    grid = seq.timebase
    spine = seq.spine

    # 1. 範囲を「タイムライン先頭からの時間」にそろえ、フレーム境界に切り下げる
    planned = _plan(root, spine, seq, specs, time_basis, clip_index)

    # 2. 重なりを拒否し、後ろの範囲から順に適用する (前の範囲の位置が、後ろの変更でずれないように)
    # 重なりは、ここでは指定どおりの長さで判定する。速度に合わせた調整で範囲が広がった結果の
    # 重なり・はみ出しは、_apply_one の「クリップの終わりを超えます」で拒否される。
    planned.sort(key=lambda p: p["t0"])
    for earlier, later in zip(planned, planned[1:], strict=False):
        if later["t0"] < earlier["t0"] + earlier["span"]:
            raise FcpAssistError(
                "指定した範囲が重なっています。",
                hint="範囲どうしが重ならないように指定してください。",
            )

    slow_pieces: list[tuple[ET.Element, dict[str, Any]]] = []
    total_delta = Fraction(0)
    for plan in reversed(planned):
        slow, delta, info = _apply_one(root, seq, plan, frame_sampling)
        total_delta += delta
        slow_pieces.append((slow, info))

    # 3. シーケンスの長さを延ばす
    old = seq.duration
    seq.element.set("duration", format_time_on_grid(old + total_delta, grid))

    # 4. 最終的な位置を、結果の木から読み取って返す
    result: list[dict[str, Any]] = []
    for slow, info in sorted(slow_pieces, key=lambda x: parse_time(x[0].get("offset", "0s"))):
        offset = parse_time(slow.get("offset", "0s"))
        info["timeline_start"] = format_time(offset - seq.tc_start)
        info["timeline_seconds"] = round(float(offset - seq.tc_start), 3)
        info["clip_index"] = list(spine).index(slow)
        result.append(info)
    return result


def _plan(
    root: ET.Element,
    spine: ET.Element,
    seq: SequenceInfo,
    specs: list[SlowSpec],
    time_basis: str,
    clip_index: int | None,
) -> list[dict[str, Any]]:
    """各範囲を、フレーム境界の (開始、長さ) と対象クリップに確定する。"""
    fd = seq.frame_duration
    children = list(spine)
    planned: list[dict[str, Any]] = []
    for number, spec in enumerate(specs, start=1):
        if not 0 < spec.speed < 1:
            raise FcpAssistError(f"{number} 件目: 速度が範囲外です。")
        start, end = spec.start, spec.end
        if time_basis == "media":
            if clip_index is None:
                raise FcpAssistError(
                    "time_basis が media のときは、clip_index が必要です。",
                    hint="fcp_read_timeline の index (spine 直下の位置) を指定してください。",
                )
            if not 0 <= clip_index < len(children) or children[clip_index].tag == "transition":
                raise FcpAssistError(f"clip_index {clip_index} にクリップがありません。")
            clip = children[clip_index]
            if has_time_remap(clip):
                raise FcpAssistError(
                    f"{number} 件目: 速度変更されたクリップは、素材の時間からの換算ができません。"
                )
            offset = parse_time(clip.get("offset", "0s"))
            # 動画ファイルの先頭からの秒を、素材の時間 (開始タイムコードを含む) にする
            origin = media_time_origin(root, clip)
            start, end = start + origin, end + origin
            source_start = parse_time(clip.get("start", "0s"))
            source_end = source_start + item_duration(root, clip)
            # 対象のクリップで使われている素材の範囲に収まっていること。外だと、換算した時刻が
            # 別のクリップの上になり、指定していないクリップが変わってしまう。
            if start < source_start or end > source_end:
                raise FcpAssistError(
                    f"{number} 件目: 指定した素材の範囲は、クリップ「{clip.get('name', '')}」で"
                    f"使われている範囲 ({float(source_start - origin):g}〜"
                    f"{float(source_end - origin):g} 秒) の外です。",
                    hint="使われていない部分にはスローを付けられません。範囲を内側にしてください。",
                )
            start = (offset - seq.tc_start) + (start - source_start)
            end = (offset - seq.tc_start) + (end - source_start)
        if end <= start:
            raise FcpAssistError(
                f"{number} 件目: 終わりが開始より後ではありません。",
                hint="end を start より大きくしてください。",
            )
        if start < 0:
            raise FcpAssistError(f"{number} 件目: 開始がクリップの前 (負の時刻) です。")
        t0 = snap_to_frame(start, fd)
        frames = max(1, round((end - t0) / fd))
        planned.append(
            {"number": number, "t0": t0, "frames": frames, "speed": spec.speed, "span": frames * fd}
        )
    return planned


def _apply_one(
    root: ET.Element, seq: SequenceInfo, plan: dict[str, Any], frame_sampling: str
) -> tuple[ET.Element, Fraction, dict[str, Any]]:
    number = plan["number"]
    spine = seq.spine
    fd = seq.frame_duration
    grid = seq.timebase
    speed: Fraction = plan["speed"]
    absolute = seq.tc_start + plan["t0"]

    children = list(spine)
    clip = find_clip(root, children, absolute)
    if clip is None:
        raise FcpAssistError(
            f"{number} 件目: 時刻 {format_time(plan['t0'])} はタイムラインの範囲外です。",
            hint=f"範囲は 0 〜 {format_time(seq.duration)} です (fcp_read_timeline で確認)。",
        )
    check_splittable(clip, number)

    offset = parse_time(clip.get("offset", "0s"))
    source_start = parse_time(clip.get("start", "0s"))
    duration = item_duration(root, clip)
    asset_duration = source_asset_duration(root, clip, number)

    # 範囲を、スローの速度 p/q に合わせて整数フレームに調整する
    #   素材側: p の倍数フレーム (M)、タイムライン側: q の倍数フレーム (N = M / speed)
    p, q = speed.numerator, speed.denominator
    units = max(1, round(plan["frames"] / p))
    source_frames = p * units
    slow_frames = q * units

    a = source_start + (absolute - offset)  # 素材 (クリップ内) の時間での開始
    b = a + source_frames * fd
    clip_end = source_start + duration
    if b > clip_end:
        raise FcpAssistError(
            f"{number} 件目: 範囲がクリップの終わりを超えます (速度 {float(speed * 100):g}% に"
            f"合わせて {source_frames} フレームに調整後)。",
            hint=(
                "範囲を短くするか、クリップの途中から始めてください。"
                "複数のクリップにまたがる範囲は未対応です。"
                + (
                    f" この速度では、{p} フレーム単位の長さが必要です (境界を合わせるため)。"
                    "50 / 25 / 20 / 10 などの切りのよい速度にすると、短い範囲にできます。"
                    if p > 30
                    else ""
                )
            ),
        )

    # トランジション (クリップの境目の重なり) にかかる範囲は、分割後の重なりが変わるため扱わない
    affected_end = absolute + source_frames * fd
    for child in children:
        if child.tag != "transition":
            continue
        t_start = parse_time(child.get("offset", "0s"))
        t_end = t_start + parse_time(child.get("duration", "0s"))
        if absolute < t_end and t_start < affected_end:
            raise FcpAssistError(
                f"{number} 件目: 範囲がトランジションにかかっています (未対応)。",
                hint="トランジションの重なりを避けた範囲を指定してください。",
            )

    markers = [c for c in clip if c.tag in MARKER_TAGS]
    for marker in markers:
        m_start = marker.get("start")
        if m_start is not None and a <= parse_time(m_start) < b:
            raise FcpAssistError(
                f"{number} 件目: スローにする範囲に、"
                f"マーカー「{marker.get('value', '')}」があります。",
                hint="マーカーのない範囲にするか、先にマーカーを移動してください。",
            )

    slow_duration = slow_frames * fd
    delta = slow_duration - source_frames * fd

    has_before = a > source_start
    before = split_piece(
        clip, markers, lambda s: source_start <= s < a, keep_without_start=has_before
    )
    slow = split_piece(clip, [], lambda s: False)
    after = split_piece(
        clip, markers, lambda s: b <= s < clip_end, keep_without_start=not has_before
    )

    pieces: list[ET.Element] = []
    if a > source_start:
        set_times(before, offset, source_start, a - source_start, grid)
        pieces.append(before)
    slow_offset = offset + (a - source_start)
    set_times(slow, slow_offset, a / speed, slow_duration, grid)
    _insert_time_map(slow, asset_duration, speed, frame_sampling, grid)
    pieces.append(slow)
    if b < clip_end:
        set_times(after, slow_offset + slow_duration, b, clip_end - b, grid)
        pieces.append(after)

    index = children.index(clip)
    tail = clip.tail
    spine.remove(clip)
    for i, piece in enumerate(pieces):
        piece.tail = tail
        spine.insert(index + i, piece)

    # 以降のクリップを、延びた分だけ後ろへずらす
    for later in list(spine)[index + len(pieces) :]:
        if later.get("offset") is not None:
            later.set(
                "offset", format_time_on_grid(parse_time(later.get("offset", "0s")) + delta, grid)
            )

    info = {
        "range_number": number,
        "clip_name": clip.get("name", ""),
        "speed_percent": float(speed * 100),
        "source_range": {
            "start": format_time_on_grid(a, grid),
            "end": format_time_on_grid(b, grid),
            "seconds": round(float(b - a), 3),
        },
        "slow_seconds": round(float(slow_duration), 3),
        "added_seconds": round(float(delta), 3),
        "frame_sampling": frame_sampling,
    }
    return slow, delta, info


def find_clip(
    root: ET.Element, children: list[ET.Element], absolute: Fraction
) -> ET.Element | None:
    for item in children:
        if item.tag == "transition":
            continue
        offset = parse_time(item.get("offset", "0s"))
        if offset > absolute:
            continue
        duration = item_duration(root, item)
        if offset <= absolute < offset + duration:
            return item
    return None


def check_splittable(clip: ET.Element, number: int, what: str = "スロー") -> None:
    name = clip.get("name", "")
    if clip.tag != "asset-clip":
        raise FcpAssistError(
            f"{number} 件目: 「{clip.tag}」には{what}を付けられません (未対応)。",
            hint="動画のクリップ (asset-clip) の上の範囲を指定してください。",
        )
    if has_time_remap(clip):
        raise FcpAssistError(
            f"{number} 件目: クリップ「{name}」にはすでに速度変更があります。",
            hint="速度変更のないクリップの範囲を指定してください。",
        )
    if clip.get("audioStart") is not None or clip.get("audioDuration") is not None:
        raise FcpAssistError(
            f"{number} 件目: クリップ「{name}」は、音声の範囲だけを前後にずらした編集"
            " (J/L カット) です。分割すると音声の範囲が合わなくなるため、今は対応していません。",
            hint="音声のずらしのないクリップの範囲を指定してください。",
        )
    connected = [c.tag for c in clip if c.tag in _CONNECTED_TAGS]
    if connected:
        raise FcpAssistError(
            f"{number} 件目: クリップ「{name}」には、接続されたもの ({connected[0]} など) が"
            "付いています。分割すると位置がずれるため、今は対応していません。",
            hint="字幕などを付ける前のクリップで試してください。",
        )
    for child in clip:
        if child.find(".//keyframe") is not None or child.find(".//keyframeAnimation") is not None:
            raise FcpAssistError(
                f"{number} 件目: クリップ「{name}」にはキーフレームのある調整があり、"
                "分割できません (未対応)。"
            )


def source_asset_duration(root: ET.Element, clip: ET.Element, number: int) -> Fraction:
    ref = clip.get("ref")
    resources = root.find("resources")
    asset = None
    if resources is not None:
        asset = next((a for a in resources.findall("asset") if a.get("id") == ref), None)
    if asset is None:
        raise FcpAssistError(
            f"{number} 件目: クリップの素材 (asset {ref}) が見つかりません。",
            hint="書き出した FCPXML の resources に、素材の情報が必要です。",
        )
    if parse_time(asset.get("start", "0s")) != 0:
        raise FcpAssistError(
            f"{number} 件目: 素材の開始時間が 0 ではないため、今は対応していません (未対応)。"
        )
    return parse_time(asset.get("duration", "0s"))


def split_piece(
    clip: ET.Element,
    markers: list[ET.Element],
    keep: Callable[[Fraction], bool],
    *,
    keep_without_start: bool = False,
) -> ET.Element:
    """clip の複製を作る。マーカー類は、keep(開始時間) が真のものだけを残す。

    マーカーの挿入は、DTD の要素の並び順を守る insert_marker に任せる
    (マーカーより後ろに来る metadata や filter-* の手前に入る)。
    start を持たないマーカー類は、取りこぼさないよう keep_without_start の複製にだけ残す。
    """
    piece = copy.deepcopy(clip)
    for child in list(piece):
        if child.tag in MARKER_TAGS:
            piece.remove(child)
    for marker in markers:
        start = marker.get("start")
        wanted = keep_without_start if start is None else keep(parse_time(start))
        if wanted:
            insert_marker(piece, copy.deepcopy(marker))
    return piece


def set_times(
    piece: ET.Element, offset: Fraction, start: Fraction, duration: Fraction, grid: int
) -> None:
    piece.set("offset", format_time_on_grid(offset, grid))
    piece.set("start", format_time_on_grid(start, grid))
    piece.set("duration", format_time_on_grid(duration, grid))


def _insert_time_map(
    slow: ET.Element, asset_duration: Fraction, speed: Fraction, frame_sampling: str, grid: int
) -> None:
    """素材全体を (長さ ÷ 速度) に割り当てる 2 点の timeMap を、DTD の順序どおりの位置に入れる。"""
    time_map = ET.Element("timeMap", {"frameSampling": frame_sampling})
    ET.SubElement(time_map, "timept", {"time": "0s", "value": "0s", "interp": "smooth2"})
    ET.SubElement(
        time_map,
        "timept",
        {
            "time": format_time_on_grid(asset_duration / speed, grid),
            "value": format_time_on_grid(asset_duration, grid),
            "interp": "smooth2",
        },
    )
    index = 0
    for i, child in enumerate(slow):
        if child.tag in _BEFORE_TIMEMAP_TAGS:
            index = i + 1
    # 空白の整形 (意味は変わらない)
    if len(slow) > 0:
        time_map.tail = slow[0].tail if index == 0 else slow[index - 1].tail
    slow.insert(index, time_map)
