"""過去の編集から「編集のくせ」(プロファイル) を作り、新しい素材に当てはめる (P5)。

build_profile:
    過去の完成版の FCPXML から、カットの長さ、見せ場 (マーカー) の前後に残す長さ、
    1 分あたりのカット数などを集計し、JSON にする。素材名やファイル名、マーカーの文言は
    入れない (集計の数値だけ)。素材と完成版の組 (raw / final) があれば、残した割合も出す。

apply_profile:
    プロファイルの数値で、タイムラインの各クリップを短くした粗編集を作る。

        マーカーがあるクリップ: マーカーの前後 (プロファイルの中央値) だけ残す
        長すぎるクリップ (90 パーセンタイルより長い): 先頭からカットの長さの中央値だけ残す
        それ以外: そのまま残す

    切り出しと保存は粗編集 (cuts.build_rough_cut) と同じ処理を使うので、音声と映像はずれない。

プロファイルの JSON は、ジャンルごとに 1 つ。schema_version で形式を区別する。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET  # noqa: S405
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from ..errors import FcpAssistError
from . import cuts
from .timecode import parse_time
from .timeline import SequenceInfo, has_time_remap, is_connected, item_duration, pick_sequence

SCHEMA_VERSION = 1
TOOL_NAME = "scissaihands"
# 名前を変える前 (fcp-assist-mcp) に保存したプロファイルも読めるようにする (内容は同じ)
ACCEPTED_TOOL_NAMES = (TOOL_NAME, "fcp-assist-mcp")
MAX_GENRE_LENGTH = 64
# 集計に使うマーカー (見せ場の印)。範囲を持つキーワードや評価は使わない。
_POINT_MARKER_TAGS = frozenset({"marker", "chapter-marker"})
# プロファイルの中で、値が秒であるべき項目
_SECONDS_KEYS = ("mean", "median", "p10", "p25", "p75", "p90", "min", "max")
NOT_MEASURED = ["silence_trim"]  # FCPXML だけでは測れないもの (音声の解析が必要)


@dataclass
class ProjectStats:
    """1 つのプロジェクト (タイムライン) から数えた値。名前などは持たない。"""

    duration: Fraction = Fraction(0)
    cut_lengths: list[Fraction] = field(default_factory=list)
    gaps: int = 0
    transitions: int = 0
    markers: int = 0
    margins_before: list[Fraction] = field(default_factory=list)
    margins_after: list[Fraction] = field(default_factory=list)
    connected: int = 0
    roles: dict[str, int] = field(default_factory=dict)


def collect_stats(root: ET.Element, project_name: str | None = None) -> ProjectStats:
    """プロジェクトの spine 直下を数える。"""
    seq = pick_sequence(root, project_name)
    stats = ProjectStats(duration=seq.duration)
    for item in seq.spine:
        if item.tag == "transition":
            stats.transitions += 1
            continue
        if item.tag == "gap":
            stats.gaps += 1
            continue
        start = parse_time(item.get("start", "0s"))
        duration = item_duration(root, item)
        if duration <= 0:
            continue
        stats.cut_lengths.append(duration)
        role = item.get("audioRole")
        if role:
            # "dialogue.dialogue-1" のようなサブロールは、メインのロール名にまとめる
            main = role.split(".", 1)[0][:MAX_GENRE_LENGTH]
            stats.roles[main] = stats.roles.get(main, 0) + 1
        stats.connected += sum(1 for c in item if is_connected(c))
        if has_time_remap(item):
            # 速度を変えたクリップは、マーカーの位置 (素材の時間) をタイムラインの時間に
            # 換算できないので、マーカーの数と前後の余白は集計しない (等速として数えると誤る)
            continue
        points = sorted(
            parse_time(m.get("start", "0s"))
            for m in item
            if m.tag in _POINT_MARKER_TAGS
            and start <= parse_time(m.get("start", "0s")) < start + duration
        )
        stats.markers += len(points)
        if points:
            stats.margins_before.append(points[0] - start)
            stats.margins_after.append(start + duration - points[-1])
    return stats


def percentile(sorted_values: list[float], q: float) -> float:
    """線形補間のパーセンタイル (q は 0〜1)。"""
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    low = math.floor(pos)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def distribution(values: list[Fraction]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    data = sorted(float(v) for v in values)
    return {
        "count": len(data),
        "mean": round(sum(data) / len(data), 3),
        "median": round(percentile(data, 0.5), 3),
        "p10": round(percentile(data, 0.1), 3),
        "p25": round(percentile(data, 0.25), 3),
        "p75": round(percentile(data, 0.75), 3),
        "p90": round(percentile(data, 0.9), 3),
        "min": round(data[0], 3),
        "max": round(data[-1], 3),
    }


def build_genre_profile(
    stats: list[ProjectStats], kept_ratios: list[float] | None = None
) -> dict[str, Any]:
    """複数のプロジェクトの集計から、1 ジャンル分のプロファイルを作る。"""
    if not stats:
        raise FcpAssistError("集計するプロジェクトがありません。")
    total = sum((s.duration for s in stats), Fraction(0))
    cuts_all = [c for s in stats for c in s.cut_lengths]
    if not cuts_all or total <= 0:
        raise FcpAssistError(
            "集計できるクリップがありません。",
            hint="クリップが並んだ完成版のプロジェクトを指定してください。",
        )
    minutes = float(total) / 60
    roles: dict[str, int] = {}
    for s in stats:
        for name, count in s.roles.items():
            roles[name] = roles.get(name, 0) + count
    role_total = sum(roles.values())
    ratios = kept_ratios or []
    return {
        "projects": len(stats),
        "total_duration_seconds": round(float(total), 3),
        "cut_length_seconds": distribution(cuts_all),
        "cuts_per_minute": round(len(cuts_all) / minutes, 3),
        "transitions_per_minute": round(sum(s.transitions for s in stats) / minutes, 3),
        "gaps_per_minute": round(sum(s.gaps for s in stats) / minutes, 3),
        "markers_per_minute": round(sum(s.markers for s in stats) / minutes, 3),
        "connected_per_minute": round(sum(s.connected for s in stats) / minutes, 3),
        "marker_margin_seconds": {
            "before": distribution([m for s in stats for m in s.margins_before]),
            "after": distribution([m for s in stats for m in s.margins_after]),
        },
        "audio_role_share": {
            name: round(count / role_total, 3) for name, count in sorted(roles.items())
        },
        "kept_ratio": (
            {
                "pairs": len(ratios),
                "mean": round(sum(ratios) / len(ratios), 3),
                "min": round(min(ratios), 3),
                "max": round(max(ratios), 3),
            }
            if ratios
            else None
        ),
        "not_measured": list(NOT_MEASURED),
    }


def kept_ratio(raw: ET.Element, final: ET.Element, raw_project=None, final_project=None) -> float:
    """素材 (raw) のタイムラインのうち、完成版 (final) に残った長さの割合。"""
    raw_seq = pick_sequence(raw, raw_project)
    final_seq = pick_sequence(final, final_project)
    if raw_seq.duration <= 0:
        raise FcpAssistError("素材側のプロジェクトの長さが 0 です。")
    return float(final_seq.duration / raw_seq.duration)


def check_genre(genre: Any) -> str:
    if not isinstance(genre, str) or not genre.strip():
        raise FcpAssistError(
            "genre が空です。", hint='ジャンル名 (例: "softball") を指定してください。'
        )
    text = genre.strip()
    if len(text) > MAX_GENRE_LENGTH or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise FcpAssistError(
            "genre に使えない文字が含まれているか、長すぎます。",
            hint=f"{MAX_GENRE_LENGTH} 文字以内の、改行などを含まない名前にしてください。",
        )
    return text


def new_profile_document(genres: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "tool": TOOL_NAME, "genres": genres}


# --- 読み込んだプロファイルの検査 -----------------------------------------------------------


def _number(value: Any, where: str, *, low: float = 0, high: float = 86400) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise FcpAssistError(f"プロファイルの {where} が数値ではありません。")
    if not low <= value <= high:
        raise FcpAssistError(f"プロファイルの {where} が範囲外です ({value})。")
    return float(value)


def _seconds_distribution(data: Any, where: str) -> dict[str, float] | None:
    if not isinstance(data, dict):
        raise FcpAssistError(f"プロファイルの {where} の形式が不正です。")
    count = data.get("count", 0)
    _number(count, f"{where}.count", high=10**9)
    if count == 0:
        return None
    return {key: _number(data.get(key), f"{where}.{key}") for key in _SECONDS_KEYS}


@dataclass(frozen=True)
class GenreRules:
    """当てはめに使う値 (秒)。"""

    cut_median: Fraction
    cut_p90: Fraction
    margin_before: Fraction | None
    margin_after: Fraction | None


def _fraction(seconds: float) -> Fraction:
    # JSON の小数は 3 桁に丸めて書いているので、ミリ秒の分数にする (2 進小数の誤差を持ち込まない)
    return Fraction(round(seconds * 1000), 1000)


def read_rules(profile: Any, genre: str) -> GenreRules:
    """プロファイルの JSON (dict) を検査し、当てはめに使う値を取り出す。"""
    if not isinstance(profile, dict) or profile.get("tool") not in ACCEPTED_TOOL_NAMES:
        raise FcpAssistError(
            "このツールで作ったプロファイルではありません。",
            hint="build_profile で作った JSON を指定してください。",
        )
    if profile.get("schema_version") != SCHEMA_VERSION:
        raise FcpAssistError(
            f"プロファイルの形式の版 ({profile.get('schema_version')!r}) に対応していません。",
            hint="build_profile で作り直してください。",
        )
    genres = profile.get("genres")
    if not isinstance(genres, dict):
        raise FcpAssistError("プロファイルにジャンルがありません。")
    if genre not in genres:
        names = "、".join(f"「{g}」" for g in sorted(genres)) or "(なし)"
        raise FcpAssistError(
            f"プロファイルにジャンル「{genre}」がありません。あるのは: {names}",
        )
    data = genres[genre]
    if not isinstance(data, dict):
        raise FcpAssistError(f"ジャンル「{genre}」の形式が不正です。")
    lengths = _seconds_distribution(data.get("cut_length_seconds"), "cut_length_seconds")
    if lengths is None or lengths["median"] <= 0 or lengths["p90"] <= 0:
        raise FcpAssistError("プロファイルにカットの長さがありません。")
    margins = data.get("marker_margin_seconds")
    if not isinstance(margins, dict):
        raise FcpAssistError("プロファイルの marker_margin_seconds の形式が不正です。")
    before = _seconds_distribution(margins.get("before"), "marker_margin_seconds.before")
    after = _seconds_distribution(margins.get("after"), "marker_margin_seconds.after")
    if _fraction(lengths["median"]) <= 0:
        raise FcpAssistError(
            "プロファイルのカットの長さが短すぎます (0.001 秒未満)。",
            hint="build_profile で作り直してください。",
        )
    return GenreRules(
        cut_median=_fraction(lengths["median"]),
        cut_p90=_fraction(max(lengths["p90"], lengths["median"])),
        margin_before=None if before is None else _fraction(before["median"]),
        margin_after=None if after is None else _fraction(after["median"]),
    )


# --- 当てはめ -------------------------------------------------------------------------------

DEFAULT_MARGIN = Fraction(2)  # プロファイルにマーカーの集計が無いときの、マーカーの前後 (秒)


def _margins(rules: GenreRules) -> tuple[Fraction, Fraction]:
    """マーカーの前後に残す長さ。プロファイルに集計が無いときだけ既定値 (0 秒は 0 秒のまま)。"""
    before = rules.margin_before if rules.margin_before is not None else DEFAULT_MARGIN
    after = rules.margin_after if rules.margin_after is not None else DEFAULT_MARGIN
    return before, after


def plan_ranges(
    root: ET.Element, seq: SequenceInfo, rules: GenreRules
) -> tuple[list[cuts.CutRange], list[dict[str, Any]]]:
    """各クリップのどこを残すかを決める。タイムライン先頭からの時間の範囲で返す。"""
    before, after = _margins(rules)
    ranges: list[cuts.CutRange] = []
    plan: list[dict[str, Any]] = []
    index = -1
    for item in seq.spine:
        if item.tag == "transition":
            continue
        index += 1
        offset = parse_time(item.get("offset", "0s")) - seq.tc_start
        start = parse_time(item.get("start", "0s"))
        duration = item_duration(root, item)
        end = offset + duration
        entry: dict[str, Any] = {"index": index, "kind": item.tag, "name": item.get("name", "")}
        if item.tag == "gap" or duration <= 0:
            entry["action"] = "removed"
            entry["reason"] = "空白 (gap) のため" if item.tag == "gap" else "長さが 0 のため"
            plan.append(entry)
            continue
        points = sorted(
            {
                offset + parse_time(m.get("start", "0s")) - start
                for m in item
                if m.tag in _POINT_MARKER_TAGS
                and start <= parse_time(m.get("start", "0s")) < start + duration
            }
        )
        if has_time_remap(item):
            # 速度を変えたクリップは、中の時間 (マーカーの位置) を換算できないので、丸ごと残す
            entry["action"] = "kept"
            entry["reason"] = "速度を変えたクリップのため"
            ranges.append(cuts.CutRange(offset, end))
        elif points:
            entry["action"] = "around_markers"
            entry["markers"] = len(points)
            for p in points:
                # 範囲の終わりは含まないので、後ろの余白が 0 でもマーカーの 1 フレームは残す
                lo = max(offset, p - before)
                hi = min(end, max(p + after, p + seq.frame_duration))
                ranges.append(cuts.CutRange(lo, hi))
        elif duration > rules.cut_p90:
            entry["action"] = "shortened"
            ranges.append(cuts.CutRange(offset, offset + rules.cut_median))
        else:
            entry["action"] = "kept"
            ranges.append(cuts.CutRange(offset, end))
        plan.append(entry)
    if not ranges:
        raise FcpAssistError("残せるクリップがありません。")
    return _merge(ranges), plan


def _merge(ranges: list[cuts.CutRange]) -> list[cuts.CutRange]:
    """重なる・接する範囲をまとめる (マーカーが多いと範囲の数が増えるため)。"""
    merged: list[cuts.CutRange] = []
    for r in sorted(ranges, key=lambda r: (r.start, r.end)):
        if merged and r.start <= merged[-1].end:
            last = merged[-1]
            merged[-1] = cuts.CutRange(last.start, max(last.end, r.end))
        else:
            merged.append(r)
    if len(merged) > cuts.MAX_RANGES_PER_CALL:
        raise FcpAssistError(
            f"残す範囲が多すぎます ({len(merged)} 件)。",
            hint=(
                f"1 回あたり {cuts.MAX_RANGES_PER_CALL} 件までです。プロジェクトを分けてください。"
            ),
        )
    return merged


def apply_rules(
    root: ET.Element,
    rules: GenreRules,
    project_name: str | None = None,
    *,
    new_name: str | None = None,
) -> dict[str, Any]:
    """プロファイルの値で、タイムラインを短くしたプロジェクトに置き換える (root を書き換える)。"""
    seq = pick_sequence(root, project_name)
    ranges, plan = plan_ranges(root, seq, rules)
    result = cuts.build_rough_cut(
        root,
        ranges,
        seq.project_name,
        pad_before=Fraction(0),
        pad_after=Fraction(0),
        new_name=new_name or f"{seq.project_name} くせ適用",
    )
    result["plan"] = plan
    before, after = _margins(rules)
    result["rules"] = {
        "cut_median_seconds": float(rules.cut_median),
        "cut_p90_seconds": float(rules.cut_p90),
        "margin_before_seconds": float(before),
        "margin_after_seconds": float(after),
        "margin_from_profile": rules.margin_before is not None and rules.margin_after is not None,
    }
    result["changed"] = result["duration_seconds"] != result["source_duration_seconds"]
    return result
