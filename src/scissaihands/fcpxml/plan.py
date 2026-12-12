"""編集プラン: 粗編集 → スロー → テロップを、まとめて 1 つの下書きにする。

プランは JSON。時刻はすべて「動画ファイルの先頭からの秒」で書く (理解メモの時刻と同じ)。
粗編集でつないだあとや、スローで長さが変わったあとの位置は、ここで換算する
(プランを書く側が、変わったあとの時刻を考えなくてよいように)。

    {
      "schema_version": 1,
      "title": "試合 下書き",           (省略可。できあがるプロジェクトの名前)
      "clip_index": 0,                  (省略可。素材の動画を使っているクリップの位置)
      "cuts":    [{"start": 10, "end": 18.5, "reason": "打球音"}],
      "slowmo":  [{"start": 12.3, "end": 13.1, "speed": 50, "reason": "打球"}],
      "zoom":    [{"start": 15, "end": 17, "to": {"x": 0.7, "y": 0.4, "scale": 1.5}}],
      "telops":  [{"time": 12.5, "text": "ナイス！", "duration": 1.2, "template": 0}]
    }

cuts を省くと、全体を残す。slowmo と telops の位置は、残す範囲の中でなければならない。
reason はプランを人が読むための説明で、編集には使わない。
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET  # noqa: S405
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from ..errors import FcpAssistError
from . import cuts, outro, slowmo, titles, zoom
from .timecode import format_time, parse_time, parse_user_time, snap_to_frame
from .timeline import (
    SequenceInfo,
    has_time_remap,
    item_duration,
    media_time_origin,
    pick_sequence,
)

SCHEMA_VERSION = 1
MAX_CUTS = 200
MAX_SLOWMO = 100
MAX_ZOOM = 100
MAX_TELOPS = 400
MAX_REASON_LENGTH = 200
MAX_TITLE_LENGTH = 120
_TOP_KEYS = frozenset(
    {"schema_version", "title", "clip_index", "cuts", "slowmo", "zoom", "telops", "intro", "outro"}
)
MAX_SOURCE_LENGTH = 1024
_PLAIN_DECIMAL = re.compile(r"-?[0-9]+(\.[0-9]+)?")
MAX_LINES = 5


@dataclass(frozen=True)
class Cut:
    start: Fraction
    end: Fraction
    reason: str = ""


@dataclass(frozen=True)
class Slow:
    start: Fraction
    end: Fraction
    speed: Fraction
    reason: str = ""


@dataclass(frozen=True)
class Zoom:
    """ズーム・パン。to は寄り先 (中心 x, y: 0〜1 と倍率)、from は寄る前 (省略は画面全体)。"""

    start: Fraction
    end: Fraction
    to: zoom.Region
    start_from: zoom.Region = zoom.FULL
    reason: str = ""


@dataclass(frozen=True)
class Telop:
    time: Fraction
    text: str
    duration: Fraction | None = None
    template: int = 0
    reason: str = ""
    lines: tuple[str, ...] = ()  # 2 つ目以降の文字の枠


@dataclass(frozen=True)
class Intro:
    """導入 (動画の最初のタイトル)。time は、できあがりの先頭からの秒 (既定は先頭)。"""

    text: str
    template: int = 0
    lines: tuple[str, ...] = ()  # 2 つ目以降の文字の枠 (例: 試合名、日付と場所)
    duration: Fraction | None = None
    time: Fraction = Fraction(0)
    reason: str = ""


@dataclass(frozen=True)
class Outro:
    """締め。source は、締めの元になる過去の FCPXML (許可されたパス)。"""

    source: str
    from_index: int | None = None  # 省略すると、末尾の「背景・空白・タイトル」の並びを自動で選ぶ
    reason: str = ""


@dataclass(frozen=True)
class Plan:
    title: str | None = None
    clip_index: int = 0
    cuts: list[Cut] = field(default_factory=list)
    slowmo: list[Slow] = field(default_factory=list)
    zoom: list[Zoom] = field(default_factory=list)
    telops: list[Telop] = field(default_factory=list)
    intro: Intro | None = None
    outro: Outro | None = None


# --- 検査 -----------------------------------------------------------------------------------


def _fail(where: str, problem: str, hint: str) -> FcpAssistError:
    return FcpAssistError(f"プランの{where}: {problem}", hint=hint)


def _seconds(value: Any, where: str) -> Fraction:
    """秒 (数値か文字列) を Fraction にする。真偽値・NaN・無限大・負の値は受け付けない。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise _fail(where, "時刻は数値で指定してください。", "例: 12.5")
    if isinstance(value, float) and not math.isfinite(value):
        raise _fail(where, "時刻が数値ではありません。", "有限の数値で指定してください。")
    result = parse_user_time(str(value))
    if result < 0 or result > 86400:
        raise _fail(where, "時刻が範囲外です。", "0 以上 86400 秒以下で指定してください。")
    return result


def _reason(item: dict[str, Any], where: str) -> str:
    reason = item.get("reason", "")
    if not isinstance(reason, str) or len(reason) > MAX_REASON_LENGTH:
        raise _fail(where, "reason が不正です。", f"{MAX_REASON_LENGTH} 文字以内の文字列にします。")
    return reason


def _items(data: dict[str, Any], key: str, limit: int) -> list[dict[str, Any]]:
    items = data.get(key, [])
    if not isinstance(items, list):
        raise _fail(key, "配列ではありません。", f"{key} は [ ... ] の形にしてください。")
    if len(items) > limit:
        raise _fail(key, f"多すぎます ({len(items)} 件)。", f"{limit} 件までです。")
    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise _fail(f" {key} {number} 件目", "形式が不正です。", "{ ... } の形にしてください。")
    return items


def _no_unknown(item: dict[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(item) - allowed)
    if unknown:
        raise _fail(
            where, f"知らない項目があります: {', '.join(unknown)}", "綴りを確認してください。"
        )


def parse_plan(data: Any) -> Plan:
    """JSON を読んだ値 (dict) を検査して、Plan にする。"""
    if not isinstance(data, dict):
        raise _fail("形式", "全体が { ... } ではありません。", "プランは JSON のオブジェクトです。")
    _no_unknown(data, _TOP_KEYS, "形式")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise _fail(
            "版",
            f"schema_version が {SCHEMA_VERSION} ではありません。",
            "新しいプランを作ってください。",
        )
    title = data.get("title")
    if title is not None and (not isinstance(title, str) or not 0 < len(title) <= MAX_TITLE_LENGTH):
        raise _fail("title", "不正です。", f"1〜{MAX_TITLE_LENGTH} 文字の文字列にしてください。")
    clip_index = data.get("clip_index", 0)
    if isinstance(clip_index, bool) or not isinstance(clip_index, int) or clip_index < 0:
        raise _fail("clip_index", "不正です。", "0 以上の整数にしてください。")

    parsed_cuts: list[Cut] = []
    for n, item in enumerate(_items(data, "cuts", MAX_CUTS), start=1):
        where = f" cuts {n} 件目"
        _no_unknown(item, frozenset({"start", "end", "reason"}), where)
        if "start" not in item or "end" not in item:
            raise _fail(where, "start と end が必要です。", '{"start": 10, "end": 18.5} の形です。')
        start, end = _seconds(item["start"], where), _seconds(item["end"], where)
        if end <= start:
            raise _fail(where, "end が start より後ではありません。", "end を大きくしてください。")
        parsed_cuts.append(Cut(start, end, _reason(item, where)))

    parsed_slow: list[Slow] = []
    for n, item in enumerate(_items(data, "slowmo", MAX_SLOWMO), start=1):
        where = f" slowmo {n} 件目"
        _no_unknown(item, frozenset({"start", "end", "speed", "reason"}), where)
        if "start" not in item or "end" not in item:
            raise _fail(where, "start と end が必要です。", '{"start": 12, "end": 13} の形です。')
        start, end = _seconds(item["start"], where), _seconds(item["end"], where)
        if end <= start:
            raise _fail(where, "end が start より後ではありません。", "end を大きくしてください。")
        speed = slowmo.speed_from_percent(item.get("speed", 50))  # 省略は標準の 50%
        parsed_slow.append(Slow(start, end, speed, _reason(item, where)))

    parsed_zoom: list[Zoom] = []
    for n, item in enumerate(_items(data, "zoom", MAX_ZOOM), start=1):
        where = f" zoom {n} 件目"
        _no_unknown(item, frozenset({"start", "end", "to", "from", "reason"}), where)
        if "start" not in item or "end" not in item or "to" not in item:
            raise _fail(
                where, "start・end・to が必要です。", '"to": {"x": 0.7, "y": 0.4, "scale": 1.5}'
            )
        start, end = _seconds(item["start"], where), _seconds(item["end"], where)
        if end <= start:
            raise _fail(where, "end が start より後ではありません。", "end を大きくしてください。")
        target = _region(item["to"], where + " (to)")
        origin = (
            _region(item["from"], where + " (from)") if item.get("from") is not None else zoom.FULL
        )
        parsed_zoom.append(Zoom(start, end, target, origin, _reason(item, where)))

    parsed_telops: list[Telop] = []
    for n, item in enumerate(_items(data, "telops", MAX_TELOPS), start=1):
        where = f" telops {n} 件目"
        _no_unknown(
            item, frozenset({"time", "text", "duration", "template", "reason", "lines"}), where
        )
        if "time" not in item or "text" not in item:
            raise _fail(
                where, "time と text が必要です。", '{"time": 12.5, "text": "..."} の形です。'
            )
        text = titles.validate_text(item["text"], n)
        duration = None
        if item.get("duration") is not None:
            duration = _seconds(item["duration"], where)
            if duration <= 0:
                raise _fail(where, "duration が 0 以下です。", "0 より大きくしてください。")
        template = item.get("template", 0)
        if isinstance(template, bool) or not isinstance(template, int) or template < 0:
            raise _fail(where, "template が不正です。", "0 以上の整数にしてください。")
        parsed_telops.append(
            Telop(
                _seconds(item["time"], where),
                text,
                duration,
                template,
                _reason(item, where),
                _lines(item, where),
            )
        )
    return Plan(
        title,
        clip_index,
        parsed_cuts,
        parsed_slow,
        parsed_zoom,
        parsed_telops,
        _parse_intro(data.get("intro")),
        _parse_outro(data.get("outro")),
    )


def _region(value: Any, where: str) -> zoom.Region:
    """{"x": 0.7, "y": 0.4, "scale": 1.5} を検査する。x と y の省略は中心。"""
    if not isinstance(value, dict):
        raise _fail(where, "形式が不正です。", '{"x": 0.7, "y": 0.4, "scale": 1.5} の形にします。')
    _no_unknown(value, frozenset({"x", "y", "scale"}), where)

    def number(key: str, default: str) -> Fraction:
        raw = value.get(key, default)
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            raise _fail(where, f"{key} は数値で指定してください。", "例: 0.5")
        if isinstance(raw, float) and not math.isfinite(raw):
            raise _fail(where, f"{key} が数値ではありません。", "有限の数値にしてください。")
        text = str(raw).strip()
        if not _PLAIN_DECIMAL.fullmatch(text) and not isinstance(raw, float):
            raise _fail(
                where, f"{key} の書き方が不正です ({raw!r})。", "0.5 のような小数にします。"
            )
        return Fraction(text)  # 10 進数として、厳密に分数にする (時刻の書き方 12s などは使わない)

    region = zoom.Region(number("x", "0.5"), number("y", "0.5"), number("scale", "1"))
    try:
        zoom.validate_region(region, where)
    except FcpAssistError as exc:
        raise _fail(
            where, "範囲外です。", exc.hint or "x と y は 0〜1、scale は 1〜4 です。"
        ) from None
    return region


def _lines(item: dict[str, Any], where: str) -> tuple[str, ...]:
    """2 つ目以降の文字の枠。文字列の配列 (空の文字も可)。"""
    value = item.get("lines", [])
    if not isinstance(value, list) or len(value) > MAX_LINES:
        raise _fail(
            where, "lines が不正です。", f"文字列の配列にしてください (最大 {MAX_LINES} つ)。"
        )
    return tuple(titles.validate_line(line, 0) for line in value)


def _parse_intro(value: Any) -> Intro | None:
    if value is None:
        return None
    where = " intro"
    if not isinstance(value, dict):
        raise _fail(where, "形式が不正です。", '{"text": "試合名"} の形にしてください。')
    _no_unknown(
        value, frozenset({"text", "template", "lines", "duration", "time", "reason"}), where
    )
    if "text" not in value:
        raise _fail(where, "text が必要です。", '{"text": "試合名"} の形です。')
    text = titles.validate_text(value["text"], 1)
    template = value.get("template", 0)
    if isinstance(template, bool) or not isinstance(template, int) or template < 0:
        raise _fail(where, "template が不正です。", "0 以上の整数にしてください。")
    duration = None
    if value.get("duration") is not None:
        duration = _seconds(value["duration"], where)
        if duration <= 0:
            raise _fail(where, "duration が 0 以下です。", "0 より大きくしてください。")
    at = _seconds(value["time"], where) if value.get("time") is not None else Fraction(0)
    return Intro(text, template, _lines(value, where), duration, at, _reason(value, where))


def _parse_outro(value: Any) -> Outro | None:
    if value is None:
        return None
    where = " outro"
    if not isinstance(value, dict):
        raise _fail(where, "形式が不正です。", '{"source": "過去.fcpxmld"} の形にしてください。')
    _no_unknown(value, frozenset({"source", "from_index", "reason"}), where)
    source = value.get("source")
    if not isinstance(source, str) or not 0 < len(source) <= MAX_SOURCE_LENGTH or "\x00" in source:
        raise _fail(where, "source が不正です。", "締めの元にする過去の FCPXML のパスを書きます。")
    index = value.get("from_index")
    if index is not None and (isinstance(index, bool) or not isinstance(index, int) or index < 0):
        raise _fail(where, "from_index が不正です。", "0 以上の整数にしてください。")
    return Outro(source, index, _reason(value, where))


# --- 人が読む形 ------------------------------------------------------------------------------


def _mmss(value: Fraction) -> str:
    seconds = float(value)
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def describe(plan: Plan) -> list[str]:
    """承認してもらうために、プランを 1 行ずつの日本語にする。"""
    lines: list[str] = []
    if plan.cuts:
        kept = sum(float(c.end - c.start) for c in plan.cuts)
        lines.append(f"粗編集: {len(plan.cuts)} か所を残してつなぐ (合計 約 {kept:.0f} 秒)")
        lines += [
            f"  残す {_mmss(c.start)}〜{_mmss(c.end)}" + (f"  ({c.reason})" if c.reason else "")
            for c in plan.cuts
        ]
    else:
        lines.append("粗編集: しない (全体を残す)")
    if plan.slowmo:
        lines.append(f"スロー: {len(plan.slowmo)} か所")
        lines += [
            f"  {_mmss(s.start)}〜{_mmss(s.end)} を {float(s.speed * 100):g}%"
            + (f"  ({s.reason})" if s.reason else "")
            for s in plan.slowmo
        ]
    if plan.zoom:
        lines.append(f"ズーム・パン: {len(plan.zoom)} か所")
        lines += [
            f"  {_mmss(z.start)}〜{_mmss(z.end)} を、({float(z.to.x):g}, {float(z.to.y):g}) へ"
            f" {float(z.to.scale):g} 倍" + (f"  ({z.reason})" if z.reason else "")
            for z in plan.zoom
        ]
    if plan.telops:
        lines.append(f"テロップ: {len(plan.telops)} 件")
        lines += [f"  {_mmss(t.time)}  「{' / '.join([t.text, *t.lines])}」" for t in plan.telops]
    if plan.intro:
        shown = " / ".join([plan.intro.text, *plan.intro.lines])
        lines.append(
            f"導入: 「{shown}」を、{_mmss(plan.intro.time)} から"
            + (f"  ({plan.intro.reason})" if plan.intro.reason else "")
        )
    if plan.outro:
        which = (
            "末尾の自動判定"
            if plan.outro.from_index is None
            else f"{plan.outro.from_index} 番目から"
        )
        lines.append(
            f"締め: 「{plan.outro.source}」の{which}を、最後に付ける"
            + (f"  ({plan.outro.reason})" if plan.outro.reason else "")
        )
    return lines


# --- 換算と実行 -----------------------------------------------------------------------------


def _source_shift(root: ET.Element, seq: SequenceInfo, clip: ET.Element) -> Fraction:
    """動画ファイルの先頭からの秒を、素材のタイムラインの時刻にするための足し算の値。"""
    origin = media_time_origin(root, clip)
    offset = parse_time(clip.get("offset", "0s"))
    return (offset - seq.tc_start) + origin - parse_time(clip.get("start", "0s"))


def _check_clip(seq: SequenceInfo, index: int) -> ET.Element:
    children = list(seq.spine)
    if index >= len(children) or children[index].tag == "transition":
        raise FcpAssistError(
            f"clip_index {index} にクリップがありません。",
            hint="fcp_read_timeline の index (spine 直下の位置) を指定してください。",
        )
    clip = children[index]
    if has_time_remap(clip):
        raise FcpAssistError(
            "速度変更されたクリップは、動画の秒からの換算ができません。",
            hint="速度を変える前の素材のプロジェクトを使ってください。",
        )
    return clip


def _slow_segments(
    slows: list[tuple[Fraction, Fraction, Fraction]], fd: Fraction
) -> list[tuple[Fraction, Fraction, Fraction]]:
    """スローの範囲を、実際に適用される (開始, 素材側の長さ, 速度) にする。

    slowmo._apply_one と同じ丸め (フレーム境界、速度の分子の倍数フレーム) を行う。
    """
    out = []
    for start, end, speed in slows:
        t0 = snap_to_frame(start, fd)
        frames = max(1, round((end - t0) / fd))
        units = max(1, round(frames / speed.numerator))
        out.append((t0, speed.numerator * units * fd, speed))
    return sorted(out)


def apply_plan(
    root: ET.Element,
    plan: Plan,
    templates: list[titles.Template],
    project_name: str | None = None,
    outro_tail: outro.Tail | None = None,
) -> dict[str, Any]:
    """root (FCPXML) に、プランの粗編集・スロー・テロップ・締めを、この順に適用する。

    root は呼び出し側が読み込んだ複製。途中で失敗したら例外にし、呼び出し側は保存しない。
    """
    seq = pick_sequence(root, project_name)
    clip = _check_clip(seq, plan.clip_index)
    shift = _source_shift(root, seq, clip)
    lower = parse_time(clip.get("offset", "0s")) - seq.tc_start
    upper = lower + item_duration(root, clip)
    fd = seq.frame_duration

    # 1. 粗編集 (動画の秒 → 素材のタイムラインの時刻 → 粗編集後の時刻)
    windows: list[tuple[Fraction, Fraction]] = []
    result_name = project_name
    summary: dict[str, Any] = {}
    if plan.cuts:
        ranges = [cuts.CutRange(c.start, c.end) for c in plan.cuts]
        windows = cuts.plan_windows(
            root, seq, ranges, Fraction(0), Fraction(0), "media", plan.clip_index
        )
        name = plan.title or f"{seq.project_name} 下書き"
        summary["cuts"] = cuts.build_rough_cut(
            root,
            ranges,
            project_name,
            pad_before=Fraction(0),
            pad_after=Fraction(0),
            time_basis="media",
            clip_index=plan.clip_index,
            new_name=name,
        )
        result_name = name
    elif plan.title:  # 粗編集をしないときも、できあがりのプロジェクトの名前は、プランのとおりにする
        for project in root.iter("project"):
            if project.find("sequence") is seq.element:
                project.set("name", plan.title)
        result_name = plan.title
    starts: list[Fraction] = []
    cursor = Fraction(0)
    for t0, t1 in windows:
        starts.append(cursor)
        cursor += t1 - t0

    def locate(raw: Fraction, what: str, seconds: Fraction) -> int:
        """素材のタイムラインの時刻 raw が、残す範囲のどれに入るか (終わりは含まない)。"""
        if not windows:
            if not lower <= raw < upper:
                raise FcpAssistError(
                    f"{what}の時刻 {float(seconds):g} 秒は、クリップで使われている範囲の外です。",
                    hint=(
                        f"動画の {float(lower - shift):g}〜{float(upper - shift):g} 秒の中で"
                        "指定してください。"
                    ),
                )
            return 0
        for number, (t0, t1) in enumerate(windows):
            if t0 <= raw < t1:  # 終わりの時刻は、その範囲には入らない (次の範囲の場面になるため)
                return number
        raise FcpAssistError(
            f"{what}の時刻 {float(seconds):g} 秒は、残す範囲の外です。",
            hint="cuts で残す範囲の中に入れるか、cuts に範囲を足してください。",
        )

    def to_cut_time(seconds: Fraction, what: str) -> Fraction:
        """動画の秒を、粗編集後のタイムラインの時刻にする。"""
        raw = seconds + shift
        number = locate(raw, what, seconds)
        if not windows:
            return raw
        return starts[number] + (raw - windows[number][0])

    def to_cut_range(start: Fraction, end: Fraction, what: str) -> tuple[Fraction, Fraction]:
        """範囲 (開始・終わり) を、粗編集後の時刻にする。終わりは、範囲の終端と同じでもよい。"""
        raw_start, raw_end = start + shift, end + shift
        number = locate(raw_start, f"{what}の開始", start)
        t0, t1 = windows[number] if windows else (lower, upper)
        if raw_end > t1:
            if raw_end <= (upper if not windows else windows[-1][1]):
                raise FcpAssistError(
                    f"{what}が、残す範囲の境目をまたいでいます。",
                    hint="範囲を、1 つの残す範囲の中に収めてください。",
                )
            raise FcpAssistError(
                f"{what}の終わり {float(end):g} 秒は、残す範囲の外です。",
                hint="cuts で残す範囲の中に入れるか、cuts に範囲を足してください。",
            )
        base = starts[number] if windows else Fraction(0)
        origin = t0 if windows else Fraction(0)
        return base + (raw_start - origin), base + (raw_end - origin)

    # 2. スロー (粗編集後の時刻で適用する)
    slow_after: list[tuple[Fraction, Fraction, Fraction]] = []
    if plan.slowmo:
        specs: list[slowmo.SlowSpec] = []
        for n, s in enumerate(plan.slowmo, start=1):
            a, b = to_cut_range(s.start, s.end, f"スロー {n} 件目")
            specs.append(slowmo.SlowSpec(a, b, s.speed))
        seq_now = pick_sequence(root, result_name)
        summary["slowmo"] = slowmo.apply_slowmo(root, specs, result_name, time_basis="timeline")
        slow_after = _slow_segments(
            [(x.start, x.end, x.speed) for x in specs], seq_now.frame_duration
        )

    def slow_shifted(t: Fraction) -> Fraction:
        """粗編集後の時刻 t を、スローで長さが変わったあとの時刻にする。"""
        shifted = t
        for start, source_len, speed in slow_after:
            if start + source_len <= t:
                shifted += source_len * (1 / speed - 1)
            elif start <= t:
                shifted += (t - start) * (1 / speed - 1)
        return shifted

    def to_final_time(seconds: Fraction, what: str) -> Fraction:
        return slow_shifted(to_cut_time(seconds, what))

    # 2.5 ズーム・パン (スローのあと、テロップのまえ。長さは変わらない)
    if plan.zoom:
        zoom_specs: list[zoom.ZoomSpec] = []
        for n, z in enumerate(plan.zoom, start=1):
            a, b = to_cut_range(z.start, z.end, f"ズーム {n} 件目")
            # 実際に適用されるのと同じ、フレーム境界の範囲にしてから、スローとの重なりを見る
            first, span = zoom.snap_range(a, b, fd)
            last = first + span
            for start, source_len, _speed in slow_after:
                end = start + source_len
                if not (first < end and start < last):
                    continue
                # 丸めで 1 フレームだけ食い込む (接しているだけの指定) ときは、ズームを詰める
                if start <= first and end - first <= fd and end < last:
                    first = end
                elif last - start <= fd and start > first:
                    last = start
                else:
                    raise FcpAssistError(
                        f"ズーム {n} 件目が、スローの範囲と重なっています。",
                        hint="スローと重ならない範囲にしてください (重なりは未対応)。",
                    )
            zoom_specs.append(
                zoom.ZoomSpec(slow_shifted(first), slow_shifted(last), z.to, z.start_from)
            )
        summary["zoom"] = zoom.apply_zoom(root, zoom_specs, result_name)

    # 3. テロップ (スローで延びたあとの時刻で付ける)
    if plan.telops:
        requests = [
            titles.TitleRequest(
                time=to_final_time(t.time, f"テロップ {n} 件目"),
                text=t.text,
                template=t.template,
                duration=t.duration,
                lines=t.lines,
            )
            for n, t in enumerate(plan.telops, start=1)
        ]
        placed: list[dict[str, Any]] = []
        for i in range(0, len(requests), titles.MAX_TITLES_PER_CALL):  # 1 回の上限ごとに分ける
            chunk = requests[i : i + titles.MAX_TITLES_PER_CALL]
            placed += titles.add_titles(root, chunk, templates, result_name)
        summary["telops"] = placed
    if plan.intro is not None:  # 導入は、できあがりの時刻 (換算なし) で付ける
        request = titles.TitleRequest(
            time=plan.intro.time,
            text=plan.intro.text,
            template=plan.intro.template,
            duration=plan.intro.duration,
            lines=plan.intro.lines,
        )
        summary["intro"] = titles.add_titles(root, [request], templates, result_name)[0]
    if plan.outro is not None:
        if outro_tail is None:
            raise FcpAssistError(
                "締めの元の FCPXML が読み込まれていません。",
                hint="outro.source を確認してください。",
            )
        summary["outro"] = outro.append_tail(root, outro_tail, result_name)  # 最後に付ける
    summary["project"] = result_name or seq.project_name
    summary["fd"] = format_time(fd)
    return summary
