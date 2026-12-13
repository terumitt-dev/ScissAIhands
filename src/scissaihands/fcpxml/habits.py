"""過去の完成版から、編集の「事実」を数える (癖の学習の、最初の段階)。

数える仕事は正確さが大事なので、AI ではなくコードで行う。結果は、AI が癖を読み取って
スタイルガイドにまとめ、別の AI が事実と照らして検証するための材料になる。

- extract_facts: 1 つのプロジェクトの事実 (クリップの長さ、スロー、ズーム、タイトル、締めの形)
- summarize: 複数のプロジェクトの事実を、全体の傾向 (頻度・分布・よく使う見た目) にまとめる

数える範囲: 主ストーリーラインのクリップの長さ・スロー・ズームと、すべてのタイトル (重ねたものや
接続ストーリーラインの中も含む)。重ねたクリップや、接続ストーリーラインの中のクリップの、長さ・スロー・
ズームは、数えない。速度は、一定のスロー・早送り・速度ランプ・逆再生・止まった画像に分けて数える。

プロジェクト名やファイル名、素材の名前は入れない。タイトルの文字は、言い回しの癖を読むための
材料として、そのまま入れる (利用者自身の編集の文字)。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET  # noqa: S405
from collections import Counter
from fractions import Fraction
from typing import Any

from ..errors import FcpAssistError
from .profile import distribution
from .timecode import parse_time
from .timeline import SequenceInfo, has_time_remap, item_duration, sequence_for
from .titles import color_hex, is_emoji, position_value
from .zoom import frame_size

SCHEMA_VERSION = 1
MAX_TITLE_SAMPLES = 80
MAX_SAMPLE_CHARS = 60
# 本編のクリップとして数える要素 (背景の generator や空白は、含めない)
_CLIP_TAGS = frozenset({"asset-clip", "clip", "ref-clip", "mc-clip", "sync-clip"})
# この秒数までに始まるタイトル (締め以外) を、冒頭のタイトル (導入) と数える。
# 導入のない動画では、最初のテロップが導入に入るので、あくまで目安 (傾向を見るための区分)
OPENING_SECONDS = 5.0


def _seconds(value: Fraction) -> float:
    return round(float(value), 3)


def _speed_info(clip: ET.Element, duration: Fraction | None = None) -> dict[str, Any] | None:
    """クリップが、実際に使っている範囲の速度。速度変更がなければ None。

    timeMap は素材全体の速度の変化を持つが、クリップが使うのは、その一部 (start から duration
    の長さ。遅くしたあとの時間で) だけ。使っていない部分の速度変化は、数えない。
    ramp: 使っている範囲の中で速度が変わる。平均は意味を持たないので、区間ごとの速度を持つ。
    kind: slow (0 より大きく 100% 未満) / fast (100% 超) / normal / ramp (途中で速度が変わる) /
    reverse (逆再生。速度は負) / freeze (止まった画像)。逆再生と止まった画像は、スローに数えない。
    """
    time_map = clip.find("timeMap")
    if time_map is None:
        return None
    points = time_map.findall("timept")
    if len(points) < 2:
        return None
    pairs = [(parse_time(p.get("time", "0s")), parse_time(p.get("value", "0s"))) for p in points]
    if any(t1 <= t0 for (t0, _), (t1, _) in zip(pairs, pairs[1:], strict=False)):
        return None  # 時間が進まない (壊れた) 点は、数えない
    length = duration if duration is not None else parse_time(clip.get("duration", "0s"))
    begin = parse_time(clip.get("start", "0s"))
    end = begin + length
    if length <= 0:
        begin, end = pairs[0][0], pairs[-1][0]  # 長さが分からないときは、全体
    segments: list[float] = []
    for (t0, v0), (t1, v1) in zip(pairs, pairs[1:], strict=False):
        if min(t1, end) > max(t0, begin):  # 使っている範囲に、かかる区間だけ
            segments.append(round(float((v1 - v0) / (t1 - t0)) * 100, 1))
    if not segments:
        return None

    def value_at(t: Fraction) -> Fraction:
        """素材の時間 (点の間は直線でつなぐ)。範囲の外は、端の区間を延ばす。"""
        for (t0, v0), (t1, v1) in zip(pairs, pairs[1:], strict=False):
            if t <= t1:
                return v0 + (t - t0) * (v1 - v0) / (t1 - t0)
        (t0, v0), (t1, v1) = pairs[-2], pairs[-1]
        return v1 + (t - t1) * (v1 - v0) / (t1 - t0)

    span = end - begin
    average = round(float((value_at(end) - value_at(begin)) / span) * 100, 1) if span > 0 else 0.0
    ramp = len({*segments}) > 1
    if ramp:
        kind = "ramp"  # 平均は意味を持たない (平均が 100% でも、速度変化を使った実績として残す)
    else:
        average = segments[0]
        if average < 0:
            kind = "reverse"  # 逆再生。速さの大小とは、分けて数える
        elif average == 0:
            kind = "freeze"  # 止まった画像 (素材の時間が進まない)
        else:
            kind = "normal" if average == 100.0 else ("slow" if average < 100.0 else "fast")
    info: dict[str, Any] = {"speed_percent": average, "ramp": ramp, "kind": kind}
    if ramp:
        info["segment_speeds"] = segments
    return info


def _crop_scales(
    root: ET.Element, clip: ET.Element, seq: SequenceInfo
) -> tuple[float, float] | None:
    """切り抜き (パン) の、開始と終わりの倍率。1 = 画面全体。"""
    crop = clip.find("adjust-crop")
    if crop is None or crop.get("mode") != "pan":
        return None
    rects = crop.findall("pan-rect")
    if len(rects) != 2:
        return None
    try:
        width, _ = frame_size(root, clip, seq)
    except FcpAssistError:
        return None
    scales = []
    try:
        for rect in rects:
            visible = width - Fraction(rect.get("left", "0")) - Fraction(rect.get("right", "0"))
            if visible <= 0:
                return None
            scales.append(round(float(width / visible), 3))
    except (ValueError, ZeroDivisionError):
        return None  # 壊れた値は、数えない (全体を落とさない)
    return scales[0], scales[1]


def _title_fact(
    title: ET.Element,
    absolute: Fraction,
    effects: dict[str, str],
    seq: SequenceInfo,
    total: Fraction,
    *,
    in_tail: bool,
) -> dict[str, Any]:
    """タイトルの事実。absolute は、タイトルの開始 (タイムライン全体で。開始タイムコードを含む)。"""
    at = absolute - seq.tc_start
    style = title.find("text-style-def/text-style")
    boxes = [
        "".join("".join(run.itertext()) for run in box if run.tag == "text-style").strip()
        for box in title.findall("text")
    ]
    text = "".join(boxes)  # すべての文字の枠 (複数の枠を持つタイトルも)
    # 区分: 締めの中 (毎回同じ定型) / 冒頭 (導入) / それ以外 (テロップ)
    if in_tail:
        zone = "closing"
    elif at < Fraction(str(OPENING_SECONDS)):
        zone = "opening"
    else:
        zone = "telop"
    return {
        "zone": zone,
        "at_seconds": _seconds(at),
        "at": round(float(at / total), 3) if total > 0 else 0.0,
        "seconds": _seconds(parse_time(title.get("duration", "0s"))),
        "effect": effects.get(title.get("ref", ""), ""),
        "font": style.get("font") if style is not None else None,
        "font_size": style.get("fontSize") if style is not None else None,
        "color": color_hex(style.get("fontColor")) if style is not None else None,
        "position": position_value(title),
        "lane": title.get("lane"),
        "lines": boxes,
        "chars": len(text),
        "emoji": any(is_emoji(ch) for ch in text),
    }


def _collect_titles(
    item: ET.Element,
    item_start: Fraction,
    out: list[dict[str, Any]],
    effects: dict[str, str],
    seq: SequenceInfo,
    total: Fraction,
    *,
    in_tail: bool,
) -> None:
    """item の中 (重ねたもの・接続ストーリーラインを含む) のタイトルを、すべて集める。

    item_start は、item の start が、タイムライン全体で何秒に当たるか。重ねたものの offset は、
    親の start からの相対位置。接続ストーリーラインの中の要素の offset は、ストーリーラインの
    先頭の要素を基準にした位置。入れ子は、この規則で、順に絶対位置に直す。
    """
    origin = parse_time(item.get("start", "0s"))
    for child in item:
        if child.tag == "title":
            absolute = item_start + parse_time(child.get("offset", "0s")) - origin
            out.append(_title_fact(child, absolute, effects, seq, total, in_tail=in_tail))
        elif child.tag == "spine":  # 接続ストーリーライン
            line_start = item_start + parse_time(child.get("offset", "0s")) - origin
            members = [m for m in child if m.tag != "transition"]
            base = parse_time(members[0].get("offset", "0s")) if members else Fraction(0)
            for member in members:
                member_start = line_start + parse_time(member.get("offset", "0s")) - base
                if member.tag == "title":
                    out.append(
                        _title_fact(member, member_start, effects, seq, total, in_tail=in_tail)
                    )
                else:
                    _collect_titles(member, member_start, out, effects, seq, total, in_tail=in_tail)
        elif child.tag in _CLIP_TAGS or child.tag in ("video", "gap"):  # 重ねたクリップの中
            child_start = item_start + parse_time(child.get("offset", "0s")) - origin
            _collect_titles(child, child_start, out, effects, seq, total, in_tail=in_tail)


def extract_facts(root: ET.Element, seq: SequenceInfo) -> dict[str, Any]:
    """1 つのプロジェクト (seq) の事実を数える。root と元のファイルは変更しない。"""
    total = seq.duration
    if total <= 0:
        raise FcpAssistError(
            "長さが 0 のプロジェクトです。", hint="クリップが並んだ完成版を指定してください。"
        )
    resources = root.find("resources")
    effects = {
        e.get("id", ""): e.get("name", "")
        for e in (resources.findall("effect") if resources is not None else [])
    }
    facts: dict[str, Any] = {
        "duration_seconds": _seconds(total),
        "frame_rate": round(float(1 / seq.frame_duration), 3),
        "clip_seconds": [],
        "gaps": 0,
        "transitions": 0,
        "slowmo": [],
        "speed_ramps": 0,
        "zooms": [],
        "titles": [],
        "tail": [],
    }
    items = list(seq.spine)
    # 締め: 末尾の、背景・空白・タイトルの並び (先に決めて、その中のタイトルを区別する)
    tail: list[ET.Element] = []
    for item in reversed([i for i in items if i.tag != "transition"]):
        if item.tag in ("video", "gap", "title"):
            tail.append(item)
        else:
            break
    tail.reverse()  # 先頭から末尾の順に
    while tail and tail[0].tag != "video":  # 締めは、背景 (video) から始まる並びだけ
        tail.pop(0)
    tail.reverse()
    tail_ids = {id(t) for t in tail}
    for item in items:
        if item.tag == "transition":
            facts["transitions"] += 1
            continue
        if item.tag == "gap":
            facts["gaps"] += 1
        offset = parse_time(item.get("offset", "0s")) - seq.tc_start
        if item.tag in _CLIP_TAGS:
            duration = item_duration(root, item)
            facts["clip_seconds"].append(_seconds(duration))
            speed = _speed_info(item, duration) if has_time_remap(item) else None
            if speed is not None and speed["kind"] != "normal":
                facts["slowmo"].append(
                    {**speed, "seconds": _seconds(duration), "at": round(float(offset / total), 3)}
                )
                facts["speed_ramps"] += int(speed["ramp"])
            scales = _crop_scales(root, item, seq)
            if scales is not None:
                facts["zooms"].append(
                    {
                        "scale_start": scales[0],
                        "scale_end": scales[1],
                        "seconds": _seconds(duration),
                        "at": round(float(offset / total), 3),
                    }
                )
        in_tail = id(item) in tail_ids
        item_start = parse_time(item.get("offset", "0s"))
        if item.tag == "title":
            facts["titles"].append(
                _title_fact(item, item_start, effects, seq, total, in_tail=in_tail)
            )
        _collect_titles(item, item_start, facts["titles"], effects, seq, total, in_tail=in_tail)
    facts["titles"].sort(key=lambda t: t["at_seconds"])
    for item in reversed(tail):
        facts["tail"].append(
            {
                "kind": item.tag,
                "effect": effects.get(item.get("ref", ""), ""),
                "seconds": _seconds(item_duration(root, item)),
                "overlays": sum(1 for c in item if c.tag in ("video", "title", "asset-clip")),
            }
        )
    return facts


def extract_all(root: ET.Element) -> tuple[list[dict[str, Any]], list[str]]:
    """ファイルの中の、すべてのプロジェクトの事実と、数えられなかったものの理由。

    長さ 0 のプロジェクトは、黙って数えない。シーケンスの読み取りも含めて、プロジェクトごとに
    失敗を受け止める (1 つの失敗で、ほかのプロジェクトを止めない)。
    """
    facts: list[dict[str, Any]] = []
    skipped: list[str] = []
    for number, project in enumerate(root.iter("project"), start=1):
        try:
            seq = sequence_for(root, project)
            if seq is None or seq.duration <= 0:
                continue
            facts.append(extract_facts(root, seq))
        except (FcpAssistError, ValueError, ZeroDivisionError) as exc:
            reason = exc.message if isinstance(exc, FcpAssistError) else "値の形式が不正です"
            skipped.append(f"プロジェクト {number}: {reason}")
    return facts, skipped


def _rate(count: int, minutes: float) -> float:
    return round(count / minutes, 2) if minutes > 0 else 0.0


def summarize(projects: list[dict[str, Any]]) -> dict[str, Any]:
    """複数のプロジェクトの事実を、全体の傾向にまとめる。"""
    if not projects:
        raise FcpAssistError(
            "集計するプロジェクトがありません。", hint="完成版の FCPXML を指定してください。"
        )
    total = sum(p["duration_seconds"] for p in projects)
    minutes = total / 60
    clips = [Fraction(str(v)) for p in projects for v in p["clip_seconds"]]
    all_speed = [s for p in projects for s in p["slowmo"]]
    # スローの頻度・速度・長さは、一定の速度のスローだけで数える (ランプの平均や早送りは混ぜない)
    slow = [s for s in all_speed if s["kind"] == "slow"]
    zooms = [z for p in projects for z in p["zooms"]]
    titles = [t for p in projects for t in p["titles"]]
    opening = [t for t in titles if t["zone"] == "opening"]
    telops = [t for t in titles if t["zone"] == "telop"]
    texts = [t for t in telops if t["chars"]]
    n = len(projects)

    def share(check: Any) -> float:
        return round(sum(1 for p in projects if check(p)) / n, 2)

    def usage(rows: list[dict[str, Any]], key: str) -> list[list[Any]]:
        return [[k, c] for k, c in Counter(r[key] for r in rows if r.get(key)).most_common(12)]

    tails = Counter(
        tuple((t["kind"], t["effect"]) for t in p["tail"]) for p in projects if p["tail"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "projects": n,
        "total_minutes": round(minutes, 2),
        "duration_seconds": distribution([Fraction(str(p["duration_seconds"])) for p in projects]),
        "cuts": {
            "per_minute": _rate(len(clips), minutes),
            "length_seconds": distribution(clips),
            "gaps_per_minute": _rate(sum(p["gaps"] for p in projects), minutes),
            "transitions_per_minute": _rate(sum(p["transitions"] for p in projects), minutes),
        },
        "slowmo": {
            "share_of_projects": share(lambda p: any(x["kind"] == "slow" for x in p["slowmo"])),
            "per_minute": _rate(len(slow), minutes),
            "speed_percent": usage(slow, "speed_percent"),
            "seconds": distribution([Fraction(str(s["seconds"])) for s in slow]),
            "ramps": sum(1 for s in all_speed if s["kind"] == "ramp"),
            "fast_forward": sum(1 for s in all_speed if s["kind"] == "fast"),
            "reverse": sum(1 for s in all_speed if s["kind"] == "reverse"),
            "freeze": sum(1 for s in all_speed if s["kind"] == "freeze"),
        },
        "zoom": {
            "share_of_projects": share(lambda p: bool(p["zooms"])),
            "per_minute": _rate(len(zooms), minutes),
            "scale_end": distribution([Fraction(str(z["scale_end"])) for z in zooms]),
            "seconds": distribution([Fraction(str(z["seconds"])) for z in zooms]),
        },
        "telops": {
            "per_minute": _rate(len(telops), minutes),
            "seconds": distribution([Fraction(str(t["seconds"])) for t in telops]),
            "chars": distribution([Fraction(t["chars"]) for t in texts]),
            "emoji_share": round(sum(t["emoji"] for t in texts) / len(texts), 2) if texts else 0.0,
            "effects": usage(telops, "effect"),
            "fonts": usage(telops, "font"),
            "colors": usage(telops, "color"),
            "lanes": usage(telops, "lane"),
            "samples": [
                {
                    "text": " / ".join(t["lines"])[:MAX_SAMPLE_CHARS],
                    "seconds": t["seconds"],
                    "effect": t["effect"],
                }
                for t in texts[:MAX_TITLE_SAMPLES]
            ],
        },
        "opening": {
            "share_of_projects": share(lambda p: any(t["zone"] == "opening" for t in p["titles"])),
            "seconds": distribution([Fraction(str(t["seconds"])) for t in opening]),
            "effects": usage(opening, "effect"),
            "samples": [
                {"lines": [x[:MAX_SAMPLE_CHARS] for x in t["lines"]], "effect": t["effect"]}
                for t in opening[:MAX_TITLE_SAMPLES]
            ],
        },
        "closing": {
            "share_of_projects": round(sum(tails.values()) / n, 2) if tails else 0.0,
            "shapes": [[list(map(list, shape)), c] for shape, c in tails.most_common(5)],
            "seconds": distribution(
                [Fraction(str(sum(t["seconds"] for t in p["tail"]))) for p in projects if p["tail"]]
            ),
        },
    }
