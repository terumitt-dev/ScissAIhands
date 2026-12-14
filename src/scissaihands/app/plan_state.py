"""プラン画面の状態 (画面に依存しない)。

AI や suggest が作ったプランに、利用者が加える直し (ON/OFF、時刻の微調整、テロップの文字) を持つ。
承認してはじめて、作成に渡せるプラン (schema_version 1 の dict) が取り出せる。
承認のあとで何か直すと、承認は取り消される (見ていないものを作らないため)。
Qt は import しない。
"""

from __future__ import annotations

import copy
from decimal import Decimal
from typing import Any

from ..errors import FcpAssistError
from ..fcpxml import plan as planlib
from ..fcpxml import titles
from ..fcpxml.timecode import parse_user_time

DRAFT = "draft"  # 案のまま
EDITED = "edited"  # 利用者が直した
APPROVED = "approved"  # 承認した (作成に渡せる)
BUILT = "built"  # 下書きを作った

KINDS = ("cuts", "slowmo", "zoom", "telops")
KIND_LABEL = {"cuts": "カット", "slowmo": "スロー", "zoom": "ズーム", "telops": "テロップ"}
STEP_S = Decimal("0.1")  # 微調整の単位 (秒)
MIN_SPAN_S = Decimal("0.1")  # 区間の最短の長さ
_RANGE_FIELDS = {"start", "end"}


def _num(value: Any) -> Decimal:
    """プランの時刻 (数、"12.5"、"1s"、"300/24s") を Decimal にする (parse_plan と同じ表記)。"""
    seconds = parse_user_time(str(value))
    return Decimal(seconds.numerator) / Decimal(seconds.denominator)


def _out(value: Decimal) -> float:
    return float(round(value, 3))


class PlanState:
    def __init__(self, data: dict[str, Any], duration_s: float | None = None) -> None:
        # 作る前の検査と同じ規則で、形が正しいプランだけを受け付ける
        planlib.parse_plan(data)
        self._data = copy.deepcopy(data)
        self._on: dict[str, list[bool]] = {k: [True] * len(self._data.get(k, [])) for k in KINDS}
        # "intro": null は、parse_plan と同じく導入なしとして扱う
        if self._data.get("intro") is None:
            self._data.pop("intro", None)
        self._intro_on = "intro" in self._data
        self.duration_s = duration_s
        self.status = DRAFT

    # --- 読む -----------------------------------------------------------------------------

    def count(self, kind: str) -> int:
        return len(self._on[self._kind(kind)])

    def item(self, kind: str, index: int) -> dict[str, Any]:
        """項目のコピー。画面の表示用 (書き換えても状態には影響しない)。"""
        self._check(kind, index)
        return copy.deepcopy(self._data[kind][index])

    def enabled(self, kind: str, index: int) -> bool:
        self._check(kind, index)
        return self._on[kind][index]

    @property
    def title(self) -> str | None:
        return self._data.get("title")

    @property
    def intro(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._data["intro"]) if "intro" in self._data else None

    @property
    def intro_enabled(self) -> bool:
        return self._intro_on

    # --- 直す -----------------------------------------------------------------------------

    def set_enabled(self, kind: str, index: int, on: bool) -> None:
        self._check(kind, index)
        if self._on[kind][index] != bool(on):
            self._on[kind][index] = bool(on)
            self._touched()

    def set_intro_enabled(self, on: bool) -> None:
        if "intro" not in self._data:
            raise FcpAssistError("導入の案がありません。")
        if self._intro_on != bool(on):
            self._intro_on = bool(on)
            self._touched()

    def nudge(self, kind: str, index: int, field: str, steps: int) -> float:
        """時刻を 0.1 秒 × steps ずらす。範囲を外れるときは、何も変えずに断る。新しい値を返す。"""
        self._check(kind, index)
        item = self._data[kind][index]
        allowed = {"time"} if kind == "telops" else _RANGE_FIELDS
        if field not in allowed:
            raise FcpAssistError(f"{KIND_LABEL[kind]}では '{field}' はずらせません。")
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise FcpAssistError("ずらす量は整数 (0.1 秒の何回分か) で指定してください。")
        new = _num(item[field]) + STEP_S * steps
        self._check_value(kind, item, field, new)
        item[field] = _out(new)
        self._touched()
        return item[field]

    def set_telop_text(self, index: int, text: str) -> None:
        self._check("telops", index)
        self._data["telops"][index]["text"] = titles.validate_text(text, index + 1)
        self._touched()

    def set_intro_text(self, text: str) -> None:
        if "intro" not in self._data:
            raise FcpAssistError("導入の案がありません。")
        self._data["intro"]["text"] = titles.validate_text(text, 1)
        self._touched()

    # --- 確かめる・承認する ----------------------------------------------------------------

    def problems(self) -> list[str]:
        """いまの状態のままでは、承認できない理由。空なら承認できる。"""
        found: list[str] = []
        kept = self._kept_cuts()
        for earlier, later in _overlaps([(a, b, 0) for a, b in kept]):
            found.append(f"カットが重なっています ({_span(earlier[:2])} と {_span(later[:2])})。")
        # 作成側 (cuts.plan_windows) と同じく、接する・重なるカットは 1 つの範囲として見て、
        # 動画の長さで切る。カットがなければ、動画の全体が残す範囲 (長さが分からなければ見ない)
        windows = _merge(kept)
        where = "残すカットの外" if kept else "動画の範囲の外"
        check = bool(kept)
        if self.duration_s is not None:
            end = _num(self.duration_s)
            # 動画の終わり以降から始まるカットは、作成側で範囲の外として断られる
            for i, item in self._enabled("cuts"):
                if _num(item["start"]) >= end:
                    found.append(f"カット {i + 1} 件目が、動画の範囲の外にあります。")
            windows = [(a, min(b, end)) for a, b in windows if a < end] if kept else [(0, end)]
            check = True
        for kind in ("slowmo", "zoom"):
            for i, item in self._enabled(kind):
                if check and not _inside(windows, _num(item["start"]), _num(item["end"])):
                    found.append(f"{KIND_LABEL[kind]} {i + 1} 件目が、{where}にあります。")
            # 同じ種類どうしの重なりは、作成側 (slowmo / zoom) で断られる。接するだけならよい
            spans = [(_num(it["start"]), _num(it["end"]), i) for i, it in self._enabled(kind)]
            for earlier, later in _overlaps(spans):
                pair = f"{earlier[2] + 1} 件目と {later[2] + 1} 件目"
                found.append(f"{KIND_LABEL[kind]} {pair}が重なっています。")
        for i, item in self._enabled("telops"):
            # テロップは、範囲の終わりの時刻を含めない (動画の終わりも同じ。作成の規則と同じ)
            if check and not _holds(windows, _num(item["time"])):
                found.append(f"テロップ {i + 1} 件目が、{where}にあります。")
        slows = [(_num(it["start"]), _num(it["end"])) for _, it in self._enabled("slowmo")]
        for i, item in self._enabled("zoom"):
            s, e = _num(item["start"]), _num(item["end"])
            if any(s < b and a < e for a, b in slows):
                found.append(f"ズーム {i + 1} 件目が、スローと重なっています。")
        return found

    def warnings(self) -> list[str]:
        """承認はできるが、知らせておくこと。"""
        notes: list[str] = []
        if self._data.get("cuts") and not any(self._on["cuts"]):
            notes.append("カットをすべて外したので、動画の全体を残します。")
        return notes

    def approve(self) -> None:
        found = self.problems()
        if found:
            raise FcpAssistError(
                "承認できません: " + " ".join(found), hint="直してから承認してください。"
            )
        self.status = APPROVED

    def plan_for_build(self) -> dict[str, Any]:
        """承認済みのプラン (ON の項目だけ)。承認していなければ渡さない。"""
        if self.status != APPROVED:
            raise FcpAssistError(
                "承認されていないプランは、作成に渡せません。", hint="先に承認してください。"
            )
        data = copy.deepcopy(self._data)
        for kind in KINDS:
            if kind in data:
                data[kind] = [it for it, on in zip(data[kind], self._on[kind], strict=True) if on]
        if not self._intro_on:
            data.pop("intro", None)
        planlib.parse_plan(data)  # 渡す直前にも、作成と同じ規則で検査する
        return data

    def mark_built(self) -> None:
        if self.status != APPROVED:
            raise FcpAssistError("承認されていないプランは、作成済みにできません。")
        self.status = BUILT

    # --- 内部 -----------------------------------------------------------------------------

    @staticmethod
    def _kind(kind: str) -> str:
        if kind not in KINDS:
            raise FcpAssistError(f"'{kind}' という種類はありません。")
        return kind

    def _check(self, kind: str, index: int) -> None:
        self._kind(kind)
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(self._on[kind])
        ):
            raise FcpAssistError(f"{KIND_LABEL[kind]}に、その番号の項目はありません。")

    def _touched(self) -> None:
        self.status = EDITED

    def _enabled(self, kind: str) -> list[tuple[int, dict[str, Any]]]:
        return [
            (i, it)
            for i, (it, on) in enumerate(zip(self._data.get(kind, []), self._on[kind], strict=True))
            if on
        ]

    def _kept_cuts(self) -> list[tuple[Decimal, Decimal]]:
        return sorted((_num(it["start"]), _num(it["end"])) for _, it in self._enabled("cuts"))

    def _check_value(self, kind: str, item: dict[str, Any], field: str, new: Decimal) -> None:
        if new < 0:
            raise FcpAssistError("動画の先頭より前にはずらせません。")
        if self.duration_s is not None and new > _num(self.duration_s):
            raise FcpAssistError("動画の終わりより後にはずらせません。")
        if kind == "telops":
            return
        start = new if field == "start" else _num(item["start"])
        end = new if field == "end" else _num(item["end"])
        if end - start < MIN_SPAN_S:
            raise FcpAssistError(f"区間が {MIN_SPAN_S} 秒より短くなるので、ずらせません。")


Span = tuple[Decimal, Decimal, int]


def _overlaps(spans: list[Span]) -> list[tuple[Span, Span]]:
    """重なる組を、すべて返す。開始順に並べ、ここまででいちばん後ろまで続く区間と比べる
    (入れ子になった区間も見落とさない)。接するだけなら重なりではない。"""
    found: list[tuple[Span, Span]] = []
    latest: Span | None = None
    for span in sorted(spans):
        if latest is not None and span[0] < latest[1]:
            found.append((latest, span))
        if latest is None or span[1] > latest[1]:
            latest = span
    return found


def _merge(kept: list[tuple[Decimal, Decimal]]) -> list[tuple[Decimal, Decimal]]:
    """開始順のカットのうち、接する・重なるものを 1 つの範囲にまとめる (作成側と同じ規則)。"""
    merged: list[tuple[Decimal, Decimal]] = []
    for a, b in kept:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _inside(kept: list[tuple[Decimal, Decimal]], start: Decimal, end: Decimal) -> bool:
    """区間が、残す範囲の 1 つに収まるか。終わりは範囲の終わりと同じでよい (作成の規則と同じ)。"""
    return any(a <= start and end <= b for a, b in kept)


def _holds(kept: list[tuple[Decimal, Decimal]], at: Decimal) -> bool:
    """テロップの位置が、残すカットの中か。終わりの時刻は含まない (作成の規則と同じ)。"""
    return any(a <= at < b for a, b in kept)


def _mmss(value: Decimal) -> str:
    minutes, seconds = divmod(float(value), 60)
    return f"{int(minutes)}:{seconds:04.1f}"


def _span(pair: tuple[Decimal, Decimal]) -> str:
    return f"{_mmss(pair[0])}–{_mmss(pair[1])}"
