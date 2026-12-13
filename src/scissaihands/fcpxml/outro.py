"""締め (動画の最後の定型の部分) を、過去のプロジェクトから素材ごと複製して、末尾に付ける。

過去のプロジェクトの spine の最後にある「背景・ロゴ・テロップ・空白」のまとまりを、
使っている効果・ロゴの素材・形式の定義ごと複製する。複製先と同じものがあれば、それを使う
(効果は uid、素材は uid、形式は名前と大きさで照合)。ID は複製先で重ならないように振り直す。
元のファイルは変更しない。
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET  # noqa: S405
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..errors import FcpAssistError
from .cuts import make_style_ids_unique
from .timecode import format_time_on_grid, parse_time
from .timeline import item_duration, pick_sequence
from .titles import unique_id, version_tuple

MAX_TAIL_ITEMS = 20
MAX_TAIL_RESOURCES = 60
# 締めとして複製できる spine 直下の要素 (背景の generator、空白、タイトル)
_TAIL_TAGS = frozenset({"video", "gap", "title"})
# 複製できない参照先 (複合クリップ・マルチカムの定義など)
_UNSUPPORTED_RESOURCES = frozenset({"media", "layout-asset"})


@dataclass
class Tail:
    """過去のプロジェクトから取り出した、締めの部分。"""

    items: list[ET.Element]  # 複製した spine の要素 (元の ID のまま)
    resources: dict[str, ET.Element]  # 元の ID → 使っている resources の要素 (複製)
    first_offset: Fraction  # 先頭の要素の offset (相対位置を出すため)
    frame_duration: Fraction  # 元のプロジェクトの 1 フレームの長さ
    version: str  # 元の FCPXML の版
    description: str  # 人が読む説明


def tail_start(items: list[ET.Element]) -> int:
    """spine の最後にある、締めに使える要素の並びの先頭の位置を返す (自動で決めるとき)。

    トランジションも越えて遡る (締めの内部のトランジションを見落として、後ろの一部だけを
    選ばないため)。並びの先頭のトランジションは、本編と締めの継ぎ目なので、締めに含めない。
    内部に残ったトランジションは、取り出すときに断る。
    """
    index = len(items)
    while index > 0 and items[index - 1].tag in (_TAIL_TAGS | {"transition"}):
        index -= 1
    while index < len(items) and items[index].tag == "transition":
        index += 1
    if index == len(items):
        raise FcpAssistError(
            "締めにできる部分が見つかりません (最後が、背景・空白・タイトルではありません)。",
            hint="from_index に、締めの先頭の位置 (read_timeline の index) を指定してください。",
        )
    return index


def extract_tail(
    root: ET.Element, project_name: str | None = None, from_index: int | None = None
) -> Tail:
    """root (過去の FCPXML) の末尾から、締めを取り出す。root は変更しない。"""
    seq = pick_sequence(root, project_name)
    # 位置は、spine 直下の並び (トランジションも数える)。read_timeline の index と同じ
    items = list(seq.spine)
    start = tail_start(items) if from_index is None else from_index
    if not 0 <= start < len(items):
        raise FcpAssistError(
            f"from_index {start} に要素がありません。",
            hint=f"0〜{len(items) - 1} の位置で指定してください (fcp_read_timeline で確認)。",
        )
    chosen = items[start:]
    if len(chosen) > MAX_TAIL_ITEMS:
        raise FcpAssistError(
            f"締めの要素が多すぎます ({len(chosen)} 個)。",
            hint=f"{MAX_TAIL_ITEMS} 個までです。from_index を後ろにしてください。",
        )
    bad = [c.tag for c in chosen if c.tag not in _TAIL_TAGS]
    if "transition" in bad:  # 黙って捨てると、見た目が変わる
        raise FcpAssistError(
            "締めの中にトランジションがあります (未対応)。",
            hint="トランジションより後ろから始めるよう、from_index を指定してください。",
        )
    if bad:
        raise FcpAssistError(
            f"締めに使えない要素があります ({', '.join(sorted(set(bad)))})。",
            hint="背景 (video)・空白 (gap)・タイトルだけの並びを指定してください。",
        )
    resources_el = root.find("resources")
    by_id = {r.get("id"): r for r in (resources_el if resources_el is not None else [])}
    needed: dict[str, ET.Element] = {}

    def need(ref: str | None) -> None:
        if not ref or ref in needed:
            return
        resource = by_id.get(ref)
        if resource is None:
            raise FcpAssistError(
                f"締めが使っている定義 ({ref}) が、resources にありません。",
                hint="書き出した FCPXML が壊れていないか確認してください。",
            )
        if resource.tag in _UNSUPPORTED_RESOURCES:
            raise FcpAssistError(
                f"締めが、複製できない定義 ({resource.tag}) を使っています。",
                hint="複合クリップ・マルチカムを使っていない部分を選んでください。",
            )
        needed[ref] = copy.deepcopy(resource)
        need(resource.get("format"))  # 素材が使う形式も、いっしょに複製する

    for item in chosen:
        for element in item.iter():
            if element.tag != "text-style":  # text-style の ref は、文字の書式 (資源ではない)
                need(element.get("ref"))
            need(element.get("format"))
    if len(needed) > MAX_TAIL_RESOURCES:
        raise FcpAssistError(f"締めが使う定義が多すぎます ({len(needed)} 個)。")
    first = parse_time(chosen[0].get("offset", "0s"))
    names = "、".join(c.get("name", c.tag) for c in chosen[:3])
    return Tail(
        items=[copy.deepcopy(c) for c in chosen],
        resources=needed,
        first_offset=first,
        frame_duration=seq.frame_duration,
        version=root.get("version", ""),
        description=f"{seq.project_name} の末尾 {len(chosen)} 個 ({names} ほか)",
    )


def _format_key(fmt: ET.Element) -> tuple[str | None, ...]:
    return tuple(fmt.get(k) for k in ("name", "frameDuration", "width", "height", "colorSpace"))


def _remap_resources(
    root: ET.Element, tail: Tail, taken: set[str | None]
) -> tuple[dict[str, str], dict[str, int]]:
    """tail の定義を複製先に入れて、(元の ID → 複製先の ID, 件数) を返す。同じものがあれば使う。"""
    resources = root.find("resources")
    if resources is None:
        raise FcpAssistError("FCPXML に resources がありません。")
    mapping: dict[str, str] = {}
    counts = {"copied": 0, "reused": 0}

    def place(old_id: str, resource: ET.Element) -> str:
        if old_id in mapping:
            return mapping[old_id]
        existing = None
        if resource.tag == "format":
            existing = next(
                (f for f in resources.findall("format") if _format_key(f) == _format_key(resource)),
                None,
            )
        elif resource.get("uid"):
            existing = next(
                (
                    r
                    for r in resources
                    if r.tag == resource.tag and r.get("uid") == resource.get("uid")
                ),
                None,
            )
        if existing is not None:
            counts["reused"] += 1
            mapping[old_id] = existing.get("id", "")
            return mapping[old_id]
        clone = copy.deepcopy(resource)
        new_id = unique_id("r", taken)
        clone.set("id", new_id)
        if clone.get("format") in tail.resources:  # 素材が使う形式も、複製先の ID にそろえる
            fmt_id = clone.get("format", "")
            clone.set("format", place(fmt_id, tail.resources[fmt_id]))
        clone.tail = resources[-1].tail if len(resources) else None
        resources.append(clone)
        counts["copied"] += 1
        mapping[old_id] = new_id
        return new_id

    for old_id, resource in tail.resources.items():
        place(old_id, resource)
    return mapping, counts


# 重ねて付ける要素の種類。マーカーやフィルターなどは、時間の境界を持たないか、別の扱いなので含めない
_TIMED_TAGS = frozenset(
    {"video", "title", "asset-clip", "clip", "audio", "gap", "ref-clip", "mc-clip", "sync-clip"}
)


def _snap_children_to_grid(parent: ET.Element, fd: Fraction, grid: int) -> None:
    """重ねた要素 (ロゴ・テロップなど) の位置と長さを、付ける先のフレームの境界に合わせる。

    FCP は、重ねた要素の offset を、**親の start からの相対位置**で、編集フレームの境界上か
    調べる (実際の取り込みで確かめた)。元と付ける先のフレームレートが違うと、外れて警告になる。
    開始と終わりを、それぞれ親の start からの位置で、最も近いフレームにして、長さはその差にする
    (隣り合う要素の境目が、重なったり空いたりしない)。入れ子の要素にも、同じことを行う。
    start は、素材やテンプレートの中の時間なので、そのままにする。
    """
    origin = parse_time(parent.get("start", "0s"))
    for element in parent:
        if element.tag not in _TIMED_TAGS:
            continue
        offset, duration = element.get("offset"), element.get("duration")
        if offset is not None:
            begin = parse_time(offset)
            first = round((begin - origin) / fd) * fd
            if duration is not None:
                last = round((begin + parse_time(duration) - origin) / fd) * fd
                if last <= first:
                    last = first + fd  # 長さを 0 にしない
                element.set("duration", format_time_on_grid(last - first, grid))
            element.set("offset", format_time_on_grid(origin + first, grid))
        elif duration is not None:
            element.set(
                "duration", format_time_on_grid(max(1, round(parse_time(duration) / fd)) * fd, grid)
            )
        _snap_children_to_grid(element, fd, grid)


def append_tail(root: ET.Element, tail: Tail, project_name: str | None = None) -> dict[str, Any]:
    """root の spine の最後に、締めを付ける。root は呼び出し側が読み込んだ複製。"""
    target = version_tuple(root.get("version", ""))
    if version_tuple(tail.version) > target:
        raise FcpAssistError(
            f"締めの元の FCPXML の版 ({tail.version}) が、付ける先 ({root.get('version', '')}) "
            "より新しいため、付けられません。",
            hint="付ける先を新しい版で書き出し直してください。",
        )
    seq = pick_sequence(root, project_name)
    fd, grid = seq.frame_duration, seq.timebase
    taken = {e.get("id") for e in root.iter() if e.get("id")}
    mapping, counts = _remap_resources(root, tail, taken)

    start = seq.tc_start + seq.duration  # いまの終わり
    cursor = start
    # 複製先にすでにある書式の ID (テロップなど) とも重ならないようにする
    placed_styles: set[str] = {d.get("id", "") for d in root.iter("text-style-def")}
    # 見た目の整形 (意味は変わらない): 要素の間の空白は、元の spine と同じにする
    last_tail = seq.spine[-1].tail if len(seq.spine) else seq.spine.text
    inner = seq.spine[0].tail if len(seq.spine) else seq.spine.text
    if len(seq.spine):
        seq.spine[-1].tail = inner

    def boundary(seconds: Fraction) -> Fraction:
        """元の時刻を、付ける先のフレーム境界にする。開始も終わりも同じ丸め方にする。"""
        return round(seconds / fd) * fd

    for number, original in enumerate(tail.items):
        item = copy.deepcopy(original)
        for element in item.iter():
            for key in ("ref", "format"):
                if element.tag == "text-style" and key == "ref":
                    continue
                value = element.get(key)
                if value in mapping:
                    element.set(key, mapping[value])
        rel_start = parse_time(original.get("offset", "0s")) - tail.first_offset
        rel_end = rel_start + item_duration(root, original)
        # 隣り合う要素が共有する境界は、同じ値になる (フレームレートが違っても、重ならない)
        first, last = boundary(rel_start), boundary(rel_end)
        if last <= first:
            last = first + fd
        item.set("offset", format_time_on_grid(start + first, grid))
        item.set("duration", format_time_on_grid(last - first, grid))
        _snap_children_to_grid(item, fd, grid)  # item の子 (重ねた要素)
        make_style_ids_unique(item, taken, placed_styles)
        item.tail = inner if number < len(tail.items) - 1 else last_tail  # 整形のための空白
        seq.spine.append(item)
        cursor = max(cursor, start + last)
    seq.element.set("duration", format_time_on_grid(cursor - seq.tc_start, grid))
    notes: list[str] = []
    linked = sorted(
        {
            r.get("name", "")
            for r in tail.resources.values()
            if r.tag == "asset" and r.find("media-rep") is not None
        }
    )
    if linked:
        notes.append(
            "締めの素材 (" + "、".join(linked) + ") は、元のファイルの場所を指したままです。"
            "元のファイルを移動・削除すると、リンクが切れます。"
        )
    if any(c.find(".//*[@lane]") is not None or c.get("lane") for c in tail.items) and (
        tail.frame_duration != fd
    ):
        notes.append(
            "締めの元と付ける先のフレームレートが違います。長さと位置は、付ける先のフレームに"
            "合わせました (重ねたロゴやテロップは、最も近いフレームに寄せたので、最大で半フレーム"
            "ずれます)。"
        )
    return {
        "items": len(tail.items),
        "added_seconds": round(float(cursor - start), 3),
        "resources_copied": counts["copied"],
        "resources_reused": counts["reused"],
        "source": tail.description,
        "notes": notes,
    }
