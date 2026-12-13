"""FCP は、offset と duration が編集フレームの境界上にないと、取り込みで警告を出す。

実際の取り込みで出た警告 (30fps の締めを 29.97fps の動画に付けたとき) の再発を防ぐ。
"""

from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET  # noqa: S405
from fractions import Fraction
from pathlib import Path

import pytest

from scissaihands import service
from scissaihands.fcpxml.timecode import parse_time

RAW_30 = "sample_raw.fcpxml"  # 30fps
RAW_2997 = "sample_raw_2997.fcpxml"  # 29.97fps
OUTRO = "sample_outro.fcpxml"  # 30fps の締め (重ねたロゴ・テロップは、29.97fps の境界に乗らない)
# 時間ではなく、素材やテンプレートの中の値を持つ要素 (FCP も、これらの境界は見ない)
_SKIP = frozenset({"timept", "keyframe", "param", "timeMap", "text-style-def", "text", "pan-rect"})

FULL = {
    "schema_version": 1,
    "cuts": [{"start": 10, "end": 30}],
    "slowmo": [{"start": 12, "end": 13}],
    "zoom": [{"start": 20, "end": 23, "to": {"x": 0.8, "y": 0.4, "scale": 1.5}}],
    "telops": [{"time": 25, "text": "ナイス", "duration": 1, "template": 1}],
    "intro": {"text": "導入", "duration": 2},
    "outro": {"source": OUTRO},
}


def off_grid(root: ET.Element) -> list[tuple[str, str, str]]:
    """FCP が「編集フレームの境界上にありません」と警告する値 (要素の名前, 項目, 値) の一覧。

    実際の取り込みで確かめた規則: spine 直下の要素の offset はそのまま、重ねた要素の offset は
    親の start からの相対位置、duration は長さそのものが、フレームの整数倍であること。
    """
    sequence = root.find(".//sequence")
    fmt = next(
        f for f in root.find("resources").findall("format") if f.get("id") == sequence.get("format")
    )
    fd = parse_time(fmt.get("frameDuration"))
    found: list[tuple[str, str, str]] = []

    def on_grid(value: Fraction) -> bool:
        return (value / fd).denominator == 1

    def walk(parent: ET.Element, *, in_spine: bool) -> None:
        origin = Fraction(0) if in_spine else parse_time(parent.get("start", "0s"))
        for child in parent:
            if child.tag in _SKIP:
                continue
            offset, duration = child.get("offset"), child.get("duration")
            if offset is not None and not on_grid(parse_time(offset) - origin):
                found.append((child.get("name") or child.tag, "offset", offset))
            if duration is not None and not on_grid(parse_time(duration)):
                found.append((child.get("name") or child.tag, "duration", duration))
            walk(child, in_spine=False)

    walk(sequence.find("spine"), in_spine=True)
    return found


def _build(projects_dir: Path, raw: str, plan: dict) -> ET.Element:
    (projects_dir / "p.json").write_text(json.dumps(plan), encoding="utf-8")
    result = service.build_from_plan_file(
        raw, "p.json", template_sources=["sample_bumper.fcpxml", "sample_titles.fcpxml"]
    )
    return ET.parse(projects_dir / result["output"]).getroot()  # noqa: S314 (自作ファイル)


def test_the_checker_finds_the_problem_in_a_source_file(projects_dir):
    """検査そのものが働く: 30fps の締めを、そのまま 29.97fps と見なすと、見つかる。"""
    root = ET.parse(projects_dir / OUTRO).getroot()  # noqa: S314
    sequence = root.find(".//sequence")
    root.find("resources").find("format").set("frameDuration", "1001/30000s")
    assert sequence is not None
    assert off_grid(root)


def test_outro_children_are_snapped_when_the_frame_rate_differs(projects_dir):
    root = _build(projects_dir, RAW_2997, {"schema_version": 1, "outro": {"source": OUTRO}})
    assert off_grid(root) == []


def test_the_whole_plan_has_no_off_grid_values_at_29_97_fps(projects_dir):
    """導入・スロー・ズーム・テロップ・締めの全部入りでも、境界から外れた値がない。"""
    assert off_grid(_build(projects_dir, RAW_2997, FULL)) == []


def test_the_whole_plan_has_no_off_grid_values_at_30_fps(projects_dir):
    assert off_grid(_build(projects_dir, RAW_30, FULL)) == []


def _absolute_children(root: ET.Element) -> dict[str, tuple[Fraction, Fraction]]:
    """重ねた要素の (できあがりの中の開始, 終わり)。親の start からの相対位置で、絶対位置にする。"""
    out: dict[str, tuple[Fraction, Fraction]] = {}
    for parent in root.find(".//spine").iter():
        if parent.tag != "video" or parent.get("lane"):
            continue
        for child in parent:
            if child.tag in ("video", "title") and child.get("lane"):
                begin = (
                    parse_time(parent.get("offset"))
                    + parse_time(child.get("offset"))
                    - parse_time(parent.get("start", "0s"))
                )
                out[child.get("name")] = (begin, begin + parse_time(child.get("duration")))
    return out


def test_snapped_times_stay_within_half_a_frame_of_the_original(projects_dir):
    source = ET.parse(projects_dir / OUTRO).getroot()  # noqa: S314
    spine = source.find(".//spine")
    # 元の締めの中での位置 (締めの先頭からの相対)
    first_offset = parse_time(next(c for c in spine if c.tag == "video").get("offset"))
    original = {
        name: (begin - first_offset, end - first_offset)
        for name, (begin, end) in _absolute_children(source).items()
    }
    root = _build(projects_dir, RAW_2997, {"schema_version": 1, "outro": {"source": OUTRO}})
    produced = _absolute_children(root)
    start = parse_time(next(c for c in root.find(".//spine") if c.tag == "video").get("offset"))
    fd = Fraction(1001, 30000)
    assert original and original.keys() == produced.keys()
    for name, (begin, end) in produced.items():
        assert abs((begin - start) - original[name][0]) <= fd / 2 + Fraction(1, 10**6)
        assert abs((end - start) - original[name][1]) <= fd / 2 + Fraction(1, 10**6)
        assert end - begin >= fd  # 0 にならない


def test_same_frame_rate_leaves_the_children_untouched(projects_dir):
    """30fps の締めを 30fps の動画に付けるときは、重ねた要素の値を変えない (書き方だけが変わる)。"""
    source = ET.parse(projects_dir / OUTRO).getroot()  # noqa: S314
    before = sorted(
        (c.get("name"), parse_time(c.get("offset")), parse_time(c.get("duration")))
        for c in source.iter()
        if c.tag in ("video", "title") and c.get("lane")
    )
    root = _build(projects_dir, RAW_30, {"schema_version": 1, "outro": {"source": OUTRO}})
    after = sorted(
        (c.get("name"), parse_time(c.get("offset")), parse_time(c.get("duration")))
        for c in root.find(".//spine").iter()
        if c.tag in ("video", "title") and c.get("lane")
    )
    assert after == before


def test_the_note_explains_the_half_frame_shift(projects_dir):
    (projects_dir / "p.json").write_text(
        json.dumps({"schema_version": 1, "outro": {"source": OUTRO}}), encoding="utf-8"
    )
    result = service.build_from_plan_file(RAW_2997, "p.json", dry_run=True)
    assert any("半フレーム" in n for n in result["outro"]["notes"])


@pytest.mark.parametrize("raw", [RAW_30, RAW_2997])
def test_result_is_valid_fcpxml_at_both_frame_rates(projects_dir, dtd_validator, raw):
    root = _build(projects_dir, raw, FULL)
    out = projects_dir / "grid_check.fcpxml"
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    dtd_validator(out, "1.15")


def test_a_very_short_child_keeps_at_least_one_frame(projects_dir):
    """半フレームより短い要素が、丸めで長さ 0 にならない。"""
    tree = ET.parse(projects_dir / OUTRO)  # noqa: S314
    logo = next(c for c in tree.getroot().iter("video") if c.get("lane"))
    logo.set("duration", "10/3000s")  # 約 0.003 秒 (29.97fps の 1 フレームの 1/10)
    tree.write(projects_dir / "short.fcpxml", encoding="utf-8", xml_declaration=True)
    (projects_dir / "p.json").write_text(
        json.dumps({"schema_version": 1, "outro": {"source": "short.fcpxml"}}), encoding="utf-8"
    )
    result = service.build_from_plan_file(RAW_2997, "p.json")
    root = ET.parse(projects_dir / result["output"]).getroot()  # noqa: S314
    out = next(c for c in root.find(".//spine").iter("video") if c.get("lane"))
    assert parse_time(out.get("duration")) == Fraction(1001, 30000)


def test_neighbouring_children_stay_contiguous_when_the_frame_rate_differs(projects_dir):
    """同じレーンで連続するテロップは、変換後も重ならず空かない (別々に丸めない)。"""
    tree = ET.parse(projects_dir / OUTRO)  # noqa: S314
    root = tree.getroot()
    root.find("resources").find("format").set("frameDuration", "1/25s")
    parent = next(c for c in root.find(".//spine") if c.tag == "video")
    origin = parse_time(parent.get("start"))
    for old in [c for c in parent if c.tag in ("video", "title")]:
        parent.remove(old)
    template = ET.parse(projects_dir / OUTRO).getroot().find(".//title")  # noqa: S314
    for number, text in enumerate(("A", "B", "C")):
        title = copy.deepcopy(template)
        title.set("name", text)
        title.set("lane", "2")
        title.set("offset", format_seconds(origin + Fraction(3 * number + 3, 25)))
        title.set("duration", "3/25s")
        parent.append(title)
    tree.write(projects_dir / "adjacent.fcpxml", encoding="utf-8", xml_declaration=True)
    (projects_dir / "p.json").write_text(
        json.dumps({"schema_version": 1, "outro": {"source": "adjacent.fcpxml"}}), encoding="utf-8"
    )
    result = service.build_from_plan_file(RAW_30, "p.json")
    out = ET.parse(projects_dir / result["output"]).getroot()  # noqa: S314
    spans = sorted(_absolute_children(out).values())
    assert len(spans) == 3
    for (_, end), (begin, _) in zip(spans, spans[1:], strict=False):
        assert end == begin  # 元は、ぴったり隣り合っている


def format_seconds(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}s"


def test_nested_children_are_snapped_relative_to_their_own_parent(projects_dir):
    """重ねた要素に、さらに重ねた要素があるときも、それぞれの親の start からの位置で合わせる。"""
    tree = ET.parse(projects_dir / OUTRO)  # noqa: S314
    logo = next(c for c in tree.getroot().iter("video") if c.get("lane"))
    logo.set("start", "3600s")
    nested = ET.SubElement(logo, "title", {"ref": "r6", "lane": "1", "name": "入れ子"})
    nested.set("offset", "3600s")
    nested.set("start", "3600s")
    nested.set("duration", "1000/3000s")
    text = ET.SubElement(nested, "text")
    ET.SubElement(text, "text-style", {"ref": "tsN"}).text = "入れ子"
    definition = ET.SubElement(nested, "text-style-def", {"id": "tsN"})
    ET.SubElement(definition, "text-style", {"font": "Helvetica", "fontSize": "50"})
    tree.write(projects_dir / "nested.fcpxml", encoding="utf-8", xml_declaration=True)
    (projects_dir / "p.json").write_text(
        json.dumps({"schema_version": 1, "outro": {"source": "nested.fcpxml"}}), encoding="utf-8"
    )
    result = service.build_from_plan_file(RAW_2997, "p.json")
    root = ET.parse(projects_dir / result["output"]).getroot()  # noqa: S314
    assert off_grid(root) == []
