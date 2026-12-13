"""FCP は、offset と duration が編集フレームの境界上にないと、取り込みで警告を出す。

実際の取り込みで出た警告 (30fps の締めを 29.97fps の動画に付けたとき) の再発を防ぐ。
"""

from __future__ import annotations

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
    """フレームの境界上にない offset / duration (要素の名前, 項目, 値) の一覧。"""
    sequence = root.find(".//sequence")
    fmt = next(
        f for f in root.find("resources").findall("format") if f.get("id") == sequence.get("format")
    )
    fd = parse_time(fmt.get("frameDuration"))
    found: list[tuple[str, str, str]] = []

    def walk(element: ET.Element) -> None:
        for child in element:
            if child.tag in _SKIP:
                continue
            for key in ("offset", "duration"):
                value = child.get(key)
                if value is not None and (parse_time(value) / fd).denominator != 1:
                    found.append((child.get("name") or child.tag, key, value))
            walk(child)

    walk(sequence)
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


def test_snapped_times_stay_within_half_a_frame_of_the_original(projects_dir):
    source = ET.parse(projects_dir / OUTRO).getroot()  # noqa: S314
    original = {
        c.get("name"): (parse_time(c.get("offset")), parse_time(c.get("duration")))
        for c in source.iter()
        if c.tag in ("video", "title") and c.get("lane")
    }
    root = _build(projects_dir, RAW_2997, {"schema_version": 1, "outro": {"source": OUTRO}})
    fd = Fraction(1001, 30000)
    assert original
    for child in root.find(".//spine").iter():
        if child.tag in ("video", "title") and child.get("lane"):
            offset, duration = original[child.get("name")]
            assert abs(parse_time(child.get("offset")) - offset) <= fd / 2
            assert abs(parse_time(child.get("duration")) - duration) <= fd / 2
            assert parse_time(child.get("duration")) >= fd  # 0 にならない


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
