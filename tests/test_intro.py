"""導入 (動画の最初のタイトル) と、複数の文字の枠を持つテンプレート。"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET  # noqa: S405
from fractions import Fraction
from pathlib import Path

import pytest

from scissaihands import service
from scissaihands.errors import FcpAssistError
from scissaihands.fcpxml import plan as plans
from scissaihands.fcpxml.timecode import parse_time

RAW = "sample_raw.fcpxml"
BUMPER = ["sample_bumper.fcpxml"]  # 文字の枠が 2 つ (見出し + 試合名)
BASE = {"schema_version": 1}


def _root(path: Path) -> ET.Element:
    return ET.parse(path).getroot()  # noqa: S314 (テストの自作ファイル)


def _build(projects_dir, data, templates=BUMPER, **kw):
    (projects_dir / "p.json").write_text(json.dumps({**BASE, **data}), encoding="utf-8")
    return service.build_from_plan_file(RAW, "p.json", template_sources=templates, **kw)


def _boxes(title: ET.Element) -> list[str]:
    """タイトルの、文字の枠ごとの文字 (ランをつなげたもの)。"""
    return ["".join(s.text or "" for s in box.iter("text-style")) for box in title.findall("text")]


def _titles(root: ET.Element) -> list[ET.Element]:
    return list(root.iter("title"))


def _absolute_start(root: ET.Element, title: ET.Element) -> Fraction:
    """タイトルの開始を、できあがりの先頭からの秒にする。"""
    tc = parse_time(root.find(".//sequence").get("tcStart", "0s"))  # type: ignore[union-attr]
    for clip in root.find(".//spine"):  # type: ignore[union-attr]
        if title in list(clip.iter("title")):
            local = parse_time(title.get("offset")) - parse_time(clip.get("start", "0s"))
            return parse_time(clip.get("offset")) + local - tc
    raise AssertionError("親のクリップがありません")


# --- 複数の文字の枠 ------------------------------------------------------------------------


def test_intro_fills_every_text_box(projects_dir):
    data = {
        "intro": {
            "text": "監督！本気の大暴投🥹",
            "lines": ["伊敷リーグ vs 岡之原クラブ"],
            "duration": 3,
        }
    }
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    (title,) = _titles(root)
    assert _boxes(title) == ["監督！本気の大暴投🥹", "伊敷リーグ vs 岡之原クラブ"]
    assert "過去の試合名" not in ET.tostring(root, encoding="unicode")  # 過去の文字が残らない
    assert parse_time(title.get("duration")) == 3


def test_text_boxes_without_a_line_are_emptied_not_left_with_old_text(projects_dir):
    root = _root(projects_dir / _build(projects_dir, {"intro": {"text": "見出しだけ"}})["output"])
    (title,) = _titles(root)
    assert _boxes(title) == ["見出しだけ", ""]
    assert "過去の試合名" not in ET.tostring(root, encoding="unicode")


def test_telops_with_a_multi_box_template_do_not_leak_old_text_either(projects_dir):
    """(以前は、2 つ目の枠に、過去の動画の試合名が残っていた)"""
    data = {"telops": [{"time": 5, "text": "ナイス！", "duration": 1}]}
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    (title,) = _titles(root)
    assert _boxes(title) == ["ナイス！", ""]


def test_telop_lines_are_supported_too(projects_dir):
    data = {"telops": [{"time": 5, "text": "ナイス！", "lines": ["2 行目"], "duration": 1}]}
    (title,) = _titles(_root(projects_dir / _build(projects_dir, data)["output"]))
    assert _boxes(title) == ["ナイス！", "2 行目"]


def test_more_lines_than_boxes_is_refused_and_nothing_is_written(projects_dir):
    data = {"intro": {"text": "a", "lines": ["b", "c"]}}
    (projects_dir / "p.json").write_text(json.dumps({**BASE, **data}))
    with pytest.raises(FcpAssistError, match="枠は 2 つ"):
        service.build_from_plan_file(RAW, "p.json", template_sources=BUMPER)
    assert not list(projects_dir.glob("*.draft*.fcpxml"))


def test_emoji_rule_applies_to_every_box(projects_dir):
    """2 つ目の枠に絵文字があれば 2 つ目のラン、無ければ外す (1 つ目の枠と同じ)。"""
    with_emoji = _build(projects_dir, {"intro": {"text": "a", "lines": ["b👍"]}})
    runs = _titles(_root(projects_dir / with_emoji["output"]))[0].findall("text")[1]
    assert [r.text for r in runs] == ["b", "👍"]
    without = _build(projects_dir, {"intro": {"text": "a", "lines": ["b"]}})
    runs = _titles(_root(projects_dir / without["output"]))[0].findall("text")[1]
    assert [r.text for r in runs] == ["b"]


def test_dropped_runs_do_not_leave_unused_style_definitions(projects_dir):
    root = _root(
        projects_dir / _build(projects_dir, {"intro": {"text": "a", "lines": ["b"]}})["output"]
    )
    used = {s.get("ref") for s in root.iter("text-style") if s.get("ref")}
    defined = {d.get("id") for d in root.iter("text-style-def")}
    assert used <= defined
    assert defined <= used  # 使っていない定義 (外したラン) は残らない


# --- 導入の位置 ---------------------------------------------------------------------------


def test_intro_starts_at_the_beginning_of_the_result_even_with_cuts(projects_dir):
    data = {
        "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}],
        "intro": {"text": "導入", "duration": 2},
    }
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    (title,) = _titles(root)
    assert _absolute_start(root, title) == 0


def test_intro_time_is_in_the_result_timeline_not_the_source(projects_dir):
    data = {"cuts": [{"start": 10, "end": 20}], "intro": {"text": "導入", "time": 4, "duration": 2}}
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    assert _absolute_start(root, _titles(root)[0]) == 4  # できあがりの 4 秒 (元の動画の 14 秒)


def test_intro_beyond_the_end_is_refused(projects_dir):
    data = {"cuts": [{"start": 10, "end": 20}], "intro": {"text": "導入", "time": 15}}
    (projects_dir / "p.json").write_text(json.dumps({**BASE, **data}))
    with pytest.raises(FcpAssistError):
        service.build_from_plan_file(RAW, "p.json", template_sources=BUMPER)


def test_intro_telops_and_outro_together(projects_dir):
    data = {
        "cuts": [{"start": 10, "end": 30}],
        "slowmo": [{"start": 12, "end": 13}],
        "telops": [{"time": 20, "text": "ナイス", "duration": 1}],
        "intro": {"text": "導入", "lines": ["試合名"], "duration": 2},
        "outro": {"source": "sample_outro.fcpxml"},
    }
    result = _build(projects_dir, data)
    root = _root(projects_dir / result["output"])
    texts = [_boxes(t)[0] for t in _titles(root)]
    assert "導入" in texts and "ナイス" in texts and "部員募集中!!" in texts
    ids = [e.get("id") for e in root.iter() if e.get("id")]
    assert len(ids) == len(set(ids))
    assert result["applied"]["intro"] == 1 and result["intro"]["text"] == "導入"


def test_result_with_intro_is_valid_fcpxml(projects_dir, dtd_validator):
    data = {"intro": {"text": "導入", "lines": ["試合名"], "duration": 2}}
    dtd_validator(projects_dir / _build(projects_dir, data)["output"], "1.15")


def test_intro_without_templates_is_refused(projects_dir):
    (projects_dir / "p.json").write_text(json.dumps({**BASE, "intro": {"text": "a"}}))
    with pytest.raises(FcpAssistError, match="テンプレート"):
        service.build_from_plan_file(RAW, "p.json")  # sample_raw にはタイトルが無い


# --- プランの検査と説明 ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        [],
        {},
        {"text": ""},
        {"text": 5},
        {"text": "a", "template": -1},
        {"text": "a", "template": True},
        {"text": "a", "lines": "b"},
        {"text": "a", "lines": [1]},
        {"text": "a", "lines": ["x"] * 6},
        {"text": "a", "lines": ["x" * 500]},
        {"text": "a", "lines": ["a\x00"]},
        {"text": "a", "duration": 0},
        {"text": "a", "time": -1},
        {"text": "a", "time": True},
        {"text": "a", "extra": 1},
        {"text": "a", "reason": "x" * 500},
    ],
)
def test_invalid_intro_entries_are_refused(value):
    with pytest.raises(FcpAssistError):
        plans.parse_plan({**BASE, "intro": value})


def test_intro_is_described_for_approval():
    parsed = plans.parse_plan(
        {
            **BASE,
            "intro": {"text": "本気の大暴投", "lines": ["A vs B", ""], "reason": "いつもの導入"},
            "telops": [{"time": 5, "text": "ナイス", "lines": ["2行目"]}],
        }
    )
    text = "\n".join(plans.describe(parsed))
    assert "導入" in text and "本気の大暴投 / A vs B" in text and "いつもの導入" in text
    assert "ナイス / 2行目" in text


def test_empty_lines_are_allowed_in_the_plan():
    assert plans.parse_plan({**BASE, "intro": {"text": "a", "lines": ["", "b"]}}).intro.lines == (
        "",
        "b",
    )
