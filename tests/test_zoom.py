"""ズーム・パン (クリップを分割して、範囲だけに切り抜きの動きを付ける)。"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET  # noqa: S405
from fractions import Fraction
from pathlib import Path

import pytest

from scissaihands import service
from scissaihands.errors import FcpAssistError
from scissaihands.fcpxml import plan as plans
from scissaihands.fcpxml import zoom
from scissaihands.fcpxml.timecode import parse_time

RAW = "sample_raw.fcpxml"  # 60 秒のクリップ (1920x1080、30fps)
TEMPLATES = ["sample_titles.fcpxml"]
BASE = {"schema_version": 1}


def _root(path: Path) -> ET.Element:
    return ET.parse(path).getroot()  # noqa: S314 (テストの自作ファイル)


def _build(projects_dir, data, **kw):
    (projects_dir / "p.json").write_text(json.dumps({**BASE, **data}), encoding="utf-8")
    return service.build_from_plan_file(RAW, "p.json", **kw)


def _spine(root):
    return [c for c in root.find(".//spine") if c.tag != "transition"]


def _rects(clip: ET.Element) -> list[tuple[float, float, float, float]]:
    crop = clip.find("adjust-crop")
    return [
        tuple(float(r.get(k)) for k in ("left", "top", "right", "bottom"))
        for r in crop.findall("pan-rect")
    ]


ZOOM = {"start": 10, "end": 14, "to": {"x": 0.75, "y": 0.5, "scale": 2}}


# --- 切り抜きの計算 -----------------------------------------------------------------------


def test_full_frame_is_no_crop():
    assert zoom.crop_insets(zoom.FULL, Fraction(1920), Fraction(1080)) == (0, 0, 0, 0)


def test_center_zoom_crops_evenly_and_keeps_the_aspect_ratio():
    left, top, right, bottom = zoom.crop_insets(
        zoom.Region(Fraction(1, 2), Fraction(1, 2), Fraction(2)), Fraction(1920), Fraction(1080)
    )
    assert (left, top, right, bottom) == (480, 270, 480, 270)
    visible_w, visible_h = 1920 - left - right, 1080 - top - bottom
    assert Fraction(visible_w, visible_h) == Fraction(1920, 1080)


def test_zoom_toward_a_corner_stays_inside_the_frame():
    """(1, 1) へ寄っても、枠が画面の外にはみ出さない。"""
    left, top, right, bottom = zoom.crop_insets(
        zoom.Region(Fraction(1), Fraction(1), Fraction(2)), Fraction(1920), Fraction(1080)
    )
    assert (left, top, right, bottom) == (960, 540, 0, 0)
    assert min(left, top, right, bottom) >= 0


@pytest.mark.parametrize("x", [0, 0.1, 0.5, 0.9, 1])
@pytest.mark.parametrize("scale", [1, 1.3, 2, 3.7, 4])
def test_insets_never_go_negative_and_always_keep_the_ratio(x, scale):
    region = zoom.Region(Fraction(str(x)), Fraction(str(x)), Fraction(str(scale)))
    left, top, right, bottom = zoom.crop_insets(region, Fraction(1920), Fraction(1080))
    assert min(left, top, right, bottom) >= 0
    assert (1920 - left - right) * 1080 == (1080 - top - bottom) * 1920


@pytest.mark.parametrize(
    "region",
    [
        zoom.Region(Fraction(2), Fraction(1, 2), Fraction(2)),
        zoom.Region(Fraction(1, 2), Fraction(-1, 2), Fraction(2)),
        zoom.Region(Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
        zoom.Region(Fraction(1, 2), Fraction(1, 2), Fraction(5)),
    ],
)
def test_out_of_range_regions_are_refused(region):
    with pytest.raises(FcpAssistError):
        zoom.validate_region(region, "テスト")


# --- 適用 ---------------------------------------------------------------------------------


def test_zoom_splits_the_clip_and_adds_a_pan_only_to_the_range(projects_dir):
    root = _root(projects_dir / _build(projects_dir, {"zoom": [ZOOM]})["output"])
    before, middle, after = _spine(root)
    assert [parse_time(c.get("offset")) for c in (before, middle, after)] == [0, 10, 14]
    assert [parse_time(c.get("duration")) for c in (before, middle, after)] == [10, 4, 46]
    assert before.find("adjust-crop") is None and after.find("adjust-crop") is None
    crop = middle.find("adjust-crop")
    assert crop.get("mode") == "pan"
    assert _rects(middle) == [(0, 0, 0, 0), (960.0, 270.0, 0.0, 270.0)]  # 全体 → 右寄りの 2 倍
    # 総時間は変わらず、素材の位置は途切れない (映像も音もずれない)
    assert parse_time(root.find(".//sequence").get("duration")) == 60
    assert [parse_time(c.get("start")) for c in (before, middle, after)] == [0, 10, 14]


def test_zoom_at_the_start_or_end_of_the_clip_makes_two_pieces(projects_dir):
    root = _root(
        projects_dir / _build(projects_dir, {"zoom": [{**ZOOM, "start": 0, "end": 3}]})["output"]
    )
    assert len(_spine(root)) == 2 and _spine(root)[0].find("adjust-crop") is not None
    root = _root(
        projects_dir / _build(projects_dir, {"zoom": [{**ZOOM, "start": 57, "end": 60}]})["output"]
    )
    assert len(_spine(root)) == 2 and _spine(root)[1].find("adjust-crop") is not None


def test_from_and_to_regions_are_both_used(projects_dir):
    zoom_item = {
        "start": 10,
        "end": 14,
        "from": {"x": 0.25, "y": 0.5, "scale": 2},
        "to": {"x": 0.75, "y": 0.5, "scale": 2},
    }
    root = _root(projects_dir / _build(projects_dir, {"zoom": [zoom_item]})["output"])
    assert _rects(_spine(root)[1]) == [(0.0, 270.0, 960.0, 270.0), (960.0, 270.0, 0.0, 270.0)]


def test_several_zooms_each_get_their_own_piece(projects_dir):
    data = {"zoom": [ZOOM, {"start": 30, "end": 33, "to": {"x": 0.3, "y": 0.4, "scale": 1.5}}]}
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    clips = _spine(root)
    assert len(clips) == 5
    assert [c.find("adjust-crop") is not None for c in clips] == [False, True, False, True, False]


def _edited_raw(projects_dir: Path, name: str, edit) -> str:
    """sample_raw の、spine のクリップを edit(clip) で書き換えたコピー。"""
    tree = ET.parse(projects_dir / RAW)  # noqa: S314 (テストの自作ファイル)
    edit(tree.getroot().find(".//spine/asset-clip"))
    tree.write(projects_dir / name, encoding="utf-8", xml_declaration=True)
    return name


def test_markers_are_distributed_to_the_right_pieces(projects_dir):
    def add_markers(clip):
        for start, value in (("5s", "前"), ("12s", "中"), ("30s", "後")):
            ET.SubElement(clip, "marker", {"start": start, "duration": "100/3000s", "value": value})

    source = _edited_raw(projects_dir, "marked.fcpxml", add_markers)
    (projects_dir / "p.json").write_text(json.dumps({**BASE, "zoom": [ZOOM]}))
    out = service.build_from_plan_file(source, "p.json")["output"]
    before, middle, after = _spine(_root(projects_dir / out))
    values = [[m.get("value") for m in c.findall("marker")] for c in (before, middle, after)]
    assert values == [["前"], ["中"], ["後"]]
    tags = [c.tag for c in middle]  # 並び順 (DTD): adjust-crop は、マーカーより前
    assert tags.index("adjust-crop") < tags.index("marker")


def test_crop_is_placed_after_note_and_conform_rate_as_the_dtd_requires(
    projects_dir, dtd_validator
):
    def add_children(clip):
        note = ET.Element("note")
        note.text = "メモ"
        conform = ET.Element("conform-rate", {"scaleEnabled": "0"})
        clip.insert(0, conform)
        clip.insert(0, note)

    source = _edited_raw(projects_dir, "noted.fcpxml", add_children)
    (projects_dir / "p.json").write_text(json.dumps({**BASE, "zoom": [ZOOM]}))
    out = projects_dir / service.build_from_plan_file(source, "p.json")["output"]
    middle = _spine(_root(out))[1]
    assert [c.tag for c in middle][:3] == ["note", "conform-rate", "adjust-crop"]
    dtd_validator(out, "1.15")


def test_result_is_valid_fcpxml(projects_dir, dtd_validator):
    out = projects_dir / _build(projects_dir, {"zoom": [ZOOM]})["output"]
    dtd_validator(out, "1.15")


def test_original_file_is_untouched(projects_dir):
    before = (projects_dir / RAW).read_bytes()
    _build(projects_dir, {"zoom": [ZOOM]})
    assert (projects_dir / RAW).read_bytes() == before


@pytest.mark.parametrize(
    ("zoom_items", "word"),
    [
        ([ZOOM, {**ZOOM, "start": 12, "end": 16}], "重なって"),
        ([{**ZOOM, "start": 58, "end": 62}], "範囲外|超え|外"),
        ([{**ZOOM, "start": 70, "end": 72}], "範囲外|外"),
    ],
)
def test_bad_ranges_are_refused_without_writing(projects_dir, zoom_items, word):
    (projects_dir / "p.json").write_text(json.dumps({**BASE, "zoom": zoom_items}))
    before = sorted(p.name for p in projects_dir.iterdir())
    with pytest.raises(FcpAssistError, match=word):
        service.build_from_plan_file(RAW, "p.json")
    assert sorted(p.name for p in projects_dir.iterdir()) == before


def test_clip_that_already_has_a_crop_is_refused(projects_dir):
    def add_crop(clip):
        crop = ET.SubElement(clip, "adjust-crop", {"mode": "pan"})
        ET.SubElement(crop, "pan-rect", {"left": "0", "top": "0", "right": "0", "bottom": "0"})
        ET.SubElement(crop, "pan-rect", {"left": "10", "top": "0", "right": "0", "bottom": "0"})

    source = _edited_raw(projects_dir, "cropped.fcpxml", add_crop)
    (projects_dir / "p.json").write_text(json.dumps({**BASE, "zoom": [ZOOM]}))
    with pytest.raises(FcpAssistError, match="すでに切り抜き"):
        service.build_from_plan_file(source, "p.json")


# --- プランの中で (換算・順序) -------------------------------------------------------------------


def test_zoom_after_cuts_lands_on_the_planned_source_seconds(projects_dir):
    data = {
        "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}],
        "zoom": [{"start": 32, "end": 35, "to": {"x": 0.5, "y": 0.5, "scale": 2}}],
    }
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    zoomed = next(c for c in _spine(root) if c.find("adjust-crop") is not None)
    assert parse_time(zoomed.get("offset")) == 12  # できあがりの 12 秒 (元の動画の 32 秒)
    assert parse_time(zoomed.get("start")) == 32  # 素材の 32 秒から
    assert parse_time(zoomed.get("duration")) == 3


def test_zoom_after_slowmo_is_shifted_by_the_added_time(projects_dir):
    data = {
        "slowmo": [{"start": 5, "end": 6, "speed": 50}],
        "zoom": [{"start": 20, "end": 22, "to": {"x": 0.5, "y": 0.5, "scale": 2}}],
    }
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    zoomed = next(c for c in _spine(root) if c.find("adjust-crop") is not None)
    assert parse_time(zoomed.get("offset")) == 21  # スローで 1 秒延びた分、後ろへ
    assert parse_time(zoomed.get("start")) == 20  # 素材は、元の 20 秒のまま


def test_zoom_overlapping_a_slowmo_range_is_refused(projects_dir):
    data = {
        "slowmo": [{"start": 10, "end": 12, "speed": 50}],
        "zoom": [{"start": 11, "end": 14, "to": {"x": 0.5, "y": 0.5, "scale": 2}}],
    }
    (projects_dir / "p.json").write_text(json.dumps({**BASE, **data}))
    with pytest.raises(FcpAssistError, match="スローの範囲と重なって"):
        service.build_from_plan_file(RAW, "p.json")


def test_zoom_just_after_a_slowmo_range_is_accepted(projects_dir):
    data = {
        "slowmo": [{"start": 10, "end": 12, "speed": 50}],
        "zoom": [{"start": 12, "end": 14, "to": {"x": 0.5, "y": 0.5, "scale": 2}}],
    }
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    zoomed = next(c for c in _spine(root) if c.find("adjust-crop") is not None)
    assert parse_time(zoomed.get("start")) == 12  # スローの直後 (素材の 12 秒から)


def test_everything_together_stays_valid(projects_dir, dtd_validator):
    data = {
        "cuts": [{"start": 10, "end": 30}],
        "slowmo": [{"start": 12, "end": 13}],
        "zoom": [{"start": 20, "end": 23, "to": {"x": 0.8, "y": 0.4, "scale": 1.5}}],
        "telops": [{"time": 25, "text": "ナイス", "duration": 1}],
        "intro": {"text": "導入", "duration": 2},
        "outro": {"source": "sample_outro.fcpxml"},
    }
    result = _build(projects_dir, data, template_sources=TEMPLATES)
    assert result["applied"]["zoom"] == 1
    dtd_validator(projects_dir / result["output"], "1.15")


# --- プランの検査と説明 ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        {"start": 1, "end": 2},
        {"start": 1, "to": {"scale": 2}},
        {"start": 5, "end": 5, "to": {"scale": 2}},
        {"start": 1, "end": 2, "to": []},
        {"start": 1, "end": 2, "to": {"scale": 0.5}},
        {"start": 1, "end": 2, "to": {"scale": 9}},
        {"start": 1, "end": 2, "to": {"x": 1.5, "scale": 2}},
        {"start": 1, "end": 2, "to": {"x": -0.1, "scale": 2}},
        {"start": 1, "end": 2, "to": {"x": True, "scale": 2}},
        {"start": 1, "end": 2, "to": {"x": float("nan"), "scale": 2}},
        {"start": 1, "end": 2, "to": {"scale": "1e1"}},
        {"start": 1, "end": 2, "to": {"scale": 2, "extra": 1}},
        {"start": 1, "end": 2, "to": {"scale": 2}, "from": {"scale": 0.1}},
        {"start": 1, "end": 2, "to": {"scale": 2}, "extra": 1},
    ],
)
def test_invalid_zoom_entries_are_refused(value):
    with pytest.raises(FcpAssistError):
        plans.parse_plan({**BASE, "zoom": [value]})


def test_zoom_defaults_and_description():
    parsed = plans.parse_plan(
        {
            **BASE,
            "zoom": [{"start": 12, "end": 14, "to": {"x": 0.7, "scale": 1.5}, "reason": "打球"}],
        }
    )
    z = parsed.zoom[0]
    assert (
        z.to == zoom.Region(Fraction(7, 10), Fraction(1, 2), Fraction(3, 2))
        and z.start_from == zoom.FULL
    )
    text = "\n".join(plans.describe(parsed))
    assert "ズーム" in text and "1.5 倍" in text and "打球" in text


# --- レビュー指摘: 分割をまたぐテロップ / 使用例 / 数値の書き方 -------------------------------


def _title_durations(root: ET.Element) -> list[Fraction]:
    return [parse_time(t.get("duration")) for t in root.iter("title")]


def test_telop_keeps_its_duration_across_a_zoom_split(projects_dir):
    """ズームで分割されても、同じ場面の続きなので、テロップの長さは短くならない。"""
    data = {
        "zoom": [{"start": 10, "end": 14, "to": {"x": 0.7, "scale": 2}}],
        "telops": [{"time": 9, "text": "a", "duration": 3, "template": 1}],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert _title_durations(root) == [3]


def test_telop_keeps_its_duration_across_a_slowmo_split(projects_dir):
    data = {
        "slowmo": [{"start": 10, "end": 11}],
        "telops": [{"time": 9, "text": "a", "duration": 3, "template": 1}],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert _title_durations(root) == [3]


def test_intro_keeps_its_duration_when_a_zoom_starts_inside_it(projects_dir):
    data = {
        "zoom": [{"start": 1, "end": 4, "to": {"x": 0.7, "scale": 2}}],
        "intro": {"text": "導入", "duration": 3},
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert _title_durations(root) == [3]


def test_telop_is_still_cut_at_a_real_cut_between_different_scenes(projects_dir):
    """粗編集の継ぎ目 (素材が飛ぶ所) では、別の場面に残さない。"""
    data = {
        "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}],
        "telops": [{"time": 18, "text": "a", "duration": 5, "template": 1}],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert _title_durations(root) == [2]


def test_telop_is_cut_where_the_next_clip_is_not_the_continuation(projects_dir):
    """同じ素材でも、続きではない (少し飛ぶ) クリップの手前では、切る。"""
    data = {
        "cuts": [{"start": 10, "end": 20}, {"start": 20.5, "end": 30}],
        "telops": [{"time": 18, "text": "a", "duration": 5, "template": 1}],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert _title_durations(root) == [2]


def test_telop_runs_through_a_zoom_and_a_slowmo_together(projects_dir):
    data = {
        "slowmo": [{"start": 20, "end": 21}],
        "zoom": [{"start": 10, "end": 12, "to": {"x": 0.7, "scale": 2}}],
        "telops": [{"time": 9, "text": "a", "duration": 14, "template": 1}],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert _title_durations(root) == [14]  # 14 秒 (スローの 1 秒増を含む区間) の全体


def test_zoom_ending_right_where_a_slowmo_starts_is_accepted(projects_dir):
    data = {
        "zoom": [{"start": 8, "end": 10, "to": {"x": 0.5, "scale": 2}}],
        "slowmo": [{"start": 10, "end": 12, "speed": 50}],
    }
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    assert sum(c.find("adjust-crop") is not None for c in _spine(root)) == 1


def test_the_example_plan_in_the_readme_really_builds(projects_dir):
    """README の使用例が、そのまま実行できる (例が古くなったり、矛盾したりしない)。"""
    text = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    block = text.split("## 編集プラン", 1)[1].split("```json", 1)[1].split("```", 1)[0]
    example = json.loads(block)
    example["outro"]["source"] = "sample_outro.fcpxml"  # 例の過去の動画は、テスト用に差し替える
    # 0 番はバンパー型 (文字の枠が 2 つ)、1 番は通常のタイトル。README の例の想定に合わせる
    result = _build(
        projects_dir,
        {k: v for k, v in example.items() if k != "schema_version"},
        template_sources=["sample_bumper.fcpxml", "sample_titles.fcpxml"],
    )
    assert result["applied"] == {
        "cuts": 1,
        "slowmo": 1,
        "zoom": 1,
        "telops": 1,
        "intro": 1,
        "outro": 1,
    }


@pytest.mark.parametrize("value", ["12s", "1/2", "1e1", "0x1", "１", " ", "1,5", "abc", "1:30"])
def test_zoom_numbers_must_be_plain_decimals(value):
    with pytest.raises(FcpAssistError):
        plans.parse_plan({**BASE, "zoom": [{"start": 1, "end": 2, "to": {"x": value, "scale": 2}}]})


def test_zoom_numbers_accept_ints_floats_and_decimal_strings():
    for x in (0, 1, 0.25, "0.25", "0", 1e-05):
        parsed = plans.parse_plan(
            {**BASE, "zoom": [{"start": 1, "end": 2, "to": {"x": x, "scale": 2}}]}
        )
        assert 0 <= parsed.zoom[0].to.x <= 1


# --- レビュー指摘: フレームに丸めてから、スローとの重なりを判定する -----------------------------

RAW_2997 = "sample_raw_2997.fcpxml"  # 29.97fps (1 フレーム = 1001/30000 秒)


def _crop_and_slow(root):
    clips = _spine(root)
    crop = next(c for c in clips if c.find("adjust-crop") is not None)
    slow = next(c for c in clips if c.find("timeMap") is not None)
    return crop, slow


def _end(clip):
    return parse_time(clip.get("offset")) + parse_time(clip.get("duration"))


def test_zoom_touching_a_slowmo_range_is_accepted_even_if_the_edges_are_off_the_frame_grid(
    projects_dir,
):
    """30fps: ズーム 8〜10.01 秒、スロー 10.01〜12 秒。どちらも、実際は 10 秒の境目に丸まる。"""
    data = {
        "zoom": [{"start": 8, "end": 10.01, "to": {"x": 0.7, "scale": 2}}],
        "slowmo": [{"start": 10.01, "end": 12, "speed": 50}],
    }
    crop, slow = _crop_and_slow(_root(projects_dir / _build(projects_dir, data)["output"]))
    assert _end(crop) == parse_time(slow.get("offset"))  # ぴったり接する (重ならず、隙間もない)


def test_integer_second_specs_at_29_97_fps_are_accepted(projects_dir):
    """29.97fps: スロー 10〜12 秒、ズーム 12〜14 秒。丸めで 1 フレーム食い込むので詰める。"""
    (projects_dir / "p.json").write_text(
        json.dumps(
            {
                **BASE,
                "slowmo": [{"start": 10, "end": 12, "speed": 50}],
                "zoom": [{"start": 12, "end": 14, "to": {"x": 0.7, "scale": 2}}],
            }
        )
    )
    out = service.build_from_plan_file(RAW_2997, "p.json")["output"]
    crop, slow = _crop_and_slow(_root(projects_dir / out))
    assert parse_time(crop.get("offset")) == _end(slow)  # スローの終わりから始まる
    fd = Fraction(1001, 30000)
    assert parse_time(crop.get("duration")) % fd == 0 and parse_time(crop.get("duration")) >= fd


def test_zoom_before_a_slowmo_at_29_97_fps_is_also_accepted(projects_dir):
    (projects_dir / "p.json").write_text(
        json.dumps(
            {
                **BASE,
                "zoom": [{"start": 8, "end": 10, "to": {"x": 0.7, "scale": 2}}],
                "slowmo": [{"start": 10, "end": 12, "speed": 50}],
            }
        )
    )
    out = service.build_from_plan_file(RAW_2997, "p.json")["output"]
    crop, slow = _crop_and_slow(_root(projects_dir / out))
    assert _end(crop) <= parse_time(slow.get("offset"))


def test_overlapping_by_more_than_a_frame_is_still_refused(projects_dir):
    for data in (
        {
            "slowmo": [{"start": 10, "end": 12}],
            "zoom": [{"start": 11, "end": 14, "to": {"scale": 2}}],
        },
        {
            "zoom": [{"start": 8, "end": 10.2, "to": {"scale": 2}}],
            "slowmo": [{"start": 10, "end": 12}],
        },
    ):
        (projects_dir / "p.json").write_text(json.dumps({**BASE, **data}))
        with pytest.raises(FcpAssistError, match="重なって"):
            service.build_from_plan_file(RAW, "p.json")


def test_a_zoom_that_would_shrink_to_nothing_is_refused(projects_dir):
    """スローの終わりより内側の、ごく短いズームは、詰めると無くなるので、断る。"""
    data = {
        "slowmo": [{"start": 10, "end": 12, "speed": 50}],
        "zoom": [{"start": 11.99, "end": 12.01, "to": {"scale": 2}}],
    }
    (projects_dir / "p.json").write_text(json.dumps({**BASE, **data}))
    with pytest.raises(FcpAssistError, match="重なって"):
        service.build_from_plan_file(RAW, "p.json")


# --- レビュー指摘: トランジションにかかる範囲 ----------------------------------------------------


def _connected_root(projects_dir: Path) -> ET.Element:
    return _root(
        projects_dir / "sample_connected.fcpxml"
    )  # 2 つ目のクリップは 10 秒から、トランジションは 9.5〜10.5 秒


def test_zoom_over_a_transition_is_refused_without_changing_anything(projects_dir):
    root = _connected_root(projects_dir)
    before = ET.tostring(root)
    spec = zoom.ZoomSpec(
        Fraction(51, 5), Fraction(52, 5), zoom.Region(Fraction(1, 2), Fraction(1, 2), Fraction(2))
    )
    with pytest.raises(FcpAssistError, match="トランジションにかかって"):
        zoom.apply_zoom(root, [spec])
    assert ET.tostring(root) == before  # 途中まで書き換えない (保存もされない)


def test_zoom_away_from_the_transition_is_accepted(projects_dir):
    root = _connected_root(projects_dir)
    spec = zoom.ZoomSpec(
        Fraction(12), Fraction(14), zoom.Region(Fraction(1, 2), Fraction(1, 2), Fraction(2))
    )
    result = zoom.apply_zoom(root, [spec])
    assert result[0]["seconds"] == 2
    assert len([c for c in root.find(".//spine") if c.tag == "transition"]) == 1  # 残っている


# どれも、2 つ目のクリップの中で、トランジション (9.5〜10.5 秒) にかかる範囲
@pytest.mark.parametrize(("start", "end"), [(10.0, 10.2), (10.2, 10.4), (10.4, 10.6)])
def test_any_overlap_with_the_transition_is_refused(projects_dir, start, end):
    root = _connected_root(projects_dir)
    spec = zoom.ZoomSpec(
        Fraction(str(start)),
        Fraction(str(end)),
        zoom.Region(Fraction(1, 2), Fraction(1, 2), Fraction(2)),
    )
    with pytest.raises(FcpAssistError):
        zoom.apply_zoom(root, [spec])
