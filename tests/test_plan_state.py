"""プラン画面の状態: ON/OFF、微調整、承認の前後。"""

from __future__ import annotations

import copy

import pytest

from scissaihands.app import plan_state as ps
from scissaihands.errors import FcpAssistError

BASE = {
    "schema_version": 1,
    "title": "t",
    "cuts": [{"start": 31.0, "end": 38.0}, {"start": 40.0, "end": 45.0}],
    "slowmo": [{"start": 33.4, "end": 34.4, "speed": 50}],
    "zoom": [{"start": 41, "end": 43, "to": {"x": 0.7, "y": 0.4, "scale": 1.5}}],
    "telops": [
        {"time": 33.6, "text": "ブンッ", "duration": 0.6, "template": 6},
        {"time": 35.2, "text": "余韻", "duration": 1.8, "template": 3},
    ],
    "intro": {"text": "試合名", "template": 0},
}


def make(**kw):
    return ps.PlanState(copy.deepcopy(BASE), duration_s=kw.get("duration", 60))


def test_starts_as_draft_and_all_on():
    s = make()
    assert s.status == ps.DRAFT
    assert [s.count(k) for k in ps.KINDS] == [2, 1, 1, 2]
    assert all(s.enabled(k, i) for k in ps.KINDS for i in range(s.count(k)))
    assert s.intro_enabled


def test_invalid_plan_is_rejected_at_start():
    with pytest.raises(FcpAssistError):
        ps.PlanState({"schema_version": 2})


def test_plan_for_build_requires_approval():
    s = make()
    with pytest.raises(FcpAssistError):
        s.plan_for_build()
    s.approve()
    assert s.plan_for_build()["cuts"] == BASE["cuts"]


def test_off_items_are_dropped_from_plan():
    s = make()
    s.set_enabled("telops", 0, False)
    s.set_enabled("zoom", 0, False)
    s.set_intro_enabled(False)
    s.approve()
    out = s.plan_for_build()
    assert [t["text"] for t in out["telops"]] == ["余韻"]
    assert out["zoom"] == []
    assert "intro" not in out
    assert s.status == ps.APPROVED


def test_edit_after_approval_cancels_it():
    s = make()
    s.approve()
    s.set_telop_text(0, "ズバッ")
    assert s.status == ps.EDITED
    with pytest.raises(FcpAssistError):
        s.plan_for_build()


def test_setting_same_enabled_value_is_not_an_edit():
    s = make()
    s.approve()
    s.set_enabled("telops", 0, True)
    assert s.status == ps.APPROVED


def test_nudge_moves_by_tenths_without_float_drift():
    s = make()
    v = 33.6
    for _ in range(3):
        v = s.nudge("telops", 0, "time", 1)
    assert v == 33.9
    assert s.nudge("cuts", 0, "start", -1) == 30.9
    assert s.item("cuts", 0)["start"] == 30.9


def test_nudge_rejects_out_of_range_and_keeps_value():
    s = make(duration=46)
    with pytest.raises(FcpAssistError):
        s.nudge("cuts", 1, "end", 20)  # 45 → 47 > 46
    assert s.item("cuts", 1)["end"] == 45.0
    s2 = ps.PlanState({"schema_version": 1, "cuts": [{"start": 0.1, "end": 3}]}, 10)
    with pytest.raises(FcpAssistError):
        s2.nudge("cuts", 0, "start", -2)
    assert s2.status == ps.DRAFT  # 失敗は直したことにならない


def test_nudge_rejects_too_short_span_and_bad_args():
    s = make()
    with pytest.raises(FcpAssistError):
        s.nudge("slowmo", 0, "end", -10)  # 34.4 → 33.4 で長さ 0
    with pytest.raises(FcpAssistError):
        s.nudge("telops", 0, "start", 1)
    with pytest.raises(FcpAssistError):
        s.nudge("cuts", 0, "start", 1.5)
    with pytest.raises(FcpAssistError):
        s.nudge("cuts", 0, "start", True)
    with pytest.raises(FcpAssistError):
        s.nudge("nope", 0, "start", 1)
    with pytest.raises(FcpAssistError):
        s.nudge("cuts", 5, "start", 1)
    with pytest.raises(FcpAssistError):
        s.nudge("cuts", -1, "start", 1)


def test_telop_text_validation():
    s = make()
    with pytest.raises(FcpAssistError):
        s.set_telop_text(0, "  ")
    with pytest.raises(FcpAssistError):
        s.set_telop_text(0, "a\x00b")
    assert s.item("telops", 0)["text"] == "ブンッ"
    s.set_intro_text("2026/12/13")
    assert s.intro["text"] == "2026/12/13"


def test_item_returns_copy():
    s = make()
    s.item("telops", 0)["text"] = "x"
    assert s.item("telops", 0)["text"] == "ブンッ"
    s.intro["text"] = "x"
    assert s.intro["text"] == "試合名"


def test_overlapping_cuts_block_approval():
    s = make()
    s.nudge("cuts", 0, "end", 30)  # 38 → 41、2 本目 (40–) と重なる
    assert any("重なって" in p for p in s.problems())
    with pytest.raises(FcpAssistError):
        s.approve()
    assert s.status == ps.EDITED


def test_items_outside_kept_cuts_block_approval():
    s = make()
    s.set_enabled("cuts", 0, False)  # スローとテロップが残す範囲の外になる
    found = s.problems()
    assert any("スロー" in p for p in found)
    assert any("テロップ" in p for p in found)
    s.set_enabled("slowmo", 0, False)
    s.set_enabled("telops", 0, False)
    s.set_enabled("telops", 1, False)
    assert s.problems() == []


def test_zoom_overlapping_slowmo_blocks():
    s = make()
    s.nudge("zoom", 0, "start", -75)  # 41 → 33.5、スロー (33.4–34.4) と重なる
    s.nudge("zoom", 0, "end", -70)  # 43 → 36
    assert any("スローと重なって" in p for p in s.problems())


def test_all_cuts_off_means_whole_video_with_warning():
    s = make()
    for i in range(2):
        s.set_enabled("cuts", i, False)
    assert s.problems() == []
    assert any("全体を残します" in w for w in s.warnings())
    s.approve()
    assert s.plan_for_build()["cuts"] == []


def test_mark_built_only_after_approval():
    s = make()
    with pytest.raises(FcpAssistError):
        s.mark_built()
    s.approve()
    s.mark_built()
    assert s.status == ps.BUILT


def test_no_intro_means_error_on_intro_edit():
    s = ps.PlanState({"schema_version": 1}, 10)
    with pytest.raises(FcpAssistError):
        s.set_intro_text("x")
    with pytest.raises(FcpAssistError):
        s.set_intro_enabled(False)


def test_time_strings_accepted_by_the_plan_are_accepted_here():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": "1s", "end": "300/24s"}],
            "telops": [{"time": "2s", "text": "a"}],
        },
        20,
    )
    assert s.problems() == []
    assert s.nudge("cuts", 0, "start", 1) == 1.1
    s.approve()


def test_telop_at_the_end_of_a_kept_cut_is_refused():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": 10, "end": 20}],
            "telops": [{"time": 19.9, "text": "a"}],
        },
        60,
    )
    assert s.problems() == []
    s.nudge("telops", 0, "time", 1)  # 20.0 は、残す範囲の外
    assert any("テロップ" in p for p in s.problems())


def test_a_cut_inside_a_long_cut_is_found_even_with_cuts_after_it():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": 0, "end": 10}, {"start": 1, "end": 2}, {"start": 3, "end": 4}],
        },
        60,
    )
    found = [p for p in s.problems() if "重なって" in p]
    assert len(found) == 2


def test_overlapping_slowmos_or_zooms_of_the_same_kind_block_approval():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "slowmo": [{"start": 1, "end": 3, "speed": 50}, {"start": 3, "end": 5, "speed": 50}],
            "zoom": [
                {"start": 6, "end": 8, "to": {"x": 0.5, "y": 0.5, "scale": 1.5}},
                {"start": 8, "end": 9, "to": {"x": 0.5, "y": 0.5, "scale": 1.5}},
            ],
        },
        20,
    )
    assert s.problems() == []  # 接するだけなら作成できる
    s.nudge("slowmo", 0, "end", 1)  # 3 → 3.1、2 件目 (3–5) と重なる
    s.nudge("zoom", 1, "start", -1)  # 8 → 7.9、1 件目 (6–8) と重なる
    found = s.problems()
    assert any("スロー 1 件目と 2 件目" in p for p in found)
    assert any("ズーム 1 件目と 2 件目" in p for p in found)
    with pytest.raises(FcpAssistError):
        s.approve()
    s.set_enabled("slowmo", 1, False)
    s.set_enabled("zoom", 0, False)
    assert s.problems() == []  # OFF の項目は見ない


def test_slowmo_and_zoom_across_touching_cuts_are_accepted():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": 0, "end": 10}, {"start": 10, "end": 20}],
            "slowmo": [{"start": 9, "end": 11, "speed": 50}],
            "zoom": [{"start": 12, "end": 20, "to": {"x": 0.5, "y": 0.5, "scale": 1.5}}],
        },
        60,
    )
    assert s.problems() == []  # 作成側は接するカットを 1 つにまとめる
    s.set_enabled("cuts", 1, False)  # 10–20 を外すと、どちらも残す範囲の外
    found = s.problems()
    assert any("スロー 1 件目が" in p for p in found)
    assert any("ズーム 1 件目が" in p for p in found)


def test_range_may_end_exactly_at_the_end_of_a_kept_cut_but_not_after():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}],
            "slowmo": [{"start": 18, "end": 20, "speed": 50}],
        },
        60,
    )
    assert s.problems() == []  # 終わりがカットの終わりと同じなのは、作成側でも通る
    s.nudge("slowmo", 0, "end", 1)  # 20.1 は、残す範囲を出る
    assert any("スロー 1 件目が" in p for p in s.problems())


def test_null_intro_is_treated_as_no_intro():
    s = ps.PlanState({"schema_version": 1, "intro": None}, 10)
    assert s.intro is None and not s.intro_enabled
    with pytest.raises(FcpAssistError):
        s.set_intro_text("a")
    with pytest.raises(FcpAssistError):
        s.set_intro_enabled(True)
    s.approve()
    assert "intro" not in s.plan_for_build()


def test_telop_at_the_end_of_the_video_is_refused_without_cuts():
    s = ps.PlanState({"schema_version": 1, "telops": [{"time": 59.9, "text": "a"}]}, 60)
    assert s.problems() == []
    s.nudge("telops", 0, "time", 1)  # 60.0 は、動画の終わり (作成側は含めない)
    assert any("動画の範囲の外" in p for p in s.problems())


def test_telop_at_the_end_of_the_video_is_refused_when_all_cuts_are_off():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": 10, "end": 20}],
            "telops": [{"time": 60, "text": "a"}],
        },
        60,
    )
    assert any("残すカットの外" in p for p in s.problems())
    s.set_enabled("cuts", 0, False)
    assert any("動画の範囲の外" in p for p in s.problems())


def test_nested_slowmos_report_every_overlap_at_once():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "slowmo": [
                {"start": 0, "end": 10, "speed": 50},
                {"start": 1, "end": 2, "speed": 50},
                {"start": 3, "end": 4, "speed": 50},
            ],
        },
        60,
    )
    found = [p for p in s.problems() if "重なって" in p]
    assert found == [
        "スロー 1 件目と 2 件目が重なっています。",
        "スロー 1 件目と 3 件目が重なっています。",
    ]


def test_slowmo_and_zoom_past_the_end_of_the_video_are_refused_without_cuts():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "slowmo": [{"start": 59, "end": 61, "speed": 50}],
            "zoom": [{"start": 1, "end": 2, "to": {"x": 0.5, "y": 0.5, "scale": 1.5}}],
        },
        60,
    )
    found = s.problems()
    assert found == ["スロー 1 件目が、動画の範囲の外にあります。"]
    assert (
        ps.PlanState({"schema_version": 1, "slowmo": [{"start": 59, "end": 61}]}).problems() == []
    )


def test_a_cut_past_the_end_of_the_video_is_cut_at_the_end():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": 50, "end": 70}],
            "slowmo": [{"start": 59, "end": 61, "speed": 50}],
            "telops": [{"time": 60, "text": "a"}],
        },
        60,
    )
    found = s.problems()
    assert any("スロー 1 件目が、残すカットの外" in p for p in found)
    assert any("テロップ 1 件目が、残すカットの外" in p for p in found)


def test_a_cut_that_starts_at_or_after_the_end_of_the_video_is_refused():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": 0, "end": 10}, {"start": 60, "end": 70}],
        },
        60,
    )
    assert s.problems() == ["カット 2 件目が、動画の範囲の外にあります。"]
    s.set_enabled("cuts", 1, False)
    assert s.problems() == []


def test_when_every_cut_is_past_the_end_ranges_are_still_checked():
    s = ps.PlanState(
        {
            "schema_version": 1,
            "cuts": [{"start": 70, "end": 80}],
            "slowmo": [{"start": 1, "end": 2, "speed": 50}],
            "telops": [{"time": 1, "text": "a"}],
        },
        60,
    )
    assert s.problems() == [
        "カット 1 件目が、動画の範囲の外にあります。",
        "スロー 1 件目が、残すカットの外にあります。",
        "テロップ 1 件目が、残すカットの外にあります。",
    ]
