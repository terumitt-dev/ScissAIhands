"""過去の完成版から、編集の事実を数える (癖の学習の最初の段階)。"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET  # noqa: S405
from pathlib import Path

import pytest

from scissaihands import cli, service
from scissaihands import server as srv
from scissaihands.errors import FcpAssistError
from scissaihands.fcpxml import habits

RAW = "sample_raw.fcpxml"  # 60 秒 (30fps)
TEMPLATES = ["sample_bumper.fcpxml", "sample_titles.fcpxml"]  # 0 はバンパー型、1 は通常のタイトル

PLAN = {
    "schema_version": 1,
    "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 45}],
    "slowmo": [{"start": 12, "end": 13, "speed": 50}],
    "zoom": [{"start": 35, "end": 38, "to": {"x": 0.7, "y": 0.5, "scale": 1.5}}],
    "telops": [
        {"time": 15, "text": "ナイス！👍", "duration": 1.5, "template": 1},
        {"time": 40, "text": "もう一丁", "duration": 2, "template": 1},
    ],
    "intro": {"text": "2024/10/10", "lines": ["A vs B"], "duration": 3},
    "outro": {"source": "sample_outro.fcpxml"},
}


@pytest.fixture
def draft(projects_dir) -> str:
    """プランの値が分かっている下書きを作って、その名前を返す。"""
    (projects_dir / "p.json").write_text(json.dumps(PLAN), encoding="utf-8")
    return service.build_from_plan_file(RAW, "p.json", template_sources=TEMPLATES)["output"]


def _facts(projects_dir: Path, name: str) -> dict:
    root = ET.parse(projects_dir / name).getroot()  # noqa: S314 (テストの自作ファイル)
    (item,), skipped = habits.extract_all(root)
    assert skipped == []
    return item


# --- 1 つのプロジェクトの事実 ----------------------------------------------------------------


def test_facts_match_the_plan_that_made_the_draft(projects_dir, draft):
    facts = _facts(projects_dir, draft)
    assert facts["frame_rate"] == 30.0
    assert facts["transitions"] == 0
    # スロー: 50% が 1 回 (1 秒分 → 2 秒)
    (slow,) = facts["slowmo"]
    assert slow["speed_percent"] == 50.0 and slow["seconds"] == pytest.approx(2.0, abs=0.04)
    # ズーム: 終わりの倍率が 1.5、始まりは 1.0 (全体)
    (zoom,) = facts["zooms"]
    assert zoom["scale_start"] == 1.0 and zoom["scale_end"] == pytest.approx(1.5, abs=0.001)
    assert zoom["seconds"] == pytest.approx(3.0, abs=0.04)


def test_titles_are_found_with_their_text_look_and_timing(projects_dir, draft):
    facts = _facts(projects_dir, draft)
    by_text = {" / ".join(t["lines"]): t for t in facts["titles"] if t["lines"]}
    telop = by_text["ナイス！👍 / " if False else "ナイス！👍"] if "ナイス！👍" in by_text else None
    assert telop is not None and telop["emoji"] is True and telop["effect"]
    assert telop["seconds"] == pytest.approx(1.5, abs=0.04)
    assert by_text["もう一丁"]["emoji"] is False and by_text["もう一丁"]["chars"] == 4
    # 冒頭のタイトル (導入): 先頭から始まり、2 つの文字の枠 (日付 + 試合名)
    opening = next(t for t in facts["titles"] if t["zone"] == "opening")
    assert opening["lines"] == ["2024/10/10", "A vs B"] and opening["seconds"] == pytest.approx(
        3, abs=0.04
    )


def test_telop_position_in_the_video_follows_the_plan(projects_dir, draft):
    """元の動画の 15 秒のテロップは、できあがりの 6 秒目 (粗編集で 5 秒 + スローで 1 秒)。"""
    facts = _facts(projects_dir, draft)
    telop = next(t for t in facts["titles"] if t["lines"] == ["ナイス！👍"])
    assert telop["at_seconds"] == pytest.approx(6.0, abs=0.1)
    assert 0 < telop["at"] < 1


def test_the_closing_is_described_as_a_shape(projects_dir, draft):
    facts = _facts(projects_dir, draft)
    assert [t["kind"] for t in facts["tail"]] == ["video", "gap"]
    assert facts["tail"][0]["effect"] == "オーガニック" and facts["tail"][0]["overlays"] == 2


def test_clips_are_counted_without_gaps_and_generators(projects_dir, draft):
    facts = _facts(projects_dir, draft)
    assert len(facts["clip_seconds"]) >= 4  # 粗編集・スロー・ズームの分割で、複数に分かれる
    assert facts["gaps"] == 1
    assert sum(facts["clip_seconds"]) == pytest.approx(
        10 + 15 + 1, abs=0.1
    )  # 本編 (スロー分を含む)


def _xml(text: str) -> ET.Element:
    return ET.fromstring(text)  # noqa: S314 (テストの自作の短い XML)


def _clip(points: list[tuple[str, str]]) -> ET.Element:
    """(time, value) の点を持つ timeMap の付いた、10 秒のクリップ。"""
    inner = "".join(f'<timept time="{t}" value="{v}"/>' for t, v in points)
    return _xml(
        f'<asset-clip ref="r1" offset="0s" duration="10s"><timeMap>{inner}</timeMap></asset-clip>'
    )


def test_speed_ramps_are_flagged_and_keep_the_speed_of_each_section():
    info = habits._speed_info(  # noqa: SLF001
        _clip([("0s", "0s"), ("2s", "1s"), ("10s", "8s")])
    )
    assert info["ramp"] is True and info["kind"] == "ramp"
    assert info["segment_speeds"] == [50.0, 87.5]  # 区間ごとの速度。平均 (80%) だけではない


def test_constant_speed_is_not_a_ramp_even_with_three_points():
    info = habits._speed_info(  # noqa: SLF001
        _clip([("0s", "0s"), ("2s", "1s"), ("4s", "2s")])
    )
    assert info["ramp"] is False and info["speed_percent"] == 50.0 and "segment_speeds" not in info


def test_fast_forward_and_normal_speed_are_classified():
    fast = habits._speed_info(_clip([("0s", "0s"), ("5s", "10s")]))  # noqa: SLF001
    assert fast["kind"] == "fast" and fast["speed_percent"] == 200.0
    same = habits._speed_info(_clip([("0s", "0s"), ("5s", "5s")]))  # noqa: SLF001
    assert same["kind"] == "normal"


def test_clip_without_retime_has_no_speed():
    clip = ET.fromstring('<asset-clip ref="r1" duration="1s"/>')  # noqa: S314 (自作)
    assert habits._speed_info(clip) is None  # noqa: SLF001


def test_zero_length_project_is_refused(projects_dir):
    text = (
        (projects_dir / RAW)
        .read_text()
        .replace(
            'sequence format="r1" duration="180000/3000s"', 'sequence format="r1" duration="0s"'
        )
    )
    root = ET.fromstring(text)  # noqa: S314 (テストの自作ファイル)
    assert habits.extract_all(root) == ([], [])


# --- 集計 ---------------------------------------------------------------------------------


def test_summary_has_rates_shares_and_distributions(projects_dir, draft):
    summary = habits.summarize([_facts(projects_dir, draft)])
    assert summary["projects"] == 1
    assert summary["slowmo"]["share_of_projects"] == 1.0 and summary["slowmo"]["speed_percent"] == [
        [50.0, 1]
    ]
    assert summary["zoom"]["share_of_projects"] == 1.0
    assert summary["telops"]["emoji_share"] == 0.5 and summary["telops"]["seconds"]["count"] == 2
    assert summary["opening"]["share_of_projects"] == 1.0
    assert summary["closing"]["share_of_projects"] == 1.0
    minutes = summary["total_minutes"]
    assert summary["telops"]["per_minute"] == pytest.approx(2 / minutes, abs=0.05)


def test_summary_across_projects_counts_shares(projects_dir, draft):
    with_effects = _facts(projects_dir, draft)
    plain = {**with_effects, "slowmo": [], "zooms": [], "titles": [], "tail": []}
    summary = habits.summarize([with_effects, plain])
    assert summary["projects"] == 2
    assert (
        summary["slowmo"]["share_of_projects"] == 0.5
        and summary["zoom"]["share_of_projects"] == 0.5
    )
    assert (
        summary["opening"]["share_of_projects"] == 0.5
        and summary["closing"]["share_of_projects"] == 0.5
    )


def test_empty_summary_is_refused():
    with pytest.raises(FcpAssistError):
        habits.summarize([])


def test_samples_are_capped(projects_dir, draft):
    base = _facts(projects_dir, draft)
    many = [
        {
            **base,
            "titles": [
                {**base["titles"][-1], "zone": "telop", "at_seconds": 10.0, "lines": ["あ" * 500]}
            ]
            * 200,
        }
    ]
    samples = habits.summarize(many)["telops"]["samples"]
    assert len(samples) == habits.MAX_TITLE_SAMPLES
    assert all(len(s["text"]) <= habits.MAX_SAMPLE_CHARS for s in samples)


# --- ファイルとして (サービス・MCP・コマンド) ---------------------------------------------------


def test_analysis_is_saved_as_a_new_file_and_returns_only_relative_paths(projects_dir, draft):
    result = service.analyze_habits_files([draft], "試し")
    assert result["saved_to"] == "試し.habits.json"
    saved = json.loads((projects_dir / result["saved_to"]).read_text(encoding="utf-8"))
    assert saved["summary"]["projects"] == 1 and len(saved["projects"]) == 1
    assert str(projects_dir) not in json.dumps(result, ensure_ascii=False)
    assert str(projects_dir) not in (projects_dir / result["saved_to"]).read_text(encoding="utf-8")
    again = service.analyze_habits_files([draft], "試し")
    assert again["saved_to"] == "試し.habits-2.json"  # 上書きしない


def test_several_files_are_combined_and_bad_ones_are_skipped_with_a_reason(projects_dir, draft):
    (projects_dir / "empty.fcpxml").write_text(
        (projects_dir / RAW)
        .read_text()
        .replace(
            'sequence format="r1" duration="180000/3000s"', 'sequence format="r1" duration="0s"'
        )
    )
    result = service.analyze_habits_files([draft, "empty.fcpxml"])
    assert result["summary"]["projects"] == 1
    # 空のプロジェクトは数えない。ファイルとしては読めたので、飛ばした扱いにはならない
    assert result["skipped"] == []


def test_all_unreadable_is_an_error_with_the_reason(projects_dir):
    (projects_dir / "bad.fcpxml").write_text("<fcpxml>")
    with pytest.raises(FcpAssistError):
        service.analyze_habits_files(["bad.fcpxml"])


@pytest.mark.parametrize("bad", [[], "x", ["../x.fcpxml"], ["/etc/hosts"], ["a\x00b"]])
def test_bad_inputs_are_refused(projects_dir, bad):
    with pytest.raises(FcpAssistError):
        service.analyze_habits_files(bad)


def test_too_many_files_are_refused(projects_dir):
    with pytest.raises(FcpAssistError, match="多すぎ"):
        service.analyze_habits_files([RAW] * (service.MAX_HABIT_FILES + 1))


def test_files_outside_the_folder_are_refused_even_among_valid_ones(projects_dir, draft):
    before = sorted(p.name for p in projects_dir.iterdir())
    with pytest.raises(FcpAssistError, match="許可フォルダ"):
        service.analyze_habits_files([draft, "../outside.fcpxml"])
    assert sorted(p.name for p in projects_dir.iterdir()) == before  # 何も保存されない


def test_the_tool_and_the_command_work(projects_dir, draft, capsys):
    result = srv.analyze_habits([draft], "ツール")
    assert result["summary"]["projects"] == 1
    cli.main(["habits", draft, "--name", "コマンド"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["saved_to"] == "コマンド.habits.json"


def test_the_source_file_is_never_modified(projects_dir, draft):
    before = (projects_dir / draft).read_bytes()
    service.analyze_habits_files([draft])
    assert (projects_dir / draft).read_bytes() == before


def test_dropped_files_outside_the_folder_can_be_analysed(projects_dir, draft, tmp_path):
    """画面アプリでドロップしたファイル (許可フォルダの外) も、読み取りだけで数えられる。"""
    from scissaihands import security

    outside = tmp_path / "user" / "past.fcpxml"
    outside.parent.mkdir()
    outside.write_bytes((projects_dir / draft).read_bytes())
    security.revoke_all_grants()
    with pytest.raises(FcpAssistError):
        service.analyze_habits_files([str(outside)])
    security.grant_file(str(outside))
    try:
        result = service.analyze_habits_files([str(outside)])
    finally:
        security.revoke_all_grants()
    assert (projects_dir / result["saved_to"]).exists()  # 保存先は、許可フォルダ
    assert sorted(p.name for p in outside.parent.iterdir()) == ["past.fcpxml"]


def test_closing_titles_are_not_counted_as_telops(projects_dir, draft):
    """締め (毎回同じ定型) の文字は、テロップの癖に混ぜない。"""
    facts = _facts(projects_dir, draft)
    zones = {" / ".join(x["lines"]): x["zone"] for x in facts["titles"]}
    assert zones["部員募集中!!"] == "closing"
    assert zones["ナイス！👍"] == "telop" and zones["2024/10/10 / A vs B"] == "opening"
    summary = habits.summarize([facts])
    sample_texts = [s["text"] for s in summary["telops"]["samples"]]
    assert "部員募集中!!" not in sample_texts and sample_texts == ["ナイス！👍", "もう一丁"]
    assert summary["telops"]["seconds"]["count"] == 2


def test_a_centred_zoom_uses_both_sides_to_get_the_scale(projects_dir):
    """中央に寄るズームは、左右の両方を切る。倍率は、両方から求める (片側だけだと、半分になる)。"""
    plan = {
        "schema_version": 1,
        "zoom": [{"start": 10, "end": 14, "to": {"x": 0.5, "y": 0.5, "scale": 2}}],
    }
    (projects_dir / "p.json").write_text(json.dumps(plan), encoding="utf-8")
    name = service.build_from_plan_file(RAW, "p.json")["output"]
    (zoom,) = _facts(projects_dir, name)["zooms"]
    assert zoom["scale_end"] == pytest.approx(2.0, abs=0.001)


def test_titles_connected_to_a_clip_are_placed_by_the_parents_start(projects_dir):
    """重ねたタイトルの位置は、親の start からの相対位置。素材の途中から使っても、ずれない。"""
    plan = {
        "schema_version": 1,
        "cuts": [{"start": 20, "end": 30}],  # 親のクリップは、素材の 20 秒目から
        "telops": [{"time": 24, "text": "位置", "duration": 1, "template": 1}],
    }
    (projects_dir / "p.json").write_text(json.dumps(plan), encoding="utf-8")
    name = service.build_from_plan_file(RAW, "p.json", template_sources=TEMPLATES)["output"]
    telop = next(t for t in _facts(projects_dir, name)["titles"] if t["lines"] == ["位置"])
    assert telop["at_seconds"] == pytest.approx(4.0, abs=0.1)  # 切り出しの先頭から 4 秒


def _facts_for(projects_dir: Path, mutate) -> dict:
    """sample_raw を mutate(root) で書き換えたものを集計する (1 つのプロジェクト)。"""
    root = ET.parse(projects_dir / RAW).getroot()  # noqa: S314 (テストの自作ファイル)
    mutate(root)
    (item,), skipped = habits.extract_all(root)
    assert skipped == []
    return item


def _retime(root: ET.Element, points: list[tuple[str, str]]) -> None:
    clip = root.find(".//spine/asset-clip")
    time_map = ET.SubElement(clip, "timeMap")
    for time, value in points:
        ET.SubElement(time_map, "timept", {"time": time, "value": value, "interp": "linear"})


def test_ramps_are_recorded_but_kept_out_of_the_fixed_speed_summary(projects_dir):
    facts = _facts_for(
        projects_dir, lambda r: _retime(r, [("0s", "0s"), ("2s", "1s"), ("10s", "8s")])
    )
    (record,) = facts["slowmo"]
    assert record["ramp"] is True and record["segment_speeds"] == [50.0, 87.5]
    summary = habits.summarize([facts])
    assert summary["slowmo"]["ramps"] == 1
    assert summary["slowmo"]["speed_percent"] == [] and summary["slowmo"]["seconds"] == {"count": 0}
    assert summary["slowmo"]["share_of_projects"] == 0.0  # 一定の速度のスローは、使っていない


def test_fast_forward_is_not_counted_as_slowmo(projects_dir):
    facts = _facts_for(projects_dir, lambda r: _retime(r, [("0s", "0s"), ("5s", "10s")]))
    summary = habits.summarize([facts])
    assert summary["slowmo"]["fast_forward"] == 1 and summary["slowmo"]["speed_percent"] == []


def test_constant_slowmo_is_counted_normally(projects_dir):
    facts = _facts_for(projects_dir, lambda r: _retime(r, [("0s", "0s"), ("10s", "5s")]))
    summary = habits.summarize([facts])
    assert summary["slowmo"]["speed_percent"] == [[50.0, 1]] and summary["slowmo"]["ramps"] == 0


def _append_spine(root: ET.Element, xml: str) -> None:
    root.find(".//spine").append(_xml(xml))


def test_a_trailing_gap_and_title_without_a_background_are_not_a_closing(projects_dir):
    """本編の最後の空白やテロップは、締めではない (テロップの集計から落とさない)。"""

    def add(root):
        root.find("resources").append(_xml('<effect id="r9" name="基本のタイトル" uid="u"/>'))
        _append_spine(root, '<gap name="g" offset="180000/3000s" duration="30/30s" start="0s"/>')
        _append_spine(
            root,
            '<title ref="r9" offset="182000/3000s" duration="30/30s" name="t" start="0s">'
            '<text><text-style ref="a">最後のテロップ</text-style></text>'
            '<text-style-def id="a"><text-style font="Helvetica" fontSize="50"/></text-style-def>'
            "</title>",
        )

    facts = _facts_for(projects_dir, add)
    assert facts["tail"] == []
    (title,) = facts["titles"]
    assert title["zone"] == "telop" and title["lines"] == ["最後のテロップ"]


def test_a_real_closing_is_still_found_after_a_telop_run(projects_dir, draft):
    facts = _facts_for_draft(projects_dir, draft)
    assert [t["kind"] for t in facts["tail"]] == ["video", "gap"]


def _facts_for_draft(projects_dir: Path, name: str) -> dict:
    return _facts(projects_dir, name)


def test_a_broken_crop_value_does_not_stop_the_whole_analysis(projects_dir):
    def break_crop(root):
        clip = root.find(".//spine/asset-clip")
        crop = ET.SubElement(clip, "adjust-crop", {"mode": "pan"})
        ET.SubElement(crop, "pan-rect", {"left": "xx", "top": "0", "right": "0", "bottom": "0"})
        ET.SubElement(crop, "pan-rect", {"left": "0", "top": "0", "right": "0", "bottom": "0"})

    facts = _facts_for(projects_dir, break_crop)
    assert facts["zooms"] == []  # 壊れた値は数えない。ほかの事実は、そのまま数えられる
    assert facts["clip_seconds"]


def test_one_failing_project_does_not_stop_the_other_projects(projects_dir, monkeypatch):
    root = ET.parse(projects_dir / RAW).getroot()  # noqa: S314 (テストの自作ファイル)
    project = root.find(".//project")
    second = ET.fromstring(ET.tostring(project))  # noqa: S314
    second.set("name", "second")
    root.find(".//event").append(second)
    real = habits.extract_facts
    calls = {"n": 0}

    def flaky(root, seq):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("壊れた値")
        return real(root, seq)

    monkeypatch.setattr(habits, "extract_facts", flaky)
    facts, skipped = habits.extract_all(root)
    assert len(facts) == 1 and len(skipped) == 1 and "不正" in skipped[0]


def test_text_and_emoji_are_counted_over_every_text_box(projects_dir):
    """複数の文字の枠を持つタイトルで、1 つ目の枠が空でも、2 つ目以降の文字と絵文字を数える。"""
    plan = {
        "schema_version": 1,
        "telops": [{"time": 10, "text": "", "lines": ["本文👍"], "duration": 1, "template": 0}],
    }
    # 空の本文は、プランの検査で断られるので、本文は 1 文字にして、2 つ目の枠で数える
    plan["telops"][0]["text"] = "あ"
    (projects_dir / "p.json").write_text(json.dumps(plan), encoding="utf-8")
    name = service.build_from_plan_file(RAW, "p.json", template_sources=TEMPLATES)["output"]
    telop = next(t for t in _facts(projects_dir, name)["titles"] if t["zone"] == "telop")
    assert (
        telop["lines"] == ["あ", "本文👍"] and telop["chars"] == len("あ本文👍") and telop["emoji"]
    )
    summary = habits.summarize([_facts(projects_dir, name)])
    assert summary["telops"]["emoji_share"] == 1.0


def test_a_ramp_whose_average_is_exactly_normal_speed_is_still_recorded(projects_dir):
    """平均が 100% でも、速度変化を使った実績と、区間ごとの速度を残す。"""
    facts = _facts_for(
        projects_dir, lambda r: _retime(r, [("0s", "0s"), ("5s", "2s"), ("10s", "10s")])
    )
    (record,) = facts["slowmo"]
    assert record["kind"] == "ramp" and record["segment_speeds"] == [40.0, 160.0]
    assert facts["speed_ramps"] == 1
    summary = habits.summarize([facts])
    assert summary["slowmo"]["ramps"] == 1 and summary["slowmo"]["speed_percent"] == []


def test_a_project_with_an_unreadable_sequence_does_not_hide_the_good_ones(projects_dir):
    """同じファイルの中の、読めない長さのプロジェクトだけを飛ばし、ほかは数える。"""
    root = ET.parse(projects_dir / RAW).getroot()  # noqa: S314 (テストの自作ファイル)
    good = root.find(".//project")
    broken = ET.fromstring(ET.tostring(good))  # noqa: S314
    broken.set("name", "broken")
    broken.find("sequence").set("duration", "broken")
    root.find(".//event").append(broken)
    facts, skipped = habits.extract_all(root)
    assert len(facts) == 1 and len(skipped) == 1 and skipped[0].startswith("プロジェクト 2")


def test_the_service_keeps_the_good_project_of_a_file_that_has_a_broken_one(projects_dir):
    root = ET.parse(projects_dir / RAW).getroot()  # noqa: S314 (テストの自作ファイル)
    broken = ET.fromstring(ET.tostring(root.find(".//project")))  # noqa: S314
    broken.find("sequence").set("duration", "broken")
    root.find(".//event").append(broken)
    ET.ElementTree(root).write(
        projects_dir / "mixed.fcpxml", encoding="utf-8", xml_declaration=True
    )
    result = service.analyze_habits_files(["mixed.fcpxml"])
    assert result["summary"]["projects"] == 1
    assert len(result["skipped"]) == 1 and "1 番目" in result["skipped"][0]


# --- レビュー指摘: 速度は、クリップが使っている範囲で判定する ----------------------------------

RAMP_POINTS = [("0s", "0s"), ("5s", "2s"), ("10s", "10s")]  # 0〜5 秒は 40%、5〜10 秒は 160%


def _used(points: list[tuple[str, str]], start: str, duration: str) -> ET.Element:
    inner = "".join(f'<timept time="{t}" value="{v}"/>' for t, v in points)
    return _xml(
        f'<asset-clip ref="r1" offset="0s" start="{start}" duration="{duration}">'
        f"<timeMap>{inner}</timeMap></asset-clip>"
    )


def test_only_the_part_of_the_speed_map_that_the_clip_uses_counts():
    first_half = habits._speed_info(_used(RAMP_POINTS, "0s", "5s"))  # noqa: SLF001
    assert first_half == {"speed_percent": 40.0, "ramp": False, "kind": "slow"}
    second_half = habits._speed_info(_used(RAMP_POINTS, "5s", "5s"))  # noqa: SLF001
    assert second_half == {"speed_percent": 160.0, "ramp": False, "kind": "fast"}


def test_a_clip_that_crosses_the_speed_change_is_a_ramp_with_the_used_sections_only():
    info = habits._speed_info(_used(RAMP_POINTS, "2s", "6s"))  # noqa: SLF001
    assert (
        info["ramp"] is True and info["kind"] == "ramp" and info["segment_speeds"] == [40.0, 160.0]
    )
    wide = habits._speed_info(_used([*RAMP_POINTS, ("20s", "12s")], "6s", "3s"))  # noqa: SLF001
    assert wide["kind"] == "fast" and wide["ramp"] is False  # 6〜9 秒は、5〜10 秒の区間だけ


def test_a_clip_outside_the_speed_map_is_not_counted():
    assert habits._speed_info(_used(RAMP_POINTS, "30s", "5s")) is None  # noqa: SLF001


def test_a_trimmed_ramp_is_counted_as_a_fixed_slowmo_in_the_summary(projects_dir):
    def trim(root):
        clip = root.find(".//spine/asset-clip")
        clip.set("start", "0s")
        clip.set("duration", "150/30s")  # 5 秒だけ使う
        _retime(root, RAMP_POINTS)

    facts = _facts_for(projects_dir, trim)
    (record,) = facts["slowmo"]
    assert record["kind"] == "slow" and record["speed_percent"] == 40.0 and not record["ramp"]
    summary = habits.summarize([facts])
    assert summary["slowmo"]["speed_percent"] == [[40.0, 1]]
    assert summary["slowmo"]["share_of_projects"] == 1.0 and summary["slowmo"]["ramps"] == 0


def test_a_broken_speed_map_is_ignored_not_fatal():
    zero = habits._speed_info(_used([("0s", "0s"), ("0s", "1s")], "0s", "5s"))  # noqa: SLF001
    backwards = habits._speed_info(_used([("5s", "0s"), ("2s", "1s")], "0s", "5s"))  # noqa: SLF001
    assert zero is None and backwards is None


def test_a_clip_without_a_duration_uses_the_rest_of_its_asset(projects_dir):
    """長さを書かないクリップは、素材の終わりまで使う。その範囲で速度を判定する。"""

    def trim(root):
        clip = root.find(".//spine/asset-clip")
        clip.set("start", "40s")
        del clip.attrib["duration"]  # 素材 (60 秒) の 40 秒から、終わりまで = 20 秒
        _retime(
            root, [("0s", "0s"), ("30s", "15s"), ("60s", "60s")]
        )  # 0〜30 秒は 50%、30〜60 秒は 150%

    root = ET.parse(projects_dir / RAW).getroot()  # noqa: S314 (テストの自作ファイル)
    trim(root)
    root.find(".//sequence").set("duration", "20s")
    (facts,), skipped = habits.extract_all(root)
    assert skipped == []
    (record,) = facts["slowmo"]
    assert record["kind"] == "fast" and record["speed_percent"] == 150.0 and not record["ramp"]


# --- レビュー指摘: 接続ストーリーラインの中のタイトル -------------------------------------------


def _add_effect(root: ET.Element) -> None:
    root.find("resources").append(_xml('<effect id="r9" name="基本のタイトル" uid="u"/>'))


def _title_xml(text: str, offset: str, duration: str = "2s") -> str:
    return (
        f'<title ref="r9" offset="{offset}" duration="{duration}" name="{text}" start="0s">'
        f'<text><text-style ref="a">{text}</text-style></text></title>'
    )


def _titles_by_text(facts: dict) -> dict[str, dict]:
    return {" / ".join(t["lines"]): t for t in facts["titles"]}


def test_titles_inside_a_connected_storyline_are_counted_at_their_real_position(projects_dir):
    def add(root):
        _add_effect(root)
        clip = root.find(".//spine/asset-clip")
        line = ET.SubElement(clip, "spine", {"lane": "1", "offset": "10s"})
        line.append(_xml(_title_xml("本文👍", "0s")))
        line.append(_xml(_title_xml("二つ目", "2s")))

    titles = _titles_by_text(_facts_for(projects_dir, add))
    assert titles["本文👍"]["at_seconds"] == 10.0 and titles["本文👍"]["emoji"] is True
    assert titles["二つ目"]["at_seconds"] == 12.0 and titles["二つ目"]["chars"] == 3


def test_storyline_positions_use_the_first_member_and_the_parents_start(projects_dir):
    """親が素材の途中 (start 20 秒) から使われ、中の時間が 100 秒から始まるとき。"""

    def add(root):
        _add_effect(root)
        clip = root.find(".//spine/asset-clip")
        clip.set("start", "20s")
        clip.set("duration", "30s")
        root.find(".//sequence").set("duration", "30s")
        line = ET.SubElement(clip, "spine", {"lane": "1", "offset": "25s"})  # 親の 5 秒目
        line.append(_xml(_title_xml("先頭", "100s")))
        line.append(_xml(_title_xml("後ろ", "103s")))

    titles = _titles_by_text(_facts_for(projects_dir, add))
    assert titles["先頭"]["at_seconds"] == 5.0
    assert titles["後ろ"]["at_seconds"] == 8.0


def test_titles_connected_to_a_clip_inside_a_storyline_are_counted(projects_dir):
    def add(root):
        _add_effect(root)
        clip = root.find(".//spine/asset-clip")
        line = ET.SubElement(clip, "spine", {"lane": "1", "offset": "10s"})
        inner = _xml(
            '<asset-clip ref="r2" offset="0s" start="0s" duration="5s" name="inner">'
            + _title_xml("中のクリップ", "1s")
            + "</asset-clip>"
        )
        line.append(inner)

    titles = _titles_by_text(_facts_for(projects_dir, add))
    assert titles["中のクリップ"]["at_seconds"] == 11.0


def test_storyline_titles_are_classified_by_their_position(projects_dir):
    def add(root):
        _add_effect(root)
        clip = root.find(".//spine/asset-clip")
        line = ET.SubElement(clip, "spine", {"lane": "1", "offset": "1s"})
        line.append(_xml(_title_xml("導入のように", "0s")))

    titles = _titles_by_text(_facts_for(projects_dir, add))
    assert titles["導入のように"]["zone"] == "opening"  # 5 秒より前に始まる


# --- レビュー指摘: 逆再生と止まった画像は、スローに数えない -----------------------------------


@pytest.mark.parametrize(
    ("points", "kind", "speed"),
    [
        ([("0s", "10s"), ("5s", "0s")], "reverse", -200.0),  # 2 倍速の逆再生
        ([("0s", "5s"), ("5s", "0s")], "reverse", -100.0),  # 通常速度の逆再生
        ([("0s", "2s"), ("5s", "0s")], "reverse", -40.0),  # 逆再生のスロー
        ([("0s", "3s"), ("5s", "3s")], "freeze", 0.0),  # 止まった画像
    ],
)
def test_reverse_and_freeze_are_not_slowmo(points, kind, speed):
    info = habits._speed_info(_used(points, "0s", "5s"))  # noqa: SLF001
    assert info == {"speed_percent": speed, "ramp": False, "kind": kind}


def test_forward_then_backward_is_a_ramp_not_a_slowmo():
    info = habits._speed_info(_used([("0s", "0s"), ("2s", "2s"), ("5s", "0s")], "0s", "5s"))  # noqa: SLF001
    assert (
        info["ramp"] is True and info["kind"] == "ramp" and info["segment_speeds"] == [100.0, -66.7]
    )


def test_the_summary_counts_reverse_and_freeze_separately(projects_dir):
    reversed_clip = _facts_for(projects_dir, lambda r: _retime(r, [("0s", "60s"), ("60s", "0s")]))
    frozen = _facts_for(projects_dir, lambda r: _retime(r, [("0s", "3s"), ("60s", "3s")]))
    summary = habits.summarize([reversed_clip, frozen])
    slow = summary["slowmo"]
    assert slow["reverse"] == 1 and slow["freeze"] == 1
    assert slow["speed_percent"] == [] and slow["share_of_projects"] == 0.0
    assert slow["per_minute"] == 0.0  # 逆再生や止まった画像は、スローの頻度に入らない


def test_the_same_file_listed_twice_or_through_a_link_is_counted_once(
    projects_dir, draft, tmp_path
):
    link = tmp_path / "link.fcpxml"
    link.symlink_to(projects_dir / draft)
    from scissaihands import security

    security.grant_file(str(link))
    try:
        result = service.analyze_habits_files([draft, draft, str(link)])
    finally:
        security.revoke_all_grants()
    assert result["summary"]["projects"] == 1  # 水増しされない
    assert len(result["skipped"]) == 2 and all("同じファイル" in s for s in result["skipped"])
