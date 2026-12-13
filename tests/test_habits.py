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
    (item,) = habits.extract_all(root)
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


def test_speed_ramps_are_flagged_not_averaged():
    clip = ET.fromstring(  # noqa: S314 (テストの自作ファイル)
        '<asset-clip ref="r1" offset="0s" duration="10s">'
        '<timeMap><timept time="0s" value="0s"/><timept time="2s" value="1s"/>'
        '<timept time="10s" value="8s"/></timeMap></asset-clip>'
    )
    speed, ramp = habits._speed_percent(clip)  # noqa: SLF001
    assert ramp is True and speed == 80.0


def test_clip_without_retime_has_no_speed():
    clip = ET.fromstring('<asset-clip ref="r1" duration="1s"/>')  # noqa: S314 (自作)
    assert habits._speed_percent(clip) == (None, False)  # noqa: SLF001


def test_zero_length_project_is_refused(projects_dir):
    text = (
        (projects_dir / RAW)
        .read_text()
        .replace(
            'sequence format="r1" duration="180000/3000s"', 'sequence format="r1" duration="0s"'
        )
    )
    root = ET.fromstring(text)  # noqa: S314 (テストの自作ファイル)
    assert habits.extract_all(root) == []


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
