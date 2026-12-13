"""見せ場の候補を、ルールで出す (強い音のあとに、動きが増えた場面)。"""

from __future__ import annotations

import json

import pytest

from scissaihands import cli, service, suggest
from scissaihands import server as srv
from scissaihands.errors import FcpAssistError
from scissaihands.fcpxml import plan as plans

# 空振りの 1 球の動画 (41 秒) で、実際に測った数値。動きの全区間は、2 秒ごと。
# 0〜32 秒は静かで (1.2〜1.5)、33.8 秒の空振りのあとで、動きが増える (2.0 → 4.8)。
MOTION = [
    1.3,
    1.2,
    1.2,
    1.2,
    1.3,
    1.3,
    1.5,
    1.3,
    1.3,
    1.4,
    1.5,
    1.3,
    1.3,
    1.4,
    1.4,
    1.3,
    1.3,  # 0〜34 秒
    2.0,
    3.05,
    3.94,
    4.79,  # 34〜41 秒 (実際に測った値)
]
PEAKS = [
    {"rank": 1, "peak": "0.090", "score_db": 51.2},  # 録画の開始の衝撃
    {"rank": 7, "peak": "4.410", "score_db": 17.1},  # 弱い
    {"rank": 4, "peak": "9.430", "score_db": 36.6},  # 見送りの 1 球 (あとの動きは、変わらない)
    {"rank": 8, "peak": "15.730", "score_db": 13.8},
    {"rank": 3, "peak": "20.700", "score_db": 39.0},  # 見送りの 1 球
    {"rank": 6, "peak": "26.400", "score_db": 23.0},
    {"rank": 2, "peak": "33.810", "score_db": 40.1},  # 空振り (見せ場)
    {"rank": 5, "peak": "38.710", "score_db": 29.0},  # あと始末の動き
]


def _notes(**over):
    segments = [[i * 2.0, min((i + 1) * 2.0, 41.0), m] for i, m in enumerate(MOTION)]
    assert len(segments) == 21 and segments[-1][1] == 41.0
    notes = {
        "media": "game.mp4",
        "analyzed": {"start": "0.000", "seconds": 41.0},
        "audio_peaks": PEAKS,
        "motion_top": [],
        "motion_segments": segments,
        "scene_changes": [],
        "speech": {"status": "ok", "segments": []},
    }
    notes.update(over)
    return notes


def _validated(result):
    """候補は、手で書いたプランと同じ検査を、必ず通る。"""
    return plans.parse_plan(result["plan"])


# --- 選び方 -------------------------------------------------------------------------------


def test_the_one_play_with_a_rise_in_motion_is_chosen_and_the_other_pitches_are_not():
    result = suggest.suggest(_notes())
    (highlight,) = result["highlights"]
    assert highlight["peak"] == 33.81 and highlight["motion_ratio"] > 1.35
    assert result["confidence"] == "medium"


def test_it_matches_what_a_person_chose_for_the_same_video():
    """人が決めたもの: カット 31.0〜38.0 秒、スロー 33.4〜34.4 秒 (標準の 50%)。"""
    plan = suggest.suggest(_notes())["plan"]
    (cut,) = plan["cuts"]
    assert abs(cut["start"] - 31.0) < 1.0 and abs(cut["end"] - 38.0) < 1.0
    (slow,) = plan["slowmo"]
    assert (
        abs(slow["start"] - 33.4) < 0.1 and abs(slow["end"] - 34.4) < 0.1 and slow["speed"] == 50.0
    )
    assert plan["zoom"] == []  # ズームは、入れない


def test_a_strong_sound_alone_is_not_a_highlight():
    """見送りの 1 球でも、ミットの音は強い (9.4 秒・20.7 秒)。動きが増えないものは、除く。"""
    notes = _notes(audio_peaks=[PEAKS[2], PEAKS[4]])  # 動きが増えない 2 つだけ
    result = suggest.suggest(notes)
    assert result["confidence"] == "low"  # 見せ場が無いので、仮に選んだだけ
    assert any("自信が低い" in w for w in result["warnings"])


def test_the_start_of_the_recording_is_ignored():
    notes = _notes(audio_peaks=[PEAKS[0], PEAKS[6]])
    assert [h["peak"] for h in suggest.suggest(notes)["highlights"]] == [33.81]


def test_the_aftermath_is_not_a_second_highlight_even_with_a_bigger_rise_in_motion():
    """38.7 秒は、あと始末 (動きの倍率は、33.8 秒より大きい)。順位は音の強さ、倍率は合否の基準。"""
    result = suggest.suggest(_notes())
    assert [h["peak"] for h in result["highlights"]] == [33.81]
    assert any("あと始末" in w for w in result["warnings"])


def test_far_apart_plays_are_separate_highlights():
    motion = [1.3] * 20
    motion[5:8] = [3.0, 3.0, 3.0]  # 10〜16 秒 (動きが増える)
    motion[15:18] = [3.0, 3.0, 3.0]  # 30〜36 秒
    notes = _notes(
        audio_peaks=[{"peak": "9.0", "score_db": 38.0}, {"peak": "29.0", "score_db": 36.0}],
        motion_segments=[[i * 2.0, (i + 1) * 2.0, m] for i, m in enumerate(motion)],
    )
    result = suggest.suggest(notes)
    assert [h["peak"] for h in result["highlights"]] == [9.0, 29.0]
    assert len(result["plan"]["cuts"]) == 2 and len(result["plan"]["slowmo"]) == 2
    _validated(result)


def test_close_highlights_are_merged_into_one_cut_but_keep_their_own_slowmo():
    motion = [1.3] * 20
    motion[5:12] = [3.0] * 7
    notes = _notes(
        audio_peaks=[{"peak": "9.5", "score_db": 38.0}, {"peak": "16.5", "score_db": 37.0}],
        motion_segments=[[i * 2.0, (i + 1) * 2.0, m] for i, m in enumerate(motion)],
    )
    result = suggest.suggest(notes)
    assert len(result["highlights"]) == 2
    assert len(result["plan"]["cuts"]) == 1 and len(result["plan"]["slowmo"]) == 2


def test_at_most_the_configured_number_of_highlights():
    motion = [3.0 if i % 4 == 2 else 1.0 for i in range(20)]
    peaks = [{"peak": f"{i * 8 + 1.0}", "score_db": 40.0 - i} for i in range(5)]
    notes = _notes(
        audio_peaks=peaks,
        motion_segments=[[i * 2.0, (i + 1) * 2.0, m] for i, m in enumerate(motion)],
    )
    assert (
        len(suggest.suggest(notes, suggest.Params(max_highlights=2, min_ratio=1.5))["highlights"])
        <= 2
    )


# --- 範囲 ---------------------------------------------------------------------------------


def test_the_cut_starts_before_the_sound_and_ends_when_the_motion_settles():
    motion = [1.3] * 20
    motion[8:10] = [3.0, 3.0]  # 16〜20 秒だけ動く
    notes = _notes(
        audio_peaks=[{"peak": "16.5", "score_db": 38.0}],
        motion_segments=[[i * 2.0, (i + 1) * 2.0, m] for i, m in enumerate(motion)],
    )
    (cut,) = suggest.suggest(notes)["plan"]["cuts"]
    assert (
        cut["start"] == pytest.approx(16.5 - 2.5) and 20.0 <= cut["end"] <= 21.5
    )  # 動きが収まるまで


def test_the_cut_never_goes_past_the_configured_limit_after_the_sound():
    (cut,) = suggest.suggest(_notes())["plan"]["cuts"]  # 動きが最後まで続く動画
    assert cut["end"] <= 33.81 + suggest.Params().after_s + 0.01


def test_the_cut_stays_inside_the_part_of_the_video_that_was_analysed():
    notes = _notes(analyzed={"start": "60.000", "seconds": 20.0})
    notes["audio_peaks"] = [{"peak": "61.0", "score_db": 38.0}]
    notes["motion_segments"] = [[60 + i * 2.0, 62 + i * 2.0, 3.0 if i else 1.3] for i in range(10)]
    notes["motion_segments"][0][2] = 1.0
    result = suggest.suggest(notes)
    (cut,) = result["plan"]["cuts"]
    assert cut["start"] >= 60.0 and cut["end"] <= 80.0  # 前にも後ろにも、はみ出さない


def test_the_slowmo_is_always_inside_a_cut():
    result = suggest.suggest(_notes())
    for slow in result["plan"]["slowmo"]:
        assert any(
            c["start"] <= slow["start"] and slow["end"] <= c["end"] for c in result["plan"]["cuts"]
        )


# --- テロップの案 ---------------------------------------------------------------------------


def _speech(*items):
    return {
        "status": "ok",
        "segments": [{"start": str(a), "end": str(b), "text": t} for a, b, t in items],
    }


def test_speech_inside_the_cut_becomes_a_telop_draft_marked_as_uncertain():
    notes = _notes(speech=_speech((34.2, 34.8, "ナイス")))
    (telop,) = suggest.suggest(notes)["plan"]["telops"]
    assert telop["text"] == "ナイス" and telop["time"] == 34.2
    assert 0.8 <= telop["duration"] <= 2.5 and "聞き間違い" in telop["reason"]


def test_speech_outside_the_cut_is_not_used():
    assert suggest.suggest(_notes(speech=_speech((6.2, 6.6, "はい"))))["plan"]["telops"] == []


@pytest.mark.parametrize("text", ["。", "…", "！！", " ", "あ", ""])
def test_marks_and_one_character_are_not_telops(text):
    assert suggest.suggest(_notes(speech=_speech((34.0, 34.5, text))))["plan"]["telops"] == []


def test_the_number_of_telops_and_the_template_are_limited_and_configurable():
    items = [(34.0 + i * 0.3, 34.2 + i * 0.3, f"言葉{i}") for i in range(10)]
    result = suggest.suggest(
        _notes(speech=_speech(*items)), suggest.Params(max_telops=3, telop_template=4)
    )
    assert len(result["plan"]["telops"]) == 3
    assert all(t["template"] == 4 for t in result["plan"]["telops"])


def test_a_note_without_usable_speech_says_so():
    assert any("声の文字がありません" in w for w in suggest.suggest(_notes())["warnings"])


# --- 足りないデータ・壊れたデータ -----------------------------------------------------------------


def test_an_old_note_without_the_full_motion_still_works_with_a_warning():
    notes = _notes(motion_segments=None)
    del notes["motion_segments"]
    notes["motion_top"] = [{"start": "34.000", "end": "36.000", "motion": 2.0}]
    result = suggest.suggest(notes)
    assert result["highlights"] and any("古い理解メモ" in w for w in result["warnings"])


def test_without_any_motion_only_the_sound_is_used_and_confidence_is_low():
    notes = _notes(motion_segments=[])
    result = suggest.suggest(notes)
    assert result["confidence"] == "low" and any("音のピークだけ" in w for w in result["warnings"])
    _validated(result)


def test_no_strong_sound_gives_a_clear_error_not_an_empty_plan():
    with pytest.raises(FcpAssistError, match="作れません"):
        suggest.suggest(_notes(audio_peaks=[{"peak": "5", "score_db": 5.0}]))
    with pytest.raises(FcpAssistError):
        suggest.suggest(_notes(audio_peaks=[]))


@pytest.mark.parametrize(
    "analyzed", [None, {}, {"seconds": "x"}, {"seconds": 0}, {"seconds": -5}, "x"]
)
def test_a_note_without_a_usable_range_is_refused(analyzed):
    notes = _notes()
    if analyzed is None:
        del notes["analyzed"]
    else:
        notes["analyzed"] = analyzed
    with pytest.raises(FcpAssistError, match="調べた範囲"):
        suggest.suggest(notes)


def test_garbage_values_are_ignored_not_fatal():
    notes = _notes(
        audio_peaks=[
            *PEAKS,
            "x",
            {"peak": "nan", "score_db": 50},
            {"peak": "5", "score_db": None},
            {},
        ],
        motion_segments=[*_notes()["motion_segments"], [1, 2], ["a", "b", "c"], "x", [5, 4, 1.0]],
    )
    assert suggest.suggest(notes)["highlights"][0]["peak"] == 33.81


# --- 出力の形 -------------------------------------------------------------------------------


def test_every_suggestion_passes_the_normal_plan_validation_and_has_short_reasons():
    for notes in (_notes(), _notes(speech=_speech((34.2, 34.8, "ナイス")))):
        result = suggest.suggest(notes)
        parsed = _validated(result)
        assert parsed.zoom == [] and parsed.cuts and parsed.slowmo
        for item in [*result["plan"]["cuts"], *result["plan"]["slowmo"], *result["plan"]["telops"]]:
            assert 0 < len(item["reason"]) <= plans.MAX_REASON_LENGTH
        assert "要確認" in result["plan"]["cuts"][0]["reason"]
        assert any("画像で確かめて" in w for w in result["warnings"])


def test_the_same_notes_always_give_the_same_suggestion():
    assert suggest.suggest(_notes()) == suggest.suggest(_notes())


# --- サービス・コマンド・ツール ------------------------------------------------------------


@pytest.fixture
def notes_file(projects_dir):
    notes = _notes(analyzed={"start": "0.000", "seconds": 60.0})
    (projects_dir / "game.notes.json").write_text(json.dumps(notes, ensure_ascii=False))
    return "game.notes.json"


def test_the_suggestion_is_saved_as_a_new_plan_and_nothing_is_built(projects_dir, notes_file):
    result = service.suggest_plan_file(notes_file, name="候補")
    assert result["plan_file"] == "候補.plan.json" and any(
        "粗編集" in line for line in result["description"]
    )
    assert not list(projects_dir.glob("*.draft*.fcpxml"))
    again = service.suggest_plan_file(notes_file, name="候補")
    assert again["plan_file"] == "候補.plan-2.json"  # 上書きしない


def test_the_saved_suggestion_can_be_built_after_approval(projects_dir, notes_file):
    name = service.suggest_plan_file(notes_file, outro_source="sample_outro.fcpxml")["plan_file"]
    out = service.build_from_plan_file("sample_raw.fcpxml", name, dry_run=True)
    assert (
        out["applied"]["cuts"] == 1
        and out["applied"]["slowmo"] == 1
        and out["applied"]["outro"] == 1
    )


def test_save_false_writes_nothing(projects_dir, notes_file):
    result = service.suggest_plan_file(notes_file, save=False)
    assert "plan_file" not in result and not list(projects_dir.glob("*.plan*.json"))


@pytest.mark.parametrize("path", ["../x.json", "none.json", "/etc/hosts"])
def test_paths_must_be_inside_the_folder(projects_dir, path):
    with pytest.raises(FcpAssistError):
        service.suggest_plan_file(path)


def test_the_note_must_be_an_understanding_note(projects_dir):
    (projects_dir / "x.json").write_text('{"hello": 1}')
    with pytest.raises(FcpAssistError, match="理解メモ"):
        service.suggest_plan_file("x.json")


def test_the_command_and_the_tool_work(projects_dir, notes_file, capsys):
    cli.main(["suggest", notes_file, "--name", "コマンド"])
    assert json.loads(capsys.readouterr().out)["plan_file"] == "コマンド.plan.json"
    assert srv.suggest_plan(notes_file, name="ツール")["plan_file"] == "ツール.plan.json"
    with pytest.raises(Exception) as exc:
        srv.suggest_plan("none.json")
    assert "対処" in str(exc.value)


def test_a_recording_start_thump_followed_by_motion_is_still_ignored():
    """録画を始めた直後の音は、そのあとに動きが増えても、見せ場にしない。"""
    motion = [4.0, 4.0] + [1.3] * 18  # 開始直後は、構えを直す動きが大きい
    notes = _notes(
        audio_peaks=[{"peak": "0.090", "score_db": 51.2}, PEAKS[6]],
        motion_segments=[[i * 2.0, (i + 1) * 2.0, m] for i, m in enumerate(motion)],
    )
    assert [h["peak"] for h in suggest.suggest(notes)["highlights"]] != [0.09]


# --- 自己レビューの指摘 -----------------------------------------------------------------------


def test_a_very_long_spoken_text_is_cut_to_the_telop_limit_and_the_plan_stays_valid():
    result = suggest.suggest(_notes(speech=_speech((34.2, 34.8, "あ" * 150))))
    (telop,) = result["plan"]["telops"]
    assert len(telop["text"]) == plans.titles.validate_text.__globals__["MAX_TEXT_LENGTH"]
    assert len(telop["reason"]) <= plans.MAX_REASON_LENGTH
    _validated(result)  # 長い声の文字で、候補全体が検査に落ちない


def test_control_characters_are_removed_from_the_spoken_text():
    result = suggest.suggest(_notes(speech=_speech((34.2, 34.8, "ナ\x00イ\x07ス\x1f"))))
    assert result["plan"]["telops"][0]["text"] == "ナイス"
    _validated(result)


def test_motion_before_the_sound_does_not_make_a_highlight():
    """音の直前の大きな動き (投球の前触れ) は、音をまたぐ区間に入っても、「音のあと」に数えない。"""
    motion = [1.3] * 21
    motion[16] = 4.0  # 32〜34 秒。ピーク 33.5 秒をまたぐ。あとは静か
    notes = _notes(
        audio_peaks=[{"peak": "33.5", "score_db": 40.0}],
        motion_segments=[[i * 2.0, min((i + 1) * 2.0, 41.0), m] for i, m in enumerate(motion)],
    )
    result = suggest.suggest(notes)
    assert result["confidence"] == "low" and any(
        "動きが増えた場面がありません" in w for w in result["warnings"]
    )


def test_motion_right_after_the_sound_still_counts():
    motion = [1.3] * 21
    motion[17] = 4.0  # 34〜36 秒 (ピーク 33.5 秒のあと)
    notes = _notes(
        audio_peaks=[{"peak": "33.5", "score_db": 40.0}],
        motion_segments=[[i * 2.0, min((i + 1) * 2.0, 41.0), m] for i, m in enumerate(motion)],
    )
    assert suggest.suggest(notes)["confidence"] == "medium"


def test_an_old_note_does_not_use_the_motion_ratio_at_all():
    """上位の区間だけでは、普段の動きを測れない (基準が高く出る)。最初から、音だけ・自信が低い。"""
    notes = _notes()
    del notes["motion_segments"]
    notes["motion_top"] = [
        {"start": "34.000", "end": "36.000", "motion": 2.0},
        {"start": "36.000", "end": "38.000", "motion": 3.05},
    ]
    result = suggest.suggest(notes)
    assert result["confidence"] == "low"
    assert any("音のピークだけで選びました" in w and "作り直す" in w for w in result["warnings"])
    assert not any(
        "動きが増えた場面がありません" in w for w in result["warnings"]
    )  # 関係のない理由を出さない
    assert all(h["motion_ratio"] is None for h in result["highlights"])


def test_a_telop_is_shortened_to_stay_inside_the_cut():
    """見せ場の終わり (38.8 秒) の 0.5 秒前に始まる声は、表示が、残す範囲の終わりで切れる。"""
    (cut,) = suggest.suggest(_notes())["plan"]["cuts"]
    start = round(cut["end"] - 0.5, 2)
    result = suggest.suggest(_notes(speech=_speech((start, start + 2.0, "ギリギリ"))))
    (telop,) = result["plan"]["telops"]
    assert telop["time"] + telop["duration"] <= cut["end"] + 0.001
    _validated(result)


def test_a_telop_too_close_to_the_end_of_the_cut_is_dropped():
    (cut,) = suggest.suggest(_notes())["plan"]["cuts"]
    start = round(cut["end"] - 0.2, 2)  # 残りが 0.2 秒 (最低の長さに足りない)
    assert (
        suggest.suggest(_notes(speech=_speech((start, start + 1.0, "遅すぎ"))))["plan"]["telops"]
        == []
    )


def test_overlapping_telops_are_not_made():
    items = [(34.0, 34.2, "ひとつめ"), (34.5, 34.7, "ふたつめ"), (36.5, 36.8, "みっつめ")]
    texts = [t["text"] for t in suggest.suggest(_notes(speech=_speech(*items)))["plan"]["telops"]]
    assert texts == [
        "ひとつめ",
        "みっつめ",
    ]  # ひとつめは、表示 (0.8 秒) が 34.8 秒まで。ふたつめは重なるので、飛ばす
    telops = suggest.suggest(_notes(speech=_speech(*items)))["plan"]["telops"]
    for first, second in zip(telops, telops[1:], strict=False):
        assert first["time"] + first["duration"] <= second["time"]


def test_the_motion_segment_length_grows_for_long_videos_to_stay_under_the_limit():
    assert service._motion_segment_seconds(41.0) == 2.0  # noqa: SLF001
    assert service._motion_segment_seconds(3000.0) == 2.0  # noqa: SLF001
    for seconds in (3601.0, 7200.0, 20000.0, 86400.0):
        length = service._motion_segment_seconds(seconds)  # noqa: SLF001
        assert seconds / length <= service.MAX_SEGMENTS


def test_notes_never_get_an_empty_list_when_the_motion_segments_were_omitted(
    projects_dir, monkeypatch
):
    """区間が省かれたとき、空の一覧 (動きが無い、と読める) にせず、省かれたと分かるようにする。"""
    from audio_helpers import synth, write_wav
    from video_helpers import frames, write_video

    from scissaihands.analysis.ffmpeg import find_ffmpeg

    try:
        ffmpeg = find_ffmpeg()
    except FcpAssistError:
        pytest.skip("ffmpeg がありません")
    wav = write_wav(projects_dir / "a.wav", synth(seconds=6, impacts=((2.0, 0.8),), cheer=None))
    write_video(ffmpeg, projects_dir / "a.mp4", frames(seconds=6, cut_at=None), wav=wav)
    real = service.analyze_motion_file

    def omitted(*args, **kwargs):
        result = real(*args, **kwargs)
        result.pop("segments", None)
        result["segments_omitted"] = "省略"
        return result

    monkeypatch.setattr(service, "analyze_motion_file", omitted)
    notes = service.understand_video_file("a.mp4", use_speech=False, save=False)
    assert "motion_segments" not in notes and notes["motion_segments_omitted"] is True


# --- レビュー指摘 (Codex・Claude) -----------------------------------------------------------


def _notes_with(motion_at: dict[int, float], peaks: list[dict]):
    motion = [1.3] * 21
    for index, value in motion_at.items():
        motion[index] = value
    return _notes(
        audio_peaks=peaks,
        motion_segments=[[i * 2.0, min((i + 1) * 2.0, 41.0), m] for i, m in enumerate(motion)],
    )


def test_the_motion_that_made_it_a_highlight_stays_inside_the_cut_even_after_a_quiet_gap():
    """音のすぐあとが静かで、その次に動きが増える。見せ場にした根拠の動き (12〜14 秒) を、残す。"""
    notes = _notes_with({6: 3.9}, [{"peak": "9.0", "score_db": 38.0}])
    result = suggest.suggest(notes)
    (cut,) = result["plan"]["cuts"]
    assert cut["start"] <= 9.0 - 2.0 and cut["end"] >= 14.0  # 12〜14 秒の動きまで
    _validated(result)


def test_the_cut_end_still_respects_the_window_when_the_justifying_motion_is_at_the_end():
    notes = _notes_with({20: 4.0}, [{"peak": "37.5", "score_db": 38.0}])  # 40〜41 秒の動き
    (cut,) = suggest.suggest(notes)["plan"]["cuts"]
    assert cut["end"] <= 41.0


def test_the_low_confidence_cut_does_not_claim_a_rise_in_motion():
    """動きの増加を確かめていないのに、「動きの増加から」と書かない。"""
    notes = _notes_with({}, [{"peak": "20.0", "score_db": 38.0}])  # 動きは変わらない
    result = suggest.suggest(notes)
    assert result["confidence"] == "low"
    reason = result["plan"]["cuts"][0]["reason"]
    assert "動きの増加から" not in reason and "未確認" in reason and "自信が低い" in reason


def test_the_confident_cut_still_explains_the_rise_in_motion():
    reason = suggest.suggest(_notes())["plan"]["cuts"][0]["reason"]
    assert "動きの増加から" in reason and "未確認" not in reason


def test_a_weak_sound_before_the_highlight_is_not_treated_as_aftermath():
    """見せ場の「前」の弱い音は、あと始末ではない。動きが増えていれば、別の見せ場になる。"""
    motion_at = {
        3: 3.0,
        4: 3.0,
        5: 3.5,
        6: 3.5,
    }  # 5.0 秒のあと (6〜10 秒) と、9.5 秒のあと (10〜14 秒)
    peaks = [
        {"peak": "5.0", "score_db": 30.0},
        {"peak": "9.5", "score_db": 40.0},
    ]  # 弱い方が 4.5 秒前
    result = suggest.suggest(_notes_with(motion_at, peaks))
    assert [h["peak"] for h in result["highlights"]] == [5.0, 9.5]
    assert not any("あと始末" in w for w in result["warnings"])


def test_a_weak_sound_right_after_the_highlight_is_still_aftermath():
    motion_at = {9: 3.5, 10: 3.5, 11: 3.5}
    peaks = [{"peak": "19.5", "score_db": 40.0}, {"peak": "23.0", "score_db": 30.0}]
    assert [h["peak"] for h in suggest.suggest(_notes_with(motion_at, peaks))["highlights"]] == [
        19.5
    ]


def test_highlights_dropped_by_the_limit_are_reported():
    motion = [3.0 if i % 4 == 2 else 1.0 for i in range(21)]
    notes = _notes(
        audio_peaks=[{"peak": f"{i * 8 + 1.0}", "score_db": 40.0 - i} for i in range(5)],
        motion_segments=[[i * 2.0, min((i + 1) * 2.0, 41.0), m] for i, m in enumerate(motion)],
    )
    result = suggest.suggest(notes, suggest.Params(max_highlights=2, min_ratio=1.5))
    assert len(result["highlights"]) == 2
    assert any("上限 (2 か所)" in w and "除きました" in w for w in result["warnings"])


def test_trailing_spaces_after_cutting_a_long_text_are_removed():
    text = "あ" * 99 + " " + "い" * 20  # 100 文字で切ると、末尾が空白になる
    (telop,) = suggest.suggest(_notes(speech=_speech((34.2, 34.8, text))))["plan"]["telops"]
    assert telop["text"] == "あ" * 99 and not telop["text"].endswith(" ")
