"""編集プラン (粗編集 → スロー → テロップ) の検査と、時刻の換算。"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET  # noqa: S405
from fractions import Fraction
from pathlib import Path

import pytest

from scissaihands import service
from scissaihands.errors import FcpAssistError
from scissaihands.fcpxml import plan as plans
from scissaihands.fcpxml.timecode import parse_time

RAW = "sample_raw.fcpxml"  # 60 秒の 1 本のクリップ (30fps)
TEMPLATES = ["sample_titles.fcpxml"]


def _root(path: Path) -> ET.Element:
    return ET.parse(path).getroot()  # noqa: S314 (テストの自作ファイル)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spine(root: ET.Element) -> list[ET.Element]:
    return [c for c in root.find(".//spine") if c.tag != "transition"]  # type: ignore[union-attr]


def source_at(root: ET.Element, t: Fraction, origin: Fraction = Fraction(0)) -> Fraction:
    """できあがりの t 秒に映っている、元の動画の秒。スローは timeMap から換算する (独立の確認)。

    origin は、素材の開始タイムコード (素材の時間は、動画の秒 + origin)。
    """
    t += parse_time(root.find(".//sequence").get("tcStart", "0s"))  # type: ignore[union-attr]
    for clip in _spine(root):
        offset = parse_time(clip.get("offset", "0s"))
        duration = parse_time(clip.get("duration", "0s"))
        if offset <= t < offset + duration:
            local = parse_time(clip.get("start", "0s")) + (t - offset)
            if clip.find("timeMap") is None:
                return local - origin
            first, last = clip.find("timeMap").findall("timept")  # type: ignore[union-attr]
            ratio = parse_time(last.get("value")) / parse_time(last.get("time"))
            return local * ratio - origin
    raise AssertionError(f"{t} 秒にクリップがありません")


def _write_plan(projects_dir: Path, data: dict, name: str = "p.json") -> str:
    (projects_dir / name).write_text(json.dumps(data), encoding="utf-8")
    return name


def _build(projects_dir, data, **kw):
    return service.build_from_plan_file(RAW, _write_plan(projects_dir, data), **kw)


BASE = {"schema_version": 1}


# --- 検査 ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        [],
        {"schema_version": 2},
        {},
        {"schema_version": 1, "extra": 1},
        {"schema_version": 1, "title": ""},
        {"schema_version": 1, "clip_index": -1},
        {"schema_version": 1, "clip_index": True},
        {"schema_version": 1, "cuts": {}},
        {"schema_version": 1, "cuts": [1]},
        {"schema_version": 1, "cuts": [{"start": 1}]},
        {"schema_version": 1, "cuts": [{"start": 5, "end": 5}]},
        {"schema_version": 1, "cuts": [{"start": -1, "end": 5}]},
        {"schema_version": 1, "cuts": [{"start": 1, "end": 100000}]},
        {"schema_version": 1, "cuts": [{"start": True, "end": 5}]},
        {"schema_version": 1, "cuts": [{"start": 1, "end": float("nan")}]},
        {"schema_version": 1, "cuts": [{"start": 1, "end": float("inf")}]},
        {"schema_version": 1, "cuts": [{"start": 1, "end": 5, "oops": 1}]},
        {"schema_version": 1, "cuts": [{"start": 1, "end": 5, "reason": "x" * 500}]},
        {"schema_version": 1, "slowmo": [{"start": 1, "end": 2, "speed": 150}]},
        {"schema_version": 1, "slowmo": [{"start": 1, "end": 2, "speed": "1e1"}]},
        {"schema_version": 1, "telops": [{"time": 1}]},
        {"schema_version": 1, "telops": [{"time": 1, "text": ""}]},
        {"schema_version": 1, "telops": [{"time": 1, "text": "a", "duration": 0}]},
        {"schema_version": 1, "telops": [{"time": 1, "text": "a", "template": -1}]},
        {"schema_version": 1, "telops": [{"time": 1, "text": "a\x00"}]},
        {"schema_version": 1, "cuts": [{"start": 1, "end": 2}] * (plans.MAX_CUTS + 1)},
    ],
)
def test_invalid_plans_are_refused(data):
    with pytest.raises(FcpAssistError):
        plans.parse_plan(data)


def test_a_valid_plan_is_parsed_with_a_default_speed_of_50_percent():
    parsed = plans.parse_plan(
        {
            **BASE,
            "cuts": [{"start": 10, "end": "18.5", "reason": "打球音"}],
            "slowmo": [{"start": 12.3, "end": 13.1}],
            "telops": [{"time": 12.5, "text": "ナイス！", "duration": 1.2}],
        }
    )
    assert parsed.cuts[0].end == Fraction(37, 2)
    assert parsed.slowmo[0].speed == Fraction(1, 2)
    assert parsed.telops[0].duration == Fraction(6, 5)


def test_description_lists_every_step_in_japanese():
    parsed = plans.parse_plan(
        {
            **BASE,
            "cuts": [{"start": 10, "end": 20, "reason": "打球音"}],
            "slowmo": [{"start": 12, "end": 13, "speed": 25, "reason": "芯に当たった"}],
            "telops": [{"time": 12.5, "text": "ナイス"}],
        }
    )
    text = "\n".join(plans.describe(parsed))
    for word in ("粗編集", "打球音", "スロー", "25%", "芯に当たった", "テロップ", "「ナイス」"):
        assert word in text


# --- 実行 ---------------------------------------------------------------------------------


def test_cuts_only_keeps_exactly_the_ranges(projects_dir):
    original = _sha(projects_dir / RAW)
    data = {**BASE, "title": "下書き", "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}]}
    result = _build(projects_dir, data)
    out = projects_dir / result["output"]
    root = _root(out)
    assert _sha(projects_dir / RAW) == original  # 元は変えない
    assert result["project"] == "下書き"
    assert root.find(".//project").get("name") == "下書き"  # type: ignore[union-attr]
    assert parse_time(root.find(".//sequence").get("duration")) == 20  # type: ignore[union-attr]
    assert source_at(root, Fraction(0)) == 10  # できあがりの先頭は、元の 10 秒
    assert source_at(root, Fraction(10)) == 30  # 2 つ目の範囲は、できあがりの 10 秒から
    assert source_at(root, Fraction(19)) == 39


def test_overlapping_cuts_are_merged(projects_dir):
    data = {**BASE, "cuts": [{"start": 10, "end": 20}, {"start": 15, "end": 25}]}
    root = _root(projects_dir / _build(projects_dir, data)["output"])
    assert parse_time(root.find(".//sequence").get("duration")) == 15  # type: ignore[union-attr]


def _title_times(root: ET.Element) -> list[tuple[str, Fraction]]:
    """付いたテロップの (文字, できあがりでの開始秒)。親クリップの時間から、全体の時間に直す。"""
    out = []
    tc_start = parse_time(root.find(".//sequence").get("tcStart", "0s"))  # type: ignore[union-attr]
    for clip in _spine(root):
        for title in clip.iter("title"):
            text = "".join(t.text or "" for t in title.iter("text-style"))
            local = parse_time(title.get("offset", "0s"))
            at = parse_time(clip.get("offset", "0s")) + (
                local - parse_time(clip.get("start", "0s"))
            )
            out.append((text, at - tc_start))  # タイムコードの開始からの秒にする
    return out


FULL = {
    **BASE,
    "title": "通し",
    "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}],
    "slowmo": [{"start": 12, "end": 13, "speed": 50}],
    "telops": [
        {"time": 35, "text": "後ろの範囲", "duration": 1},
        {"time": 12.5, "text": "スローの中", "duration": 1},
        {"time": 11, "text": "スローの前", "duration": 1},
    ],
}


def test_full_plan_places_every_telop_on_the_frame_it_was_planned_for(projects_dir):
    """粗編集とスローで時間が動いても、テロップは、指定した元の動画の秒の場面に付く。"""
    result = _build(projects_dir, FULL, template_sources=TEMPLATES)
    root = _root(projects_dir / result["output"])
    assert parse_time(root.find(".//sequence").get("duration")) == 21  # 10 + 10 + スローで 1 秒増
    placed = dict(_title_times(root))
    assert len(placed) == 3
    for text, planned in (("後ろの範囲", 35), ("スローの中", Fraction(25, 2)), ("スローの前", 11)):
        assert source_at(root, placed[text]) == planned, text


def test_slowmo_in_the_full_plan_covers_the_planned_source_range(projects_dir):
    root = _root(projects_dir / _build(projects_dir, FULL, template_sources=TEMPLATES)["output"])
    slow = next(c for c in _spine(root) if c.find("timeMap") is not None)
    start = parse_time(slow.get("offset"))
    assert source_at(root, start) == 12
    assert source_at(root, start + parse_time(slow.get("duration")) - Fraction(1, 30)) < 13
    assert parse_time(slow.get("duration")) == 2  # 1 秒 → 50% で 2 秒


def test_plan_without_cuts_keeps_everything_and_still_maps_times(projects_dir):
    data = {
        **BASE,
        "slowmo": [{"start": 5, "end": 6, "speed": 50}],
        "telops": [{"time": 20, "text": "全体の中", "duration": 1}],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert parse_time(root.find(".//sequence").get("duration")) == 61
    ((_, at),) = _title_times(root)
    assert source_at(root, at) == 20


@pytest.mark.parametrize(
    ("data", "word"),
    [
        (
            {"cuts": [{"start": 10, "end": 20}], "telops": [{"time": 25, "text": "a"}]},
            "残す範囲の外",
        ),
        (
            {"cuts": [{"start": 10, "end": 20}], "slowmo": [{"start": 21, "end": 22}]},
            "残す範囲の外",
        ),
        (
            {
                "cuts": [{"start": 10, "end": 20}, {"start": 20.5, "end": 30}],
                "slowmo": [{"start": 19.8, "end": 20.7}],
            },
            "またいで",
        ),
        ({"telops": [{"time": 61, "text": "a"}]}, "範囲の外"),
        ({"clip_index": 5, "cuts": [{"start": 1, "end": 2}]}, "clip_index"),
    ],
)
def test_plans_that_cannot_be_applied_are_refused_without_writing(projects_dir, data, word):
    plan_file = _write_plan(projects_dir, {**BASE, **data})
    before = sorted(p.name for p in projects_dir.iterdir())  # プランのファイルは、あってよい
    with pytest.raises(FcpAssistError, match=word):
        service.build_from_plan_file(RAW, plan_file, template_sources=TEMPLATES)
    assert sorted(p.name for p in projects_dir.iterdir()) == before


def test_dry_run_checks_but_writes_nothing(projects_dir):
    result = _build(projects_dir, FULL, template_sources=TEMPLATES, dry_run=True)
    assert "output" not in result and result["applied"] == {
        "cuts": 2,
        "slowmo": 1,
        "zoom": 0,
        "telops": 3,
        "intro": 0,
        "outro": 0,
    }
    assert not list(projects_dir.glob("*.draft*.fcpxml"))


def test_dry_run_still_refuses_bad_plans(projects_dir):
    data = {**BASE, "telops": [{"time": 61, "text": "a"}]}
    with pytest.raises(FcpAssistError):
        _build(projects_dir, data, template_sources=TEMPLATES, dry_run=True)


def test_the_result_is_valid_fcpxml(projects_dir, dtd_validator):
    out = projects_dir / _build(projects_dir, FULL, template_sources=TEMPLATES)["output"]
    dtd_validator(out, "1.15")


def test_outputs_are_never_overwritten(projects_dir):
    first = _build(projects_dir, FULL, template_sources=TEMPLATES)["output"]
    second = _build(projects_dir, FULL, template_sources=TEMPLATES)["output"]
    assert first != second and (projects_dir / first).exists() and (projects_dir / second).exists()


def test_telops_need_templates(projects_dir):
    data = {**BASE, "telops": [{"time": 5, "text": "a"}]}
    with pytest.raises(FcpAssistError, match="テンプレート"):
        _build(projects_dir, data)  # sample_raw にはタイトルが無い


# --- プランの保存 ----------------------------------------------------------------------------


def test_save_plan_validates_then_writes_a_new_file(projects_dir):
    saved = service.save_plan_file({**BASE, "cuts": [{"start": 1, "end": 2}]}, "試合 12/12")
    assert saved["plan"] == "試合_12_12.plan.json"
    assert any("粗編集" in line for line in saved["description"])
    again = service.save_plan_file({**BASE, "cuts": [{"start": 1, "end": 2}]}, "試合 12/12")
    assert again["plan"] == "試合_12_12.plan-2.json"
    assert json.loads((projects_dir / saved["plan"]).read_text(encoding="utf-8"))["cuts"]


def test_save_plan_refuses_broken_plans_and_leaves_nothing(projects_dir):
    before = sorted(p.name for p in projects_dir.iterdir())
    with pytest.raises(FcpAssistError):
        service.save_plan_file({"schema_version": 1, "cuts": [{"start": 5, "end": 1}]})
    assert sorted(p.name for p in projects_dir.iterdir()) == before


@pytest.mark.parametrize("name", ["../x", "a/b", ".hidden", "", "   "])
def test_plan_names_cannot_escape_the_folder(projects_dir, name):
    saved = service.save_plan_file(BASE, name)
    assert "/" not in saved["plan"] and not saved["plan"].startswith(".")
    assert (projects_dir / saved["plan"]).parent == projects_dir


def test_build_refuses_non_plan_files(projects_dir):
    (projects_dir / "x.txt").write_text("{}")
    (projects_dir / "bad.json").write_text("not json")
    (projects_dir / "nan.json").write_text(
        '{"schema_version": 1, "cuts": [{"start": NaN, "end": 5}]}'
    )
    for name in ("x.txt", "bad.json", "nan.json", "../p.json"):
        with pytest.raises(FcpAssistError):
            service.build_from_plan_file(RAW, name)


# --- 開始タイムコードがある素材 / 50% 以外の速度 -----------------------------------------------

TC = "sample_raw_tc.fcpxml"  # 素材は 3600 秒から。クリップは素材の 20 秒目から 50 秒分を使う
TC_ORIGIN = Fraction(3600)
TC_FIRST = Fraction(20)  # クリップの先頭が、動画の何秒目か


def _build_tc(projects_dir, data, **kw):
    return service.build_from_plan_file(TC, _write_plan(projects_dir, data, "tc.json"), **kw)


def test_start_timecode_is_accounted_for(projects_dir):
    """素材が 3600 秒から始まり、途中から使っていても、動画の秒でプランを書ける。"""
    data = {
        **BASE,
        "cuts": [{"start": 30, "end": 40}, {"start": 50, "end": 60}],
        "telops": [
            {"time": 55, "text": "後ろ", "duration": 1},
            {"time": 32.5, "text": "前", "duration": 1},
        ],
    }
    root = _root(projects_dir / _build_tc(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert source_at(root, Fraction(0), TC_ORIGIN) == 30
    assert source_at(root, Fraction(10), TC_ORIGIN) == 50
    placed = dict(_title_times(root))
    assert source_at(root, placed["後ろ"], TC_ORIGIN) == 55
    assert source_at(root, placed["前"], TC_ORIGIN) == Fraction(65, 2)


def test_slowmo_on_an_asset_with_a_start_timecode_is_refused_clearly(projects_dir):
    """スローは、素材の開始時間が 0 以外だと未対応 (これまでの制限)。壊れたものを作らない。"""
    plan_file = _write_plan(projects_dir, {**BASE, "slowmo": [{"start": 32, "end": 33}]}, "tc.json")
    before = sorted(p.name for p in projects_dir.iterdir())
    with pytest.raises(FcpAssistError, match="開始時間が 0"):
        service.build_from_plan_file(TC, plan_file)
    assert sorted(p.name for p in projects_dir.iterdir()) == before


def test_range_outside_the_used_part_of_the_clip_is_refused(projects_dir):
    data = {**BASE, "cuts": [{"start": 5, "end": 10}]}  # クリップは、動画の 20 秒目から
    with pytest.raises(FcpAssistError):
        _build_tc(projects_dir, data, template_sources=TEMPLATES)


@pytest.mark.parametrize("speed", [50, 25, 60, 75, 20])
def test_telops_stay_on_target_for_other_speeds(projects_dir, speed):
    """速度に合わせた丸め (フレーム数の調整) があっても、後ろのテロップがずれない。"""
    data = {
        **BASE,
        "slowmo": [{"start": 10, "end": 12, "speed": speed}],
        "telops": [
            {"time": 30, "text": "後ろ", "duration": 1},
            {"time": 5, "text": "前", "duration": 1},
        ],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    placed = dict(_title_times(root))
    assert source_at(root, placed["後ろ"]) == 30
    assert source_at(root, placed["前"]) == 5


# --- レビュー指摘: 範囲の終わり / 件数 / プロジェクト名 / 指数表記 ----------------------------


def test_telop_exactly_at_the_end_of_a_kept_range_is_refused(projects_dir):
    """残す範囲の終わりの時刻は、その範囲の場面ではない (黙って次の範囲の場面に付けない)。"""
    data = {
        **BASE,
        "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}],
        "telops": [{"time": 20, "text": "a", "duration": 1}],
    }
    plan_file = _write_plan(projects_dir, data)
    with pytest.raises(FcpAssistError, match="残す範囲の外"):
        service.build_from_plan_file(RAW, plan_file, template_sources=TEMPLATES)
    assert not list(projects_dir.glob("*.draft*.fcpxml"))


def test_telop_just_before_the_end_is_accepted_and_at_the_start_too(projects_dir):
    data = {
        **BASE,
        "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}],
        "telops": [
            {"time": 10, "text": "先頭", "duration": 1},
            {"time": 19.9, "text": "終わりの手前", "duration": 0.5},
            {"time": 30, "text": "2つ目の先頭", "duration": 1},
        ],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    placed = dict(_title_times(root))
    assert source_at(root, placed["先頭"]) == 10
    assert source_at(root, placed["2つ目の先頭"]) == 30
    assert abs(float(source_at(root, placed["終わりの手前"])) - 19.9) < 0.04


def test_slowmo_may_end_exactly_at_the_end_of_a_kept_range(projects_dir):
    data = {
        **BASE,
        "cuts": [{"start": 10, "end": 20}, {"start": 30, "end": 40}],
        "slowmo": [{"start": 19, "end": 20, "speed": 50}],
        "telops": [{"time": 35, "text": "後ろ", "duration": 1}],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    assert source_at(root, dict(_title_times(root))["後ろ"]) == 35


def test_slowmo_starting_at_the_end_of_a_range_is_refused(projects_dir):
    data = {**BASE, "cuts": [{"start": 10, "end": 20}], "slowmo": [{"start": 20, "end": 21}]}
    plan_file = _write_plan(projects_dir, data)
    with pytest.raises(FcpAssistError, match="残す範囲の外"):
        service.build_from_plan_file(RAW, plan_file)


def test_more_telops_than_one_call_allows_are_still_built(projects_dir):
    count = 230  # titles.MAX_TITLES_PER_CALL (100) を超える
    data = {
        **BASE,
        "telops": [
            {"time": i * 0.25, "text": f"t{i}", "duration": 0.2, "template": 1}
            for i in range(count)
        ],
    }
    root = _root(projects_dir / _build(projects_dir, data, template_sources=TEMPLATES)["output"])
    placed = _title_times(root)
    assert len(placed) == count
    for text, at in placed[:: count // 10]:
        # フレーム境界に合わせるので、1 フレーム (1/30 秒) 未満のずれは出る
        assert abs(source_at(root, at) - Fraction(int(text[1:]), 4)) < Fraction(1, 30)


def test_title_is_applied_even_without_cuts(projects_dir):
    data = {**BASE, "title": "名前だけ", "slowmo": [{"start": 5, "end": 6}]}
    result = _build(projects_dir, data)
    root = _root(projects_dir / result["output"])
    assert result["project"] == "名前だけ"
    assert root.find(".//project").get("name") == "名前だけ"  # type: ignore[union-attr]


@pytest.mark.parametrize("value", [1e-05, 1e20, "1e1", "0x10", " ", "1,5"])
def test_odd_number_forms_are_refused_with_a_clear_error(value):
    with pytest.raises(FcpAssistError):
        plans.parse_plan({**BASE, "cuts": [{"start": value, "end": 100}]})


_Z = {"x": 0.5, "y": 0.5, "scale": 1.5}


@pytest.mark.parametrize(
    "extra",
    [
        # 接するカットをまたぐスロー・ズーム (作成側は接するカットを 1 つにまとめる)
        {
            "cuts": [{"start": 0, "end": 10}, {"start": 10, "end": 20}],
            "slowmo": [{"start": 9, "end": 11}],
            "zoom": [{"start": 12, "end": 20, "to": _Z}],
        },
        # 終わりがカットの終わりと同じ / 少しはみ出す
        {"cuts": [{"start": 10, "end": 20}], "slowmo": [{"start": 18, "end": 20}]},
        {"cuts": [{"start": 10, "end": 20}], "slowmo": [{"start": 18, "end": 20.1}]},
        # 同じ種類どうしが接する / 重なる
        {"slowmo": [{"start": 1, "end": 3}, {"start": 3, "end": 5}]},
        {"slowmo": [{"start": 1, "end": 3.1}, {"start": 3, "end": 5}]},
        {"zoom": [{"start": 6, "end": 8, "to": _Z}, {"start": 8, "end": 9, "to": _Z}]},
        {"zoom": [{"start": 6, "end": 8, "to": _Z}, {"start": 7.9, "end": 9, "to": _Z}]},
        # カットがないときの、動画の終わりの手前 / ちょうど終わりのテロップ (動画は 60 秒)
        {"telops": [{"time": 59.9, "text": "a"}]},
        {"telops": [{"time": 60, "text": "a"}]},
        # 動画 (60 秒) の終わりを超えるスロー・ズーム、動画の終わりを超えるカット
        {"slowmo": [{"start": 58, "end": 60}]},
        {"slowmo": [{"start": 59, "end": 61}]},
        {"zoom": [{"start": 59, "end": 61, "to": _Z}]},
        {"cuts": [{"start": 50, "end": 70}], "slowmo": [{"start": 58, "end": 60}]},
        {"cuts": [{"start": 50, "end": 70}], "slowmo": [{"start": 59, "end": 61}]},
        {"cuts": [{"start": 60, "end": 70}]},
        {"cuts": [{"start": 70, "end": 80}], "slowmo": [{"start": 1, "end": 2}]},
        {"cuts": [{"start": 0, "end": 10}, {"start": 60, "end": 70}]},
        {"cuts": [{"start": 59.9, "end": 70}], "telops": [{"time": 59.9, "text": "a"}]},
    ],
)
def test_plan_screen_approves_exactly_what_can_be_built(projects_dir, extra):
    """プラン画面 (PlanState) の承認の判定が、実際の作成の成否と一致する。"""
    from scissaihands.app.plan_state import PlanState

    data = {**BASE, **extra}
    approvable = PlanState(data, 60).problems() == []
    try:
        _build(projects_dir, data, template_sources=TEMPLATES, dry_run=True)
        built = True
    except FcpAssistError:
        built = False
    assert approvable == built
