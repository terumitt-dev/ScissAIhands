"""癖のスタイルガイド: 主張を、数字の証拠つきで保存し、集計と機械で照合する。"""

from __future__ import annotations

import json

import pytest

from scissaihands import cli, service
from scissaihands import server as srv
from scissaihands.errors import FcpAssistError
from scissaihands.fcpxml import styleguide

RAW = "sample_raw.fcpxml"
PLAN = {
    "schema_version": 1,
    "cuts": [{"start": 10, "end": 20}],
    "slowmo": [{"start": 12, "end": 13, "speed": 50}],
    "telops": [
        {"time": 15, "text": "ナイス！👍", "duration": 1.5, "template": 1},
        {"time": 16, "text": "もう一丁", "duration": 2, "template": 1},
    ],
    "intro": {"text": "2024/10/10", "duration": 3},
    "outro": {"source": "sample_outro.fcpxml"},
}


@pytest.fixture
def habits_file(projects_dir) -> str:
    """プランの値が分かっている下書きを集計して、その集計のファイル名を返す。"""
    (projects_dir / "p.json").write_text(json.dumps(PLAN), encoding="utf-8")
    draft = service.build_from_plan_file(
        RAW, "p.json", template_sources=["sample_bumper.fcpxml", "sample_titles.fcpxml"]
    )["output"]
    return service.analyze_habits_files([draft], "集計")["saved_to"]


def _guide(habits: str, claims: list[dict]) -> dict:
    return {"schema_version": 1, "habits": habits, "guide": "試しのガイド", "claims": claims}


def _claim(text: str, *evidence: dict) -> dict:
    return {"text": text, "evidence": list(evidence)}


def _ev(path: str, op: str, value, **extra) -> dict:
    return {"path": path, "op": op, "value": value, **extra}


GOOD = [
    _claim("ズームは使わない", _ev("summary.zoom.share_of_projects", "<=", 0.0)),
    _claim("スローは 50% を使う", _ev("summary.slowmo.speed_percent", "contains", 50)),
    _claim("テロップは 2 件", _ev("summary.telops.seconds.count", "==", 2)),
    _claim("絵文字は半分", _ev("summary.telops.emoji_share", "approx", 0.5, tolerance=0.05)),
    _claim("導入がある", _ev("summary.opening.share_of_projects", ">=", 1.0)),
    _claim(
        "テロップは 1〜3 秒",
        _ev("summary.telops.seconds.median", "between", [1.0, 3.0]),
    ),
]


# --- 検査 ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        [],
        {},
        {"schema_version": 2, "habits": "a", "claims": []},
        {"schema_version": 1, "claims": [_claim("a", _ev("summary.x", "<=", 1))]},  # habits なし
        {"schema_version": 1, "habits": "", "claims": [_claim("a", _ev("summary.x", "<=", 1))]},
        {"schema_version": 1, "habits": "a", "claims": []},
        {"schema_version": 1, "habits": "a", "claims": "x"},
        {"schema_version": 1, "habits": "a", "claims": [_claim("a")]},  # 証拠なし
        {"schema_version": 1, "habits": "a", "claims": [{"text": "a"}]},
        {"schema_version": 1, "habits": "a", "claims": [_claim("", _ev("summary.x", "<=", 1))]},
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("x" * 400, _ev("summary.x", "<=", 1))],
        },
        {"schema_version": 1, "habits": "a", "claims": [1]},
        {
            "schema_version": 1,
            "habits": "a",
            "guide": "x" * 5000,
            "claims": [_claim("a", _ev("a.b", "<=", 1))],
        },
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("a", _ev("a.b", "<=", 1))],
            "oops": 1,
        },
        {"schema_version": 1, "habits": "a", "claims": [_claim("a", _ev("A.b", "<=", 1))]},
        {"schema_version": 1, "habits": "a", "claims": [_claim("a", _ev("a b", "<=", 1))]},
        {"schema_version": 1, "habits": "a", "claims": [_claim("a", _ev("../x", "<=", 1))]},
        {"schema_version": 1, "habits": "a", "claims": [_claim("a", _ev("a.b", "!=", 1))]},
        {"schema_version": 1, "habits": "a", "claims": [_claim("a", _ev("a.b", "<=", "1"))]},
        {"schema_version": 1, "habits": "a", "claims": [_claim("a", _ev("a.b", "<=", True))]},
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("a", _ev("a.b", "<=", float("nan")))],
        },
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("a", _ev("a.b", "between", [3, 1]))],
        },
        {"schema_version": 1, "habits": "a", "claims": [_claim("a", _ev("a.b", "between", [1]))]},
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("a", _ev("a.b", "<=", 1, tolerance=1))],
        },
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("a", _ev("a.b", "approx", 1, tolerance=-1))],
        },
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("a", {"path": "a.b", "op": "<=", "value": 1, "x": 1})],
        },
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("a", *[_ev("a.b", "<=", 1)] * (styleguide.MAX_EVIDENCE + 1))],
        },
        {
            "schema_version": 1,
            "habits": "a",
            "claims": [_claim("a", _ev("a.b", "<=", 1))] * (styleguide.MAX_CLAIMS + 1),
        },
    ],
)
def test_invalid_style_guides_are_refused(data):
    with pytest.raises(FcpAssistError):
        styleguide.parse_style_guide(data)


def test_a_claim_without_evidence_is_refused_with_the_reason():
    with pytest.raises(FcpAssistError, match="証拠がありません"):
        styleguide.parse_style_guide(
            {
                "schema_version": 1,
                "habits": "a",
                "claims": [{"text": "ズームは使わない", "evidence": []}],
            }
        )


# --- 照合 ---------------------------------------------------------------------------------


def test_every_operation_passes_against_the_real_numbers(projects_dir, habits_file):
    result = service.save_style_guide_file(_guide(habits_file, GOOD), "ガイド")
    assert result["all_ok"] is True and result["claims"] == len(GOOD) and result["failed"] == 0
    assert all(r["ok"] and r["problems"] == [] for r in result["results"])


@pytest.mark.parametrize(
    ("evidence", "word"),
    [
        (_ev("summary.zoom.share_of_projects", ">=", 0.5), "実際は 0"),
        (_ev("summary.telops.seconds.count", "==", 5), "実際は 2"),
        (_ev("summary.slowmo.speed_percent", "contains", 30), "[50.0]"),
        (_ev("summary.telops.emoji_share", "approx", 0.9, tolerance=0.1), "実際は 0.5"),
        (_ev("summary.telops.seconds.median", "between", [5.0, 9.0]), "5 以上 9 以下"),
        (
            _ev("summary.telops.seconds.median", "between", [0.1, 1.0]),
            "0.1 以上 1 以下",
        ),  # 上限の外
        (_ev("summary.nothing.here", "<=", 1), "集計にありません"),
        (_ev("summary.telops.effects", "<=", 1), "数値ではありません"),
        (_ev("summary.telops.emoji_share", "contains", 1), "一覧ではありません"),
    ],
)
def test_wrong_claims_are_reported_with_the_actual_value(projects_dir, habits_file, evidence, word):
    result = service.save_style_guide_file(_guide(habits_file, [_claim("間違い", evidence)]))
    assert result["all_ok"] is False and result["failed"] == 1
    (problem,) = result["results"][0]["problems"]
    assert word in problem


def test_one_wrong_evidence_fails_the_whole_claim(projects_dir, habits_file):
    claim = _claim(
        "二つの証拠",
        _ev("summary.telops.seconds.count", "==", 2),
        _ev("summary.zoom.share_of_projects", ">=", 0.5),
    )
    result = service.save_style_guide_file(_guide(habits_file, [claim]))
    assert result["results"][0]["ok"] is False and len(result["results"][0]["problems"]) == 1


def test_paths_can_index_into_lists(projects_dir, habits_file):
    claim = _claim("最初のスロー", _ev("summary.slowmo.speed_percent.0.0", "==", 50))
    assert service.save_style_guide_file(_guide(habits_file, [claim]))["all_ok"] is True
    bad = _claim("範囲外", _ev("summary.slowmo.speed_percent.9.0", "==", 50))
    assert service.save_style_guide_file(_guide(habits_file, [bad]))["all_ok"] is False


# --- 保存と読み直し ----------------------------------------------------------------------------


def test_saving_never_overwrites_and_verifying_reads_it_back(projects_dir, habits_file):
    first = service.save_style_guide_file(_guide(habits_file, GOOD), "ガイド")
    second = service.save_style_guide_file(_guide(habits_file, GOOD), "ガイド")
    assert first["saved_to"] == "ガイド.style.json" and second["saved_to"] == "ガイド.style-2.json"
    checked = service.verify_style_guide_file(first["saved_to"])
    assert checked["all_ok"] is True and checked["guide"] == "試しのガイド"
    assert checked["habits"] == habits_file


def test_a_guide_that_no_longer_matches_the_numbers_is_caught_on_verify(projects_dir, habits_file):
    saved = service.save_style_guide_file(_guide(habits_file, GOOD), "ガイド")["saved_to"]
    data = json.loads((projects_dir / habits_file).read_text(encoding="utf-8"))
    data["summary"]["zoom"]["share_of_projects"] = 0.9  # 集計が変わった (過去の編集が増えた、など)
    (projects_dir / habits_file).write_text(json.dumps(data), encoding="utf-8")
    checked = service.verify_style_guide_file(saved)
    assert checked["all_ok"] is False and checked["results"][0]["ok"] is False


def test_recheck_uses_a_new_report_without_rewriting_the_guide(projects_dir, habits_file, capsys):
    saved = service.save_style_guide_file(_guide(habits_file, GOOD), "ガイド")["saved_to"]
    original_guide = (projects_dir / saved).read_bytes()
    updated = service.analyze_habits_files([RAW], "集計")["saved_to"]
    assert updated == "集計.habits-2.json"

    cli.main(["verify-style-guide", saved])
    assert json.loads(capsys.readouterr().out)["all_ok"] is True
    with pytest.raises(SystemExit) as exc:
        cli.main(["verify-style-guide", saved, "--habits", str(projects_dir / updated)])
    assert exc.value.code == cli.EXIT_ERROR
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert captured.err == ""
    assert result["habits"] == updated and result["all_ok"] is False
    assert result == srv.verify_style_guide(saved, habits_path=updated)
    assert (projects_dir / saved).read_bytes() == original_guide


def test_recheck_rejects_an_override_outside_the_workspace(projects_dir, habits_file):
    saved = service.save_style_guide_file(_guide(habits_file, GOOD))["saved_to"]
    (projects_dir.parent / "outside.habits.json").write_bytes(
        (projects_dir / habits_file).read_bytes()
    )
    with pytest.raises(FcpAssistError, match="許可フォルダ"):
        service.verify_style_guide_file(saved, habits_path="../outside.habits.json")


def test_a_claim_without_evidence_is_not_saved_at_all(projects_dir, habits_file):
    before = sorted(p.name for p in projects_dir.iterdir())
    with pytest.raises(FcpAssistError):
        service.save_style_guide_file(_guide(habits_file, [{"text": "根拠なし", "evidence": []}]))
    assert sorted(p.name for p in projects_dir.iterdir()) == before


@pytest.mark.parametrize(
    "habits", ["none.habits.json", "../x.json", "/etc/hosts", "a\x00b", "x.txt"]
)
def test_the_habits_file_must_be_a_real_json_inside_the_folder(projects_dir, habits):
    (projects_dir / "x.txt").write_text("{}")
    before = sorted(p.name for p in projects_dir.iterdir())
    with pytest.raises(FcpAssistError):
        service.save_style_guide_file(_guide(habits, GOOD))
    assert sorted(p.name for p in projects_dir.iterdir()) == before


def test_broken_or_huge_habits_files_are_refused(projects_dir, monkeypatch):
    (projects_dir / "bad.json").write_text("not json")
    (projects_dir / "nan.json").write_text('{"summary": {"a": NaN}}')
    (projects_dir / "list.json").write_text("[]")
    for name in ("bad.json", "nan.json", "list.json"):
        with pytest.raises(FcpAssistError):
            service.save_style_guide_file(_guide(name, [_claim("a", _ev("summary.a", "<=", 1))]))
    monkeypatch.setattr(service, "MAX_JSON_BYTES", 5)
    with pytest.raises(FcpAssistError, match="大きすぎ"):
        service.save_style_guide_file(_guide("bad.json", [_claim("a", _ev("summary.a", "<=", 1))]))


@pytest.mark.parametrize("name", ["../x", "a/b", ".hidden", "", "   "])
def test_style_guide_names_cannot_escape_the_folder(projects_dir, habits_file, name):
    saved = service.save_style_guide_file(_guide(habits_file, GOOD), name)["saved_to"]
    assert "/" not in saved and not saved.startswith(".") and (projects_dir / saved).exists()


def test_verify_refuses_files_that_are_not_style_guides(projects_dir, habits_file):
    for name in (habits_file, "nothing.json", "../x.json"):
        with pytest.raises(FcpAssistError):
            service.verify_style_guide_file(name)


def test_the_tools_work_and_report_errors_with_the_reason(projects_dir, habits_file):
    saved = srv.save_style_guide(_guide(habits_file, GOOD), "ツール")
    assert saved["all_ok"] is True and srv.verify_style_guide(saved["saved_to"])["all_ok"] is True
    with pytest.raises(Exception) as exc:
        srv.save_style_guide(_guide(habits_file, [{"text": "a", "evidence": []}]))
    assert "対処" in str(exc.value)


def test_saved_files_contain_no_absolute_paths(projects_dir, habits_file):
    saved = service.save_style_guide_file(_guide(habits_file, GOOD), "ガイド")
    assert str(projects_dir) not in json.dumps(saved, ensure_ascii=False)
    assert str(projects_dir) not in (projects_dir / saved["saved_to"]).read_text(encoding="utf-8")


# --- レビュー指摘: 小数の境目で、丸め誤差のために不合格にしない ---------------------------------


@pytest.mark.parametrize(
    ("op", "value", "extra", "actual"),
    [
        ("approx", 0.3, {"tolerance": 0.1}, 0.4),  # 0.4 - 0.3 は、浮動小数点では 0.1 を超える
        ("approx", 0.3, {"tolerance": 0.1}, 0.2),
        ("approx", 0.7, {"tolerance": 0.2}, 0.9),
        ("approx", 0.05, {"tolerance": 0.01}, 0.06),
        ("<=", 0.3, {}, 0.3),
        (">=", 0.7, {}, 0.7),
        ("==", 0.35, {}, 0.35),
        ("between", [0.1, 0.3], {}, 0.3),
        ("between", [0.1, 0.3], {}, 0.1),
    ],
)
def test_values_on_the_edge_of_a_decimal_range_pass(op, value, extra, actual):
    evidence = styleguide.Evidence("a", op, value, extra.get("tolerance", 0.0))
    assert styleguide._check(evidence, actual)[0] is True  # noqa: SLF001


@pytest.mark.parametrize(
    ("op", "value", "extra", "actual"),
    [
        ("approx", 0.3, {"tolerance": 0.1}, 0.41),
        ("<=", 0.3, {}, 0.31),
        ("between", [0.1, 0.3], {}, 0.31),
    ],
)
def test_values_just_outside_a_decimal_range_still_fail(op, value, extra, actual):
    evidence = styleguide.Evidence("a", op, value, extra.get("tolerance", 0.0))
    assert styleguide._check(evidence, actual)[0] is False  # noqa: SLF001


def test_contains_compares_decimals_exactly_too():
    evidence = styleguide.Evidence("a", "contains", 0.1)
    assert styleguide._check(evidence, [[0.1, 3], [0.5, 1]])[0] is True  # noqa: SLF001
    assert styleguide._check(evidence, [[0.2, 3]])[0] is False  # noqa: SLF001


def test_a_boundary_claim_passes_end_to_end(projects_dir, habits_file):
    """集計の、使う動画の割合 (小数 2 桁) が、許容の境目でも、不合格にならない。"""
    data = json.loads((projects_dir / habits_file).read_text(encoding="utf-8"))
    data["summary"]["zoom"]["share_of_projects"] = 0.4
    (projects_dir / habits_file).write_text(json.dumps(data), encoding="utf-8")
    claim = _claim(
        "ズームは 3 割くらい", _ev("summary.zoom.share_of_projects", "approx", 0.3, tolerance=0.1)
    )
    assert service.save_style_guide_file(_guide(habits_file, [claim]))["all_ok"] is True
