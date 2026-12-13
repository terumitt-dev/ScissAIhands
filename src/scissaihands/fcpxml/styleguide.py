"""癖のスタイルガイド: AI が集計から読み取った「主張」を、数字の証拠つきで持ち、機械で照合する。

主張 (claim) は、日本語の文と、集計 (.habits.json) の数字を指す証拠 (evidence) の組。
証拠は、集計の中の場所 (path)・比べ方 (op)・値 (value) で書く。保存のときと、あとから、
集計と照らして、合うか確かめる。合わない主張は、理由つきで返す (捨てずに、AI に直させる)。
数字では決まらない主張 (言い回しなど) は、集計の文面の例を見て、別の AI が確かめる。

スタイルガイドの形:
    {
      "schema_version": 1,
      "habits": "癖.habits.json",          (照合する集計のファイル名)
      "guide": "全体の説明 (日本語)",
      "claims": [
        {"text": "ズームはほとんど使わない",
         "evidence": [{"path": "summary.zoom.share_of_projects", "op": "<=", "value": 0.2}]}
      ]
    }
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..errors import FcpAssistError

SCHEMA_VERSION = 1
MAX_CLAIMS = 60
MAX_EVIDENCE = 6
MAX_TEXT = 300
MAX_GUIDE = 4000
MAX_NAME = 200
_PATH = re.compile(r"[a-z_][a-z0-9_]*(\.[a-z0-9_]+)*")
_OPS = frozenset({"<=", ">=", "==", "between", "approx", "contains"})
_TOP_KEYS = frozenset({"schema_version", "habits", "guide", "claims"})
_CLAIM_KEYS = frozenset({"text", "evidence"})
_EVIDENCE_KEYS = frozenset({"path", "op", "value", "tolerance"})


@dataclass(frozen=True)
class Evidence:
    path: str
    op: str
    value: Any  # 数値 / between は [下限, 上限] / contains は数値
    tolerance: float = 0.0  # approx の許容 (絶対値)


@dataclass(frozen=True)
class Claim:
    text: str
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class StyleGuide:
    habits: str
    guide: str
    claims: tuple[Claim, ...]


def _fail(where: str, problem: str, hint: str) -> FcpAssistError:
    return FcpAssistError(f"スタイルガイドの{where}: {problem}", hint=hint)


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _fail(where, "値が数値ではありません。", "有限の数値にしてください。")
    return float(value)


def _unknown(item: dict[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(item) - allowed)
    if unknown:
        raise _fail(
            where, f"知らない項目があります: {', '.join(unknown)}", "綴りを確認してください。"
        )


def parse_style_guide(data: Any) -> StyleGuide:
    """JSON を読んだ値を検査して、StyleGuide にする。証拠のない主張は、受け付けない。"""
    if not isinstance(data, dict):
        raise _fail(
            "形式", "全体が { ... } ではありません。", "JSON のオブジェクトにしてください。"
        )
    _unknown(data, _TOP_KEYS, "形式")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise _fail(
            "版",
            f"schema_version が {SCHEMA_VERSION} ではありません。",
            "新しく作り直してください。",
        )
    habits = data.get("habits")
    if not isinstance(habits, str) or not 0 < len(habits) <= MAX_NAME:
        raise _fail(
            "habits",
            "照合する集計のファイル名が必要です。",
            "analyze_habits の saved_to を書きます。",
        )
    guide = data.get("guide", "")
    if not isinstance(guide, str) or len(guide) > MAX_GUIDE:
        raise _fail("guide", "不正です。", f"{MAX_GUIDE} 文字以内の文章にしてください。")
    claims_raw = data.get("claims")
    if not isinstance(claims_raw, list) or not claims_raw:
        raise _fail("claims", "主張が 1 件もありません。", "claims に、主張を 1 件以上書きます。")
    if len(claims_raw) > MAX_CLAIMS:
        raise _fail("claims", f"多すぎます ({len(claims_raw)} 件)。", f"{MAX_CLAIMS} 件までです。")
    claims: list[Claim] = []
    for number, raw in enumerate(claims_raw, start=1):
        where = f" 主張 {number} 件目"
        if not isinstance(raw, dict):
            raise _fail(where, "形式が不正です。", "{ ... } の形にしてください。")
        _unknown(raw, _CLAIM_KEYS, where)
        text = raw.get("text")
        if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_TEXT:
            raise _fail(where, "text が不正です。", f"1〜{MAX_TEXT} 文字の文にしてください。")
        evidence_raw = raw.get("evidence")
        if not isinstance(evidence_raw, list) or not evidence_raw:
            raise _fail(where, "証拠がありません。", "主張は、集計の数字で裏づけます (evidence)。")
        if len(evidence_raw) > MAX_EVIDENCE:
            raise _fail(where, "証拠が多すぎます。", f"{MAX_EVIDENCE} 個までです。")
        claims.append(Claim(text.strip(), tuple(_parse_evidence(e, where) for e in evidence_raw)))
    return StyleGuide(habits, guide, tuple(claims))


def _parse_evidence(raw: Any, where: str) -> Evidence:
    if not isinstance(raw, dict):
        raise _fail(where, "証拠の形式が不正です。", '{"path": ..., "op": ..., "value": ...}')
    _unknown(raw, _EVIDENCE_KEYS, where)
    path, op = raw.get("path"), raw.get("op")
    if not isinstance(path, str) or not _PATH.fullmatch(path):
        raise _fail(
            where, f"path が不正です: {path!r}", "summary.zoom.share_of_projects のように書きます。"
        )
    if op not in _OPS:
        raise _fail(
            where, f"op が不正です: {op!r}", f"{', '.join(sorted(_OPS))} のどれかにします。"
        )
    value = raw.get("value")
    if op == "between":
        if not isinstance(value, list) or len(value) != 2:
            raise _fail(where, "between の値が不正です。", "[下限, 上限] の 2 つの数値にします。")
        low, high = _number(value[0], where), _number(value[1], where)
        if low > high:
            raise _fail(
                where, "between の下限が上限より大きいです。", "[下限, 上限] の順にします。"
            )
        value = [low, high]
    else:
        value = _number(value, where)
    tolerance = 0.0
    if op == "approx":
        if "tolerance" not in raw:
            raise _fail(
                where,
                "approx には tolerance が必要です。",
                "許容する差を、数値で書きます (例: 0.05)。",
            )
        tolerance = _number(raw["tolerance"], where)
        if tolerance < 0:
            raise _fail(where, "tolerance が負です。", "0 以上にします。")
    elif "tolerance" in raw:
        raise _fail(
            where, "tolerance は approx のときだけ使えます。", "approx にするか、削ります。"
        )
    return Evidence(path, op, value, tolerance)


def _lookup(data: Any, path: str) -> Any:
    """集計の中の、path (summary.zoom.share_of_projects) の値。無ければ KeyError。"""
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise KeyError(path)
    return current


def _exact(value: Any) -> Fraction:
    """数値を、10 進数として、厳密な分数にする (0.4 - 0.3 が 0.1 を超える誤差を避ける)。"""
    return Fraction(str(value))


def _check(evidence: Evidence, actual: Any) -> tuple[bool, str]:
    """証拠 1 つを、実際の値と照らす。(合うか, 実際の値の説明)。"""
    if evidence.op == "contains":
        # 一覧の中に、その値がある。[[50.0, 3], ...] のような、(値, 回数) の一覧も読む
        if not isinstance(actual, list):
            return False, f"一覧ではありません ({actual!r})"
        firsts = [row[0] if isinstance(row, list) and row else row for row in actual]
        shown = f"{firsts[:6]}"
        return (
            any(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and _exact(v) == _exact(evidence.value)
                for v in firsts
            ),
            shown,
        )
    if (
        isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or not math.isfinite(actual)
    ):
        return False, f"数値ではありません ({actual!r})"
    shown = f"{actual:g}"
    number = _exact(actual)
    if evidence.op == "between":
        low, high = (_exact(v) for v in evidence.value)
        return low <= number <= high, shown
    target = _exact(evidence.value)
    if evidence.op == "<=":
        return number <= target, shown
    if evidence.op == ">=":
        return number >= target, shown
    if evidence.op == "==":
        return number == target, shown
    return abs(number - target) <= _exact(evidence.tolerance), shown  # approx


def _expected(evidence: Evidence) -> str:
    if evidence.op == "between":
        return f"{evidence.value[0]:g} 以上 {evidence.value[1]:g} 以下"
    if evidence.op == "approx":
        return f"{evidence.value:g} ± {evidence.tolerance:g}"
    return f"{evidence.op} {evidence.value:g}"


def verify(guide: StyleGuide, habits: dict[str, Any]) -> list[dict[str, Any]]:
    """各主張を、集計と照らす。主張ごとの結果 (ok・理由) を、順に返す。"""
    results: list[dict[str, Any]] = []
    for number, claim in enumerate(guide.claims, start=1):
        problems: list[str] = []
        for evidence in claim.evidence:
            try:
                actual = _lookup(habits, evidence.path)
            except KeyError:
                problems.append(f"{evidence.path}: 集計にありません")
                continue
            ok, shown = _check(evidence, actual)
            if not ok:
                problems.append(f"{evidence.path}: 実際は {shown} (主張は {_expected(evidence)})")
        results.append(
            {"claim": number, "text": claim.text, "ok": not problems, "problems": problems}
        )
    return results
