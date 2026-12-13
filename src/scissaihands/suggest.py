"""見せ場の候補を、ルールで出す (AI を使わない、決まった手順の下書き)。

理解メモ (音のピーク・動き・声の文字) から、編集プランの候補を作る。人や AI が、これを土台に直す。

考え方 (空振りの 1 球の動画で確かめたこと):
  強い音だけでは、見せ場と言えない (見送りの 1 球でも、ミットの音は強い)。
  **強い音のあとに、動きが増える**ことを、見せ場の目印にする。

手順:
  1. 強い音のピークごとに、そのあとの動きが、普段 (動きの中央値) の何倍かを調べる。
  2. 倍率が足りるものを、見せ場にする。1 つもなければ、最も有望な 1 つを、自信が低いと明記して出す。
  3. 見せ場ごとに、「少し前から、動きが収まるまで」(上限つき) を残す。途中では切らない。
  4. 音のピークの瞬間に、スロー (標準の 50%) を付ける。ズームは入れない (ルールでは決められない)。
  5. 残す範囲の中の、声の文字があれば、テロップの案にする。

判定は、動画を見ていない。結果は「要確認」で、画像で確かめてから使う。
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any

from .errors import FcpAssistError
from .fcpxml import titles

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MIN_TELOP_S = 0.4  # 残す範囲の終わりに近すぎて、これより短くなるテロップは、入れない
_ONLY_MARKS = re.compile(r"[\s\W_。、．，.!！?？…ー〜~]*")
MAX_REASON = 200


@dataclass(frozen=True)
class Params:
    min_db: float = 20.0  # このくらい強い音だけを、見せ場の候補にする
    ignore_start_s: float = 0.5  # 録画の開始直後の音 (開始の衝撃など) は、除く
    min_ratio: float = 1.35  # 音のあとの動きが、普段の何倍以上か
    sustain_ratio: float = 1.2  # この倍率以上の動きが続く間は、「まだ動いている」
    look_after_s: float = 4.0  # 動きの増え方を調べる、音のあとの長さ
    lead_s: float = 2.5  # 音の何秒前から残すか (投球などの前触れ)
    after_s: float = 5.0  # 音のあと、最大で何秒残すか
    min_after_s: float = 2.0  # 音のあと、最低でも何秒残すか
    merge_gap_s: float = 1.5  # この間隔以内の範囲は、1 つにまとめる
    cooldown_s: float = 6.0  # 見せ場のこの間隔以内の、弱い音は、別の見せ場にしない (あと始末の動き)
    max_highlights: int = 4
    slow_before_s: float = 0.4  # 音の何秒前から、スローにするか
    slow_after_s: float = 0.6
    slow_speed: float = 50.0  # 標準
    telop_template: int = 1
    max_telops: int = 6


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _window(notes: dict[str, Any]) -> tuple[float, float]:
    analyzed = notes.get("analyzed")
    if not isinstance(analyzed, dict):
        raise FcpAssistError(
            "理解メモに、調べた範囲 (analyzed) がありません。",
            hint="understand_video で、理解メモを作り直してください。",
        )
    start, length = _float(analyzed.get("start", 0)), _float(analyzed.get("seconds"))
    if start is None or length is None or length <= 0:
        raise FcpAssistError(
            "理解メモの、調べた範囲が不正です。", hint="understand_video で、作り直してください。"
        )
    return start, start + length


def _segments(notes: dict[str, Any]) -> list[tuple[float, float, float]]:
    """動きの区間 (開始, 終わり, 動き)。全区間が無い古いメモは、上位の区間だけ。"""
    raw = notes.get("motion_segments")
    full = raw is not None
    if not full:
        raw = [[m.get("start"), m.get("end"), m.get("motion")] for m in notes.get("motion_top", [])]
    out = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            a, b, m = (_float(x) for x in item)
            if a is not None and b is not None and m is not None and b > a:
                out.append((a, b, m))
    return sorted(out)


def _peaks(
    notes: dict[str, Any], params: Params, window: tuple[float, float]
) -> list[tuple[float, float]]:
    peaks = []
    for item in notes.get("audio_peaks", []):
        if not isinstance(item, dict):
            continue
        time, db = _float(item.get("peak")), _float(item.get("score_db"))
        if time is None or db is None or db < params.min_db:
            continue
        if time < window[0] + params.ignore_start_s or time > window[1]:
            continue
        peaks.append((time, db))
    return peaks


def _motion_after(
    segments: list[tuple[float, float, float]], time: float, length: float
) -> tuple[float, float] | None:
    """音のあと (time から length 秒) の区間の、動きの最大と、その区間の終わり。無ければ None。

    音をまたぐ区間は、音の前の動き (投球や構え) を含むので、使わない (音の「あと」だけを見る)。
    終わりは、見せ場の根拠にした動きを、カットに残すために使う。
    """
    inside = [(m, b) for a, b, m in segments if a >= time - 0.01 and a < time + length]
    return max(inside) if inside else None


def _end_of_motion(
    segments: list[tuple[float, float, float]],
    time: float,
    threshold: float,
    params: Params,
    window_end: float,
) -> float:
    """time のあと、動きが threshold 以上で続く間の、終わり。上限と下限つき。"""
    end = time
    for a, b, m in segments:
        if b <= time:
            continue
        if a < time:  # 音のピークをまたぐ区間は、ピークの前の動きも含むので、判断に使わない
            end = b
            continue
        if a - end > 1.0:  # 動きの途切れ
            break
        if m >= threshold:
            end = b
        else:
            break
    end = min(max(end, time + params.min_after_s), time + params.after_s)
    return min(end, window_end)


def _merge(ranges: list[list[float]], gap: float) -> list[list[float]]:
    merged: list[list[float]] = []
    for start, end in sorted(ranges):
        if merged and start - merged[-1][1] <= gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _clean_text(text: str) -> str:
    """テロップの文字にする。制御文字を取り除き、テロップの上限の長さで切る。"""
    return _CONTROL.sub("", text).strip()[: titles.MAX_TEXT_LENGTH].strip()


def suggest(
    notes: dict[str, Any], params: Params | None = None, *, title: str = "見せ場の候補 (自動)"
) -> dict[str, Any]:
    """理解メモから、プランの候補を作る。{"plan": ..., "highlights": [...], "warnings": [...]}。"""
    params = params or Params()
    window = _window(notes)
    segments = _segments(notes)
    motions = [m for _, _, m in segments]
    baseline = statistics.median(motions) if motions else None
    full = notes.get("motion_segments") is not None
    warnings: list[str] = [
        "動画を見ていない、数値だけの判定です。画像で確かめてから使ってください。"
    ]
    motion_known = True
    if not full:
        # 上位の区間だけでは、「普段の動き」を測れない (基準が高く出すぎる)。倍率の判定は使わない
        baseline = None
        motion_known = False
        warnings.append(
            "動きの全区間が無い古い理解メモです。動きの判定を使わず、音のピークだけで選びました "
            "(自信が低い)。understand_video で作り直すと、判定が確かになります。"
        )
    elif baseline is None or baseline <= 0:
        baseline = None
        motion_known = False
        warnings.append("動きのデータがないため、音のピークだけで判定しています (自信が低い)。")

    scored: list[dict[str, Any]] = []
    for time, db in _peaks(notes, params, window):
        found = _motion_after(segments, time, params.look_after_s)
        ratio = (found[0] / baseline) if (found is not None and baseline) else None
        scored.append(
            {
                "peak": time,
                "strength_db": db,
                "motion_ratio": ratio,
                "motion_until": found[1] if found is not None else None,
            }
        )
    qualified = [
        h for h in scored if h["motion_ratio"] is not None and h["motion_ratio"] >= params.min_ratio
    ]
    # 動きの倍率は、合否の基準。順位は、音の強さで決める (あと始末の大きな動きが、上に来ないように)
    qualified.sort(key=lambda h: h["strength_db"], reverse=True)
    chosen: list[dict[str, Any]] = []
    suppressed = 0
    over_limit = 0
    # 強いものから。すでに選んだ見せ場の、すぐあとの弱い音は、あと始末とみなす
    for candidate in qualified:
        if any(0 <= candidate["peak"] - c["peak"] <= params.cooldown_s for c in chosen):
            suppressed += 1  # 見せ場の、すぐあとの音
        elif len(chosen) < params.max_highlights:
            chosen.append(candidate)
        else:
            over_limit += 1
    if suppressed:
        warnings.append(
            f"見せ場のすぐあとの、弱い音 {suppressed} 件は、あと始末の動きとして除きました。"
        )
    if over_limit:
        warnings.append(
            f"見せ場の候補が上限 ({params.max_highlights} か所) を超えたため、"
            f"音の弱い {over_limit} か所を除きました。"
        )
    confidence = "medium"
    if not chosen and scored:
        # 動きが増えたものが無い: 最も強い音を 1 つだけ、自信が低いと明記して出す
        chosen = [max(scored, key=lambda h: h["strength_db"])]
        confidence = "low"
        if motion_known:  # 動きが分かっていて、増えた場面が無かったときだけ、この理由を出す
            warnings.append(
                "音のあとに動きが増えた場面がありません。"
                "最も強い音を、仮に選びました (自信が低い)。"
            )
    if not chosen:
        raise FcpAssistError(
            "見せ場の候補を作れませんでした (強い音のピークがありません)。",
            hint="しきい値を下げるか、動画の中身を見て、手でプランを作ってください。",
        )
    chosen.sort(key=lambda h: h["peak"])

    ranges: list[list[float]] = []
    for h in chosen:
        threshold = (baseline or 0) * params.sustain_ratio
        end = _end_of_motion(segments, h["peak"], threshold, params, window[1])
        if h["motion_ratio"] is not None and h["motion_until"] is not None:
            # 見せ場にした根拠の動きが、カットの外に出ないようにする (音の直後が静かな場合)
            end = min(max(end, h["motion_until"]), window[1])
        start = max(window[0], h["peak"] - params.lead_s)
        h["window"] = [round(start, 2), round(end, 2)]
        ranges.append([start, end])
    cuts = _merge(ranges, params.merge_gap_s)

    if confidence == "low":  # 動きの増加を確かめていないのに、「増加から」とは書かない
        cut_reason = "最も強い音だけから (動きの増加は未確認・自信が低い)。要確認"
    else:
        cut_reason = (
            f"強い音と、そのあとの動きの増加から。要確認 ({len(chosen)} か所の見せ場の候補)"
        )
    plan_cuts = [
        {"start": round(a, 2), "end": round(b, 2), "reason": cut_reason[:MAX_REASON]}
        for a, b in cuts
    ]
    slowmo = []
    for h in chosen:
        a = max(h["peak"] - params.slow_before_s, window[0])
        b = min(h["peak"] + params.slow_after_s, window[1])
        if any(c[0] <= a and b <= c[1] for c in cuts) and b > a:
            ratio = h["motion_ratio"]
            why = f"音のピーク {h['peak']:.1f} 秒 (強さ {h['strength_db']:.1f}dB)"
            if ratio is not None:
                why += f"、あとの動きは普段の {ratio:.1f} 倍"
            slowmo.append(
                {
                    "start": round(a, 2),
                    "end": round(b, 2),
                    "speed": params.slow_speed,
                    "reason": why[:MAX_REASON],
                }
            )

    telops: list[dict[str, Any]] = []
    speech = notes.get("speech", {})
    last_end = -1.0
    for seg in speech.get("segments", []) if isinstance(speech, dict) else []:
        if len(telops) >= params.max_telops or not isinstance(seg, dict):
            continue
        start, end = _float(seg.get("start")), _float(seg.get("end"))
        text = _clean_text(str(seg.get("text", "")))
        if start is None or end is None or len(text) < 2 or not _ONLY_MARKS.sub("", text):
            continue
        cut = next(((a, b) for a, b in cuts if a <= start <= b), None)
        if cut is None:
            continue
        # 表示の終わりは、残す範囲の終わりまで。前のテロップと重ならないように、飛ばす
        shown = min(min(max(end - start + 0.6, 0.8), 2.5), cut[1] - start)
        if shown < MIN_TELOP_S or start < last_end:
            continue
        last_end = start + shown
        telops.append(
            {
                "time": round(start, 2),
                "text": text,
                "duration": round(shown, 2),
                "template": params.telop_template,
                "reason": f"声の文字 (聞き取り結果。聞き間違いの可能性)。案: 「{text[:40]}」",
            }
        )
    if not telops:
        warnings.append("使える声の文字がありません。テロップは、入れていません。")

    plan: dict[str, Any] = {
        "schema_version": 1,
        "title": title,
        "cuts": plan_cuts,
        "slowmo": slowmo,
        "zoom": [],  # ズームは、入れる理由をルールでは決められないので、入れない
        "telops": telops,
    }
    return {
        "plan": plan,
        "highlights": [
            {
                "peak": round(h["peak"], 2),
                "strength_db": round(h["strength_db"], 1),
                "motion_ratio": None if h["motion_ratio"] is None else round(h["motion_ratio"], 2),
                "window": h["window"],
            }
            for h in chosen
        ],
        "confidence": confidence,
        "warnings": warnings,
        "params": {k: getattr(params, k) for k in params.__dataclass_fields__},
    }
