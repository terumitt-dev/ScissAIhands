"""画面に依存しない、アプリの判断 (ドロップされたファイルの仕分けと、作業フォルダ)。

画面を出さずにテストできるよう、Qt は import しない。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import security
from ..errors import FcpAssistError

KIND_FCPXML = "fcpxml"
KIND_VIDEO = "video"
KIND_UNSUPPORTED = "unsupported"
PAST = "past"  # 過去の編集 (癖の学習に使う)
SOURCE = "source"  # 素材の動画 (これから編集する)


@dataclass(frozen=True)
class Dropped:
    """ドロップされた 1 つのファイルの判定結果。"""

    path: Path
    kind: str
    reason: str = ""  # 受け付けなかった理由 (利用者に見せる)

    @property
    def accepted(self) -> bool:
        return self.kind != KIND_UNSUPPORTED


def validate_workspace(folder: Path) -> Path:
    """利用者が選んだ保存先を検査して、実体のパスを返す。無ければ (選ばれた場所に) 作る。

    結果の書き込み先になるので、ルートやホームフォルダそのものは選べない。
    """
    try:
        target = folder.expanduser().resolve()
    except (OSError, RuntimeError):
        raise FcpAssistError("保存先のパスを解決できませんでした。") from None
    if target.parent == target or target == Path.home().resolve():
        raise FcpAssistError(
            "この場所は保存先にできません。",
            hint="ルートやホームフォルダではなく、専用のフォルダを選んでください。",
        )
    try:
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError:
        raise FcpAssistError(
            "保存先のフォルダを作れませんでした。",
            hint="別の場所を選ぶか、書き込み権限を確認してください。",
        ) from None
    if not target.is_dir() or not os.access(target, os.W_OK | os.X_OK):
        raise FcpAssistError(
            "保存先に書き込めません。", hint="書き込める別のフォルダを選んでください。"
        )
    return target


def apply_workspace(folder: Path) -> Path:
    """保存先を検査して、このプロセスの許可フォルダ (FCP_PROJECTS_DIR) にする。"""
    target = validate_workspace(folder)
    os.environ[security.ENV_VAR] = str(target)
    return target


def resolve_workspace(saved: str | None) -> Path | None:
    """起動時の保存先を決める。環境変数 > 前回選んだ場所。どちらも無い (使えない) なら None。

    None のときは、画面が利用者に選んでもらう。黙って既定のフォルダを作ることはしない。
    """
    configured = os.environ.get(security.ENV_VAR)
    for candidate in (configured, saved):
        if candidate:
            try:
                return apply_workspace(Path(candidate))
            except FcpAssistError:
                continue
    return None


def classify(path: Path) -> Dropped:
    """ドロップされたものが、FCPXML か動画か、受け付けないものかを判定する。

    シンボリックリンクは、リンクの名前ではなく、指している実体で判定する
    (許可を付けるのも実体なので、判定と許可を食い違わせない)。
    """
    shown = path  # 画面に出すのは、ドロップされた名前のまま
    try:
        path = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return Dropped(shown, KIND_UNSUPPORTED, "ファイルが見つかりません。")
    suffix = path.suffix.lower()
    if path.is_dir():
        if suffix == security.BUNDLE_SUFFIX:
            return Dropped(shown, KIND_FCPXML)
        return Dropped(
            shown, KIND_UNSUPPORTED, "フォルダは受け付けません。ファイルを選んでください。"
        )
    if suffix == ".fcpxml":
        return Dropped(shown, KIND_FCPXML)
    if suffix in security.ALLOWED_MEDIA_SUFFIXES:
        return Dropped(shown, KIND_VIDEO)
    return Dropped(shown, KIND_UNSUPPORTED, f"対応していない形式です ({suffix or '拡張子なし'})。")


def accept(paths: list[Path], role: str) -> list[Dropped]:
    """ドロップされたファイルを仕分けて、受け付けたものだけを読み取り許可にする。

    role が PAST なら FCPXML だけ、SOURCE なら動画だけを受け付ける。
    """
    wanted = KIND_FCPXML if role == PAST else KIND_VIDEO
    results: list[Dropped] = []
    for path in paths:
        item = classify(path)
        if item.accepted and item.kind != wanted:
            label = "FCPXML" if wanted == KIND_FCPXML else "動画"
            item = Dropped(path, KIND_UNSUPPORTED, f"ここには {label} を入れてください。")
        if item.accepted:
            try:
                security.grant_file(str(path))
            except FcpAssistError as exc:
                item = Dropped(path, KIND_UNSUPPORTED, str(exc))
        results.append(item)
    return results


def _fmt(value: float | int | None, unit: str = "") -> str:
    return "—" if value is None else f"{value:g}{unit}"


def _pct(share: float) -> str:
    return f"{share * 100:.0f}%"


def _usage(rows: list[list[Any]], limit: int = 3, unit: str = "") -> str:
    """よく使うものを、回数つきで並べる。数値の名前 (速度など) は、単位を付けて読みやすくする。"""

    def name_of(name: Any) -> str:
        return f"{name:g}{unit}" if isinstance(name, (int, float)) else str(name)

    return "、".join(f"{name_of(name)} ({count})" for name, count in rows[:limit]) or "なし"


def summarize_habits(result: dict[str, Any]) -> str:
    """癖の集計 (analyze_habits の結果) を、人が読める文章にする。解釈はしない (数字を並べる)。"""
    s = result["summary"]
    cuts, slow, zoom, telops = s["cuts"], s["slowmo"], s["zoom"], s["telops"]
    opening, closing = s["opening"], s["closing"]
    cut_median = _fmt(cuts["length_seconds"].get("median"), " 秒")
    telop_seconds = _fmt(telops["seconds"].get("median"), " 秒")
    telop_chars = _fmt(telops["chars"].get("median"))
    lines = [
        f"過去の編集 {s['projects']} 本 (合計 {s['total_minutes']:g} 分) の、事実を数えました。",
        "",
        f"カット: 1 分に {cuts['per_minute']:g} 回、長さの中央値 {cut_median}",
        f"スロー: {_pct(slow['share_of_projects'])} の動画で使用、"
        f"1 分に {slow['per_minute']:g} 回、速度 {_usage(slow['speed_percent'], unit='%')}",
        f"ズーム: {_pct(zoom['share_of_projects'])} の動画で使用、1 分に {zoom['per_minute']:g} 回",
        f"テロップ: 1 分に {telops['per_minute']:g} 件、長さの中央値 {telop_seconds}、"
        f"文字数の中央値 {telop_chars}、絵文字 {_pct(telops['emoji_share'])}",
        f"  よく使う見た目: {_usage(telops['effects'])}",
        f"導入: {_pct(opening['share_of_projects'])} の動画で使用、"
        f"見た目 {_usage(opening['effects'])}",
        f"締め: {_pct(closing['share_of_projects'])} の動画で使用",
    ]
    if s["projects"] < 5:
        lines += ["", f"※ まだ {s['projects']} 本です。5 本以上あると、傾向が安定します。"]
    lines += [f"数えられなかったもの: {reason}" for reason in result.get("skipped", [])]
    lines += [
        "",
        f"集計を保存しました: {result['saved_to']}",
        "次は、AI (Claude Code) に、この集計から癖をスタイルガイドにまとめてもらいます。",
    ]
    return "\n".join(lines)
