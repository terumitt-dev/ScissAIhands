"""Claude Code を、道具なしで呼んで、決まった形の JSON を返させる。

動作を確かめた版: Claude Code 2.1.332 (--tools / --permission-prompts / --json-schema など)。
知らないオプションは、Claude Code がエラーにするので、版が変わって使えなくなったときは、
黙って安全でなくなるのではなく、失敗として気づける。

- 道具 (ファイル・実行・ネット) は、すべて無効 (--tools "")。設定・MCP・スキルも読まない。
- 許可を求められる操作は、誰も答えず、拒否になる (--permission-prompts none)。
- 依頼の文章は、標準入力 (権限 0600 の一時ファイル) で渡す (ps に残さない)。
- 空の一時フォルダで動かす (このツールや、利用者のプロジェクトの文書を読ませない)。
- 時間と出力の大きさに上限をつける。上限を超えたら、止める。
- 返ってきた JSON は、信用せず、呼ぶ側が、もう一度検査する。
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import FcpAssistError
from ..procutil import run_limited

ENV_VAR = "FCP_CLAUDE_BIN"
_COMMON = (
    "/opt/homebrew/bin/claude",
    "/usr/local/bin/claude",
    str(Path.home() / ".local/bin/claude"),
)
DEFAULT_TIMEOUT_S = 300.0
MAX_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_PROMPT_CHARS = 200_000
BACKENDS = ("claude",)


@dataclass(frozen=True)
class AiResult:
    data: dict[str, Any]  # スキーマに合う、と AI が返した JSON (未検査)
    cost_usd: float | None
    seconds: float
    backend: str


def find_claude() -> str:
    """claude の実行ファイルのパス。見つからなければ FcpAssistError。"""
    configured = os.environ.get(ENV_VAR)
    if configured:
        path = Path(configured)
        if path.is_absolute() and path.is_file() and os.access(path, os.X_OK):
            return str(path)
        raise FcpAssistError(
            f"{ENV_VAR} で指定された Claude Code が見つからないか、実行できません。",
            hint="フルパスで、実行できるファイルを指定してください (`which claude`)。",
        )
    found = shutil.which("claude")
    if found:
        return found
    for candidate in _COMMON:
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise FcpAssistError(
        "Claude Code (claude コマンド) が見つかりません。",
        hint=f"インストールして、ログインしてください。場所が違うときは {ENV_VAR} に、フルパスを。",
    )


def _child_env() -> dict[str, str]:
    """子に渡す環境変数。このツールの設定 (FCP_*) は、渡さない。"""
    return {k: v for k, v in os.environ.items() if not k.startswith("FCP_")}


def claude_command(binary: str, schema: dict[str, Any], model: str | None) -> list[str]:
    """道具なし・設定なし・許可なしの、構造化出力の呼び出し (依頼は標準入力)。"""
    cmd = [
        binary,
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(schema, ensure_ascii=False),
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--permission-prompts",
        "none",
    ]
    if model:
        cmd += ["--model", model]
    return cmd


def _parse(raw: str) -> tuple[dict[str, Any], float | None]:
    try:
        outer = json.loads(raw)
    except ValueError:
        raise FcpAssistError(
            "Claude Code の返答を読めませんでした。",
            hint="Claude Code にログインできているか、`claude` を直接動かして確認してください。",
        ) from None
    if not isinstance(outer, dict):
        raise FcpAssistError("Claude Code の返答の形が不正です。")
    if outer.get("is_error"):
        reason = str(outer.get("result") or outer.get("subtype") or "不明")[:300]
        raise FcpAssistError(
            f"Claude Code がエラーを返しました: {reason}",
            hint="ログインや利用上限を確認して、もう一度試してください。",
        )
    data = outer.get("structured_output")
    if not isinstance(data, dict):
        try:
            data = json.loads(str(outer.get("result", "")))
        except ValueError:
            data = None
    if not isinstance(data, dict):
        raise FcpAssistError(
            "Claude Code が、決まった形の答えを返しませんでした。", hint="もう一度試してください。"
        )
    cost = outer.get("total_cost_usd")
    is_number = isinstance(cost, (int, float)) and not isinstance(cost, bool)
    return data, (float(cost) if is_number else None)


def run_claude(
    prompt: str,
    schema: dict[str, Any],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    model: str | None = None,
) -> AiResult:
    """prompt を Claude Code に渡して、schema に合う JSON を返してもらう。"""
    if not isinstance(prompt, str) or not prompt.strip():
        raise FcpAssistError("依頼の文章が空です。")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise FcpAssistError(
            f"依頼の文章が長すぎます ({len(prompt)} 文字)。", hint="データを減らしてください。"
        )
    binary = find_claude()
    work = Path(tempfile.mkdtemp(prefix="scissaihands-ai-"))  # 0700
    try:
        stdin_path = work / "prompt.txt"
        stdin_path.write_text(prompt, encoding="utf-8")
        stdin_path.chmod(0o600)
        out_path, err_path = work / "out.json", work / "err.txt"
        started = time.monotonic()
        code = run_limited(
            claude_command(binary, schema, model),
            stdin_path=stdin_path,
            stdout_path=out_path,
            stderr_path=err_path,
            env=_child_env(),
            cwd=work,
            timeout_s=timeout_s,
            max_bytes=MAX_OUTPUT_BYTES,
            label="Claude Code",
        )
        elapsed = time.monotonic() - started
        raw = out_path.read_text(encoding="utf-8", errors="replace")
        if code != 0 and not raw.strip():
            raise FcpAssistError(
                "Claude Code が失敗しました。",
                hint="ログインできているか、利用上限に達していないか確認してください。",
            )
        data, cost = _parse(raw)
        return AiResult(data=data, cost_usd=cost, seconds=round(elapsed, 1), backend="claude")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_structured(backend: str, prompt: str, schema: dict[str, Any], **kwargs: Any) -> AiResult:
    """backend (claude) で、prompt を実行する。まだ対応していない backend は、理由つきで断る。"""
    if backend == "claude":
        return run_claude(prompt, schema, **kwargs)
    if backend == "codex":
        raise FcpAssistError(
            "Codex は、まだ呼べません。",
            hint="いまは claude に対応しています (Codex の CLI に対応するときに、足します)。",
        )
    raise FcpAssistError(
        f"知らない AI です: {backend!r}", hint=f"{', '.join(BACKENDS)} のどれかです。"
    )
