"""外部のコマンドを、安全に動かす部品。時間と出力の大きさに上限をつけ、子や孫もまとめて止める。

- シェルを通さず、引数は配列で渡す。標準入力は、指定したファイル (無ければ空)。
- 標準出力・標準エラーは、一時ファイルに書かせ、実行中も、大きさを見張る (終わってから確かめない)。
- 期限や大きさの上限を超えたら、プロセスグループごと終了させる。
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess  # noqa: S404
import time
from pathlib import Path

from .errors import FcpAssistError

POLL_S = 0.2


def run_limited(
    cmd: list[str],
    *,
    stdin_path: Path | None,
    stdout_path: Path,
    stderr_path: Path,
    env: dict[str, str],
    cwd: Path,
    timeout_s: float,
    max_bytes: int,
    label: str,
) -> int:
    """cmd を実行して、終了コードを返す。上限を超えたら、止めて FcpAssistError。"""
    stdin = stdin_path.open("rb") if stdin_path is not None else None
    try:
        with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
            try:
                proc = subprocess.Popen(  # noqa: S603
                    cmd,
                    stdin=stdin if stdin is not None else subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    env=env,
                    cwd=cwd,
                    start_new_session=True,  # 子や孫も、まとめて止められるように
                )
            except OSError:
                raise FcpAssistError(
                    f"{label}を起動できませんでした。",
                    hint="インストールされているか、実行できる場所にあるか確認してください。",
                ) from None
            deadline = time.monotonic() + timeout_s
            try:
                while True:
                    try:
                        code: int | None = proc.wait(timeout=POLL_S)
                    except subprocess.TimeoutExpired:
                        code = None
                    # 終了した直後にも確かめる (見張りの間に、書き終えて終わった場合も、上限の対象)
                    if (
                        stdout_path.stat().st_size > max_bytes
                        or stderr_path.stat().st_size > max_bytes
                    ):
                        raise FcpAssistError(
                            f"{label}の出力が大きすぎます。",
                            hint="依頼の内容を小さくしてください。",
                        )
                    if code is not None:
                        return code
                    if time.monotonic() >= deadline:
                        raise FcpAssistError(
                            f"{label}が時間切れになりました (約 {timeout_s:g} 秒)。",
                            hint="もう一度試すか、依頼の内容を小さくしてください。",
                        )
            finally:
                stop_group(proc)
    finally:
        if stdin is not None:
            stdin.close()


def stop_group(proc: subprocess.Popen[bytes]) -> None:
    """プロセスと、そこから起きた子・孫を、まとめて終了させる。"""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
