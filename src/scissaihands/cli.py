"""コマンドの入口。`scissaihands <サブコマンド>`。

- `mcp`: MCP サーバを起動する (Claude Code / Codex などから使う)。
- `understand`: 動画を調べて、理解メモを作る。

どの入口も、中身 (service) を呼ぶだけ。読み書きできるフォルダは、MCP のときと同じ
環境変数 (FCP_PROJECTS_DIR / FCP_MEDIA_DIRS) で決まる。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from typing import Any

from . import server, service
from .errors import FcpAssistError

EXIT_ERROR = 1
EXIT_USAGE = 2


def _seconds(text: str, *, allow_zero: bool) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("数字で指定してください。") from None
    low_ok = value >= 0 if allow_zero else value > 0
    if not (low_ok and value <= 86400):  # NaN もここで弾かれる
        raise argparse.ArgumentTypeError("0 以上 86400 以下の秒数で指定してください。")
    return value


def _positive(text: str) -> float:
    return _seconds(text, allow_zero=False)


def _non_negative(text: str) -> float:
    return _seconds(text, allow_zero=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scissaihands",
        description="動画の編集を AI が手伝うツール (下書きの FCPXML を作る)。",
    )
    sub = parser.add_subparsers(dest="command", metavar="<サブコマンド>")

    sub.add_parser("app", help="画面アプリを起動する (uv sync --extra gui が必要)。")

    # mcp の引数 (--http など) は、server 側が解釈する。ここは一覧に出すためだけ。
    sub.add_parser("mcp", help="MCP サーバを起動する (既定は stdio。詳しくは mcp --help)。")

    build = sub.add_parser("build", help="承認したプランを素材に適用して、下書きの FCPXML を作る。")
    build.add_argument("path", help="素材の動画を置いた FCPXML。")
    build.add_argument("plan", help="プラン (.plan.json)。")
    build.add_argument("--templates", nargs="+", default=None, metavar="FCPXML",
                       help="テロップの見た目の元にする、過去の FCPXML。")  # fmt: skip
    build.add_argument("--dry-run", action="store_true", help="適用できるかの確認だけ。")

    suggest = sub.add_parser(
        "suggest", help="理解メモから、見せ場の候補を、ルールで出す (AI なし)。"
    )
    suggest.add_argument("notes", help="理解メモ (.notes.json)。")
    suggest.add_argument("--outro", default=None, help="締めの元にする過去の FCPXML。")
    suggest.add_argument("--name", default=None, help="保存するプランの名前。")
    suggest.add_argument("--no-save", action="store_true", help="プランを保存しない。")

    propose = sub.add_parser("propose", help="理解メモから、AI に編集プランの案を作らせる。")
    propose.add_argument("notes", help="理解メモ (.notes.json)。")
    propose.add_argument("--templates", nargs="+", required=True, metavar="FCPXML",
                         help="テロップの見た目の元にする、過去の FCPXML。")  # fmt: skip
    propose.add_argument("--request", default="", help="AI への依頼 (どんな動画にしたいか)。")
    propose.add_argument("--feedback", default=None, help="前のプランへの修正の依頼。")
    propose.add_argument("--previous", default=None, help="前のプラン (.plan.json)。")
    propose.add_argument("--style", default=None, help="スタイルガイド (.style.json)。")
    propose.add_argument("--outro", default=None, help="締めの元にする過去の FCPXML。")
    propose.add_argument("--backend", default="claude", help="呼ぶ AI (いまは claude)。")
    propose.add_argument("--name", default=None, help="保存するプランの名前。")
    propose.add_argument("--dry-run", action="store_true", help="AI を呼ばず、送る内容だけを出す。")
    propose.add_argument("--yes", action="store_true",
                         help="AI に、内容 (文字と数値) を送ることに同意する。")  # fmt: skip

    habit = sub.add_parser("habits", help="過去の完成版から、編集の事実を数える (癖の学習の材料)。")
    habit.add_argument("paths", nargs="+", help="過去の完成版の FCPXML。")
    habit.add_argument("--name", default=None, help="保存するファイルの名前。")

    verify = sub.add_parser("verify-style-guide", help="保存したスタイルガイドを集計と照合する。")
    verify.add_argument("path", help="保存したスタイルガイド (.style.json)。")
    verify.add_argument("--habits", help="再集計した JSON。省略時はガイドの集計を使う。")

    understand = sub.add_parser("understand", help="動画を調べて、理解メモを作る。")
    understand.add_argument("path", help="動画ファイルのパス。")
    understand.add_argument("--no-speech", action="store_true", help="声の文字起こしをしない。")
    understand.add_argument(
        "--no-save", action="store_true", help="理解メモをファイルに保存しない。"
    )
    understand.add_argument("--start", type=_non_negative, default=None, metavar="秒")
    understand.add_argument("--duration", type=_positive, default=None, metavar="秒")
    return parser


def _run_understand(args: argparse.Namespace) -> dict[str, Any]:
    return service.understand_video_file(
        args.path,
        use_speech=not args.no_speech,
        start_s=args.start,
        duration_s=args.duration,
        save=not args.no_save,
    )


def _run_build(args: argparse.Namespace) -> dict[str, Any]:
    return service.build_from_plan_file(
        args.path, args.plan, template_sources=args.templates, dry_run=args.dry_run
    )


def _run_habits(args: argparse.Namespace) -> dict[str, Any]:
    return service.analyze_habits_files(args.paths, args.name)


def _run_verify_style_guide(args: argparse.Namespace) -> dict[str, Any]:
    return service.verify_style_guide_file(args.path, habits_path=args.habits)


def _run_suggest(args: argparse.Namespace) -> dict[str, Any]:
    return service.suggest_plan_file(
        args.notes, outro_source=args.outro, name=args.name, save=not args.no_save
    )


def _run_propose(args: argparse.Namespace) -> dict[str, Any]:
    if not args.dry_run and not args.yes:
        raise FcpAssistError(
            "AI を呼ぶには、同意が必要です。",
            hint="送る内容は --dry-run で確認できます。送ってよければ --yes を付けてください。",
        )
    return service.propose_plan_file(
        args.notes,
        template_sources=args.templates,
        request=args.request,
        feedback=args.feedback,
        previous_plan=args.previous,
        style_guide=args.style,
        outro_source=args.outro,
        backend=args.backend,
        name=args.name,
        send=not args.dry_run,
    )


COMMANDS: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "propose": _run_propose,
    "suggest": _run_suggest,
    "habits": _run_habits,
    "verify-style-guide": _run_verify_style_guide,
    "understand": _run_understand,
    "build": _run_build,
}


def _run_app() -> int:
    try:
        from .app.window import run
    except ImportError:
        print(
            "画面アプリの部品 (PySide6) が入っていません。"
            "`uv sync --extra gui` で入れてから、もう一度起動してください。",
            file=sys.stderr,
        )
        return EXIT_ERROR
    return run()


def main(argv: list[str] | None = None) -> None:
    given = sys.argv[1:] if argv is None else argv
    if given[:1] == ["mcp"]:
        server.main(given[1:])
        return
    parser = build_parser()
    args = parser.parse_args(given)
    if args.command is None:
        parser.print_help(sys.stderr)
        sys.exit(EXIT_USAGE)
    if args.command == "app":
        sys.exit(_run_app())
    try:
        result = COMMANDS[args.command](args)
    except FcpAssistError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(EXIT_ERROR)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "verify-style-guide" and not result["all_ok"]:
        sys.exit(EXIT_ERROR)


if __name__ == "__main__":
    main()
