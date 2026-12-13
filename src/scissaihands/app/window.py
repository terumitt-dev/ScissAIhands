"""メインの画面。ドラッグ＆ドロップで、過去の編集と素材の動画を受け取る。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .. import service
from ..errors import FcpAssistError
from . import logic, theme

TITLE = "ScissAIhands"
SETTING_WORKSPACE = "workspace"


class Store:
    """アプリの設定の保存先 (OS の標準の場所)。テストでは、同じ形の偽物に差し替える。"""

    def __init__(self) -> None:
        self._settings = QSettings("terumitt-dev", "ScissAIhands")

    def get(self, key: str) -> str | None:
        value = self._settings.value(key)
        return str(value) if value else None

    def set(self, key: str, value: str) -> None:
        self._settings.setValue(key, value)


class _Signals(QObject):
    done = Signal(object, object)  # (ジョブ, 結果)
    failed = Signal(object, str)  # (ジョブ, メッセージ)


class _Job(QRunnable):
    """時間のかかる処理を、画面を止めずに別のスレッドで動かす。素材を調べる処理。"""

    kind = "understand"

    def __init__(self, path: Path, *, use_speech: bool) -> None:
        super().__init__()
        self.setAutoDelete(False)  # 完了の通知が届くまで、画面側が持っておく
        self.path = path
        self.use_speech = use_speech
        self.signals = _Signals()

    def work(self) -> dict[str, Any]:
        return service.understand_video_file(str(self.path), use_speech=self.use_speech)

    def run(self) -> None:
        try:
            result = self.work()
        except FcpAssistError as exc:
            self.signals.failed.emit(self, str(exc))
        except Exception:  # 画面が固まらないように。詳細 (パスなど) は見せない
            self.signals.failed.emit(self, "予期しないエラーが起きました。もう一度試してください。")
        else:
            self.signals.done.emit(self, result)


class _HabitsJob(_Job):
    """過去の編集から、癖の事実を数える処理 (ドロップされたファイルを、読み取りだけで開く)。"""

    kind = "habits"

    def __init__(self, paths: list[Path]) -> None:
        super().__init__(paths[0], use_speech=False)
        self.paths = list(paths)

    def work(self) -> dict[str, Any]:
        # ドロップのあとに、消えたり移されたりしたものは、飛ばして続ける
        present = [p for p in self.paths if p.exists()]
        gone = [p.name for p in self.paths if not p.exists()]
        if not present:
            raise FcpAssistError(
                "ドロップした過去の編集が、見つかりません。",
                hint="ファイルが移動・削除されていないか確認して、もう一度ドロップしてください。",
            )
        result = service.analyze_habits_files([str(p) for p in present], "癖")
        result["skipped"] = [*result["skipped"], *(f"{name}: 見つかりません" for name in gone)]
        return result


class DropZone(QFrame):
    """ファイルをドロップして受け取る枠。受け取ったパスを `dropped` で知らせる。"""

    dropped = Signal(list)

    def __init__(self, heading: str, hint: str) -> None:
        super().__init__()
        self.setObjectName("dropzone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(190)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        title = QLabel(heading)
        title.setObjectName("heading")
        note = QLabel(hint)
        note.setObjectName("hint")
        note.setWordWrap(True)
        self.files = QListWidget()
        self.files.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        layout.addWidget(title)
        layout.addWidget(note)
        layout.addWidget(self.files, 1)

    def _set_hover(self, on: bool) -> None:
        self.setProperty("hover", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802 (Qt の名前)
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_hover(True)

    def dragLeaveEvent(self, event: Any) -> None:  # noqa: N802
        self._set_hover(False)

    def dropEvent(self, event: Any) -> None:  # noqa: N802
        self._set_hover(False)
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.dropped.emit(paths)

    def show_result(self, items: list[logic.Dropped], *, replace: bool = False) -> None:
        if replace:
            self.files.clear()
        for item in items:
            mark = "✓" if item.accepted else "×"
            text = f"{mark}  {item.path.name}" + (f"   — {item.reason}" if item.reason else "")
            self.files.addItem(text)


class MainWindow(QMainWindow):
    def __init__(self, workspace: Path | None, store: Any = None) -> None:
        super().__init__()
        self.workspace: Path | None = workspace
        self.store = store
        self.source: Path | None = None
        self.past_files: list[Path] = []  # 癖の学習に使う、過去の編集 (ドロップされたもの)
        self._past_real: set[Path] = set()  # 上のものの、実体のパス (同じファイルを重ねない)
        self._job: _Job | None = None  # 実行中の解析 (1 つだけ)
        self.setWindowTitle(TITLE)
        self.resize(980, 720)
        self.pool = QThreadPool.globalInstance()

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(32, 28, 32, 24)
        layout.setSpacing(theme.SPACING)

        title = QLabel(TITLE)
        title.setObjectName("title")
        subtitle = QLabel("動画の編集を AI が手伝います。ファイルをドロップして始めます。")
        subtitle.setObjectName("subtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        zones = QHBoxLayout()
        zones.setSpacing(theme.SPACING)
        self.past = DropZone(
            "過去の編集", "FCP から書き出した FCPXML (.fcpxml / .fcpxmld) を入れます。"
        )
        self.video = DropZone(
            "素材の動画", "これから編集する動画を入れます。動画は書き換えません。"
        )
        zones.addWidget(self.past)
        zones.addWidget(self.video)
        layout.addLayout(zones)

        actions = QHBoxLayout()
        self.run = QPushButton("素材を調べる")
        self.run.setObjectName("primary")
        self.run.setEnabled(False)
        self.learn = QPushButton("癖を学習する")
        self.learn.setEnabled(False)
        self.clear_past = QPushButton("過去の編集を空にする")
        self.clear_past.setEnabled(False)
        self.open_folder = QPushButton("保存先を開く")
        self.change_folder = QPushButton("保存先を変更…")
        actions.addWidget(self.run)
        actions.addWidget(self.learn)
        actions.addWidget(self.clear_past)
        actions.addWidget(self.open_folder)
        actions.addWidget(self.change_folder)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.result = QTextEdit()
        self.result.setReadOnly(True)
        self.result.setPlaceholderText("調べた結果が、ここに出ます。")
        layout.addWidget(self.result, 1)

        self.status = QLabel()
        self.status.setObjectName("muted")
        layout.addWidget(self.status)

        self.past.dropped.connect(lambda paths: self._accept(self.past, paths, logic.PAST))
        self.video.dropped.connect(lambda paths: self._accept(self.video, paths, logic.SOURCE))
        self.run.clicked.connect(self._start)
        self.learn.clicked.connect(self._start_learning)
        self.clear_past.clicked.connect(self._clear_past)
        self.open_folder.clicked.connect(self._open_workspace)
        self.change_folder.clicked.connect(self.choose_workspace)
        self._refresh()

    def _refresh(self) -> None:
        """保存先と、調べるボタンの状態を、いまの状況に合わせる。"""
        if self.workspace is None:
            self.status.setText("保存先が決まっていません。「保存先を変更…」で選んでください。")
        else:
            self.status.setText(f"保存先: {self.workspace}")
        busy = self._job is not None
        self.open_folder.setEnabled(self.workspace is not None)
        # 解析中は、保存先の変更も、次の解析も受け付けない (途中で許可フォルダが変わらないように)
        self.change_folder.setEnabled(not busy)
        ready = not busy and self.workspace is not None
        self.run.setEnabled(ready and self.source is not None)
        self.learn.setEnabled(ready and bool(self.past_files))
        self.clear_past.setEnabled(not busy and bool(self.past_files))

    def choose_workspace(self) -> None:
        """結果の保存先を、利用者に選んでもらう。選んだ場所は覚えておく。"""
        if self._job is not None:
            return
        start = str(self.workspace or Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "結果の保存先を選ぶ", start)
        if chosen:
            self.set_workspace(Path(chosen))

    def set_workspace(self, folder: Path) -> bool:
        if self._job is not None:
            self.result.setPlainText("解析が終わってから、保存先を変えてください。")
            return False
        try:
            self.workspace = logic.apply_workspace(folder)
        except FcpAssistError as exc:
            self.result.setPlainText(f"保存先を変えられませんでした。\n{exc}")
            return False
        if self.store is not None:
            self.store.set(SETTING_WORKSPACE, str(self.workspace))
        self._refresh()
        return True

    def _accept(self, zone: DropZone, paths: list[Path], role: str) -> None:
        items = logic.accept(paths, role)
        accepted = [i for i in items if i.accepted]
        # 素材は、最後に受け付けた 1 本だけが対象。受け付けたものが無いときは、一覧を置き換えない
        # (一覧と、実際に調べる対象を、いつも一致させる)
        zone.show_result(items, replace=(role == logic.SOURCE and bool(accepted)))
        if role == logic.SOURCE:
            if accepted:
                self.source = accepted[-1].path
                self._refresh()
        else:  # 過去の編集は、いくつでも足せる (同じものは、重ねない)
            for item in accepted:
                try:
                    real = item.path.resolve(strict=True)  # リンク経由でも、同じ実体は 1 本
                except (OSError, RuntimeError):
                    continue
                if real not in self._past_real:
                    self._past_real.add(real)
                    self.past_files.append(item.path)
            self._refresh()

    def _start(self) -> None:
        if self.source is None or self.workspace is None or self._job is not None:
            return
        self.result.setPlainText("調べています…")
        job = _Job(self.source, use_speech=True)
        # 画面のメソッドに直接つなぐ (画面のスレッドで確実に動かすため)
        job.signals.done.connect(self._finished)
        job.signals.failed.connect(self._failed)
        self._job = job
        self._refresh()
        self.pool.start(job)

    def _clear_past(self) -> None:
        """学習に使う過去の編集の一覧を、空にする (誤ってドロップしたとき)。"""
        if self._job is not None:
            return
        self.past_files.clear()
        self._past_real.clear()
        self.past.files.clear()
        self._refresh()

    def _start_learning(self) -> None:
        if not self.past_files or self.workspace is None or self._job is not None:
            return
        self.result.setPlainText(f"過去の編集 {len(self.past_files)} 本から、事実を数えています…")
        job = _HabitsJob(self.past_files)
        job.signals.done.connect(self._finished)
        job.signals.failed.connect(self._failed)
        self._job = job
        self._refresh()
        self.pool.start(job)

    def _finished(self, job: _Job, notes: dict[str, Any]) -> None:
        if job is not self._job:  # 古い解析の通知は無視する
            return
        self._job = None
        self._refresh()
        text = logic.summarize_habits(notes) if job.kind == "habits" else summarize(notes)
        self.result.setPlainText(text)

    def _failed(self, job: _Job, message: str) -> None:
        if job is not self._job:
            return
        self._job = None
        self._refresh()
        self.result.setPlainText(f"うまくいきませんでした。\n{message}")

    def _open_workspace(self) -> None:
        if self.workspace is None:
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workspace)))


def summarize(notes: dict[str, Any]) -> str:
    """理解メモを、人が読める短い文章にする。"""
    speech = notes["speech"]
    lines = [
        f"動画: {notes['media']}",
        f"撮影日時: {notes.get('recorded_at') or '記録なし'}",
        f"長さ: {notes['analyzed']['seconds']} 秒",
        f"音のピーク: {len(notes['audio_peaks'])} 件",
        f"場面の変わり目: {len(notes['scene_changes'])} 件",
    ]
    if speech["status"] == "ok":
        lines.append(f"声の文字: {len(speech['segments'])} 件")
        lines += [f"  {s['start']}秒  {s['text']}" for s in speech["segments"][:8]]
    elif speech["status"] == "unavailable":
        lines.append(f"声の文字: 使えません ({speech['reason']})")
    if "saved_to" in notes:
        lines.append(f"理解メモを保存しました: {notes['saved_to']}")
    return "\n".join(lines)


def run(argv: list[str] | None = None) -> int:
    app = QApplication(argv if argv is not None else sys.argv)
    store = Store()
    workspace = logic.resolve_workspace(store.get(SETTING_WORKSPACE))
    dark = QGuiApplication.styleHints().colorScheme() != Qt.ColorScheme.Light
    app.setStyleSheet(theme.stylesheet(theme.palette_for(dark)))
    window = MainWindow(workspace, store)
    window.show()
    if workspace is None:  # 初回: 画面が出てから、保存先を選んでもらう
        QTimer.singleShot(0, window.choose_workspace)
    return app.exec()
