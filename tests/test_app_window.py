"""画面アプリ (画面を出さずに動かす)。PySide6 や ffmpeg が無い環境ではスキップ。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from audio_helpers import synth, write_wav  # noqa: E402
from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from video_helpers import frames, write_video  # noqa: E402

from scissaihands import security  # noqa: E402
from scissaihands.analysis import speech  # noqa: E402
from scissaihands.analysis.ffmpeg import find_ffmpeg  # noqa: E402
from scissaihands.app import theme, window  # noqa: E402
from scissaihands.errors import FcpAssistError  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _clean_grants():
    security.revoke_all_grants()
    yield
    security.revoke_all_grants()


@pytest.fixture
def win(qapp, projects_dir):
    w = window.MainWindow(projects_dir)
    yield w
    w.close()


class _Drop:
    """QDropEvent の代わり (パスの一覧だけを持つ)。"""

    def __init__(self, paths):
        from PySide6.QtCore import QUrl

        urls = [QUrl.fromLocalFile(str(p)) for p in paths]
        self._mime = type("M", (), {"urls": lambda s: urls, "hasUrls": lambda s: True})()
        self.accepted = False

    def mimeData(self):  # noqa: N802
        return self._mime

    def acceptProposedAction(self):  # noqa: N802
        self.accepted = True


def test_every_palette_builds_a_stylesheet():
    for dark in (True, False):
        css = theme.stylesheet(theme.palette_for(dark))
        assert "#" in css and "{" in css


def test_drop_on_the_video_zone_enables_the_button(win, tmp_path):
    video = tmp_path / "game.mov"
    video.write_bytes(b"x")
    assert not win.run.isEnabled()
    event = _Drop([video])
    win.video.dropEvent(event)
    assert event.accepted and win.run.isEnabled() and win.source == video
    assert "game.mov" in win.video.files.item(0).text()


def test_wrong_kind_dropped_is_shown_but_not_accepted(win, tmp_path):
    note = tmp_path / "memo.txt"
    note.write_text("x")
    win.video.dropEvent(_Drop([note]))
    assert not win.run.isEnabled()
    assert win.video.files.item(0).text().startswith("×")


def test_drop_of_remote_urls_is_ignored(win):
    from PySide6.QtCore import QUrl

    event = _Drop([])
    event._mime = type("M", (), {"urls": lambda s: [QUrl("https://example.com/a.mov")]})()
    win.video.dropEvent(event)
    assert win.video.files.count() == 0


def test_summarize_is_readable_without_speech():
    text = window.summarize(
        {
            "media": "game.mov",
            "analyzed": {"seconds": 30.0},
            "audio_peaks": [1, 2],
            "scene_changes": [],
            "speech": {"status": "unavailable", "reason": "未設定", "segments": []},
            "saved_to": "game.notes.json",
        }
    )
    assert "音のピーク: 2 件" in text and "記録なし" in text and "game.notes.json" in text


def test_analysis_runs_in_the_background_and_shows_the_result(win, tmp_path, monkeypatch, qapp):
    try:
        ffmpeg = find_ffmpeg()
    except FcpAssistError:
        pytest.skip("ffmpeg がありません")
    monkeypatch.delenv(speech.ENV_VAR, raising=False)
    wav = write_wav(tmp_path / "a.wav", synth(seconds=10, impacts=((4.0, 0.8),), cheer=None))
    video = write_video(ffmpeg, tmp_path / "game.mp4", frames(seconds=10, cut_at=None), wav=wav)
    win.video.dropEvent(_Drop([video]))
    win.run.click()
    assert not win.run.isEnabled()  # 調べている間は押せない
    QThreadPool.globalInstance().waitForDone(60000)
    qapp.processEvents()
    assert win.run.isEnabled()
    assert "音のピーク" in win.result.toPlainText()
    assert (win.workspace / "game.notes.json").exists()


def test_failure_is_shown_without_crashing(win, qapp, tmp_path):
    gone = tmp_path / "gone.mov"
    gone.write_bytes(b"x")
    win.video.dropEvent(_Drop([gone]))
    gone.unlink()
    win.run.click()
    QThreadPool.globalInstance().waitForDone(60000)
    qapp.processEvents()
    assert "うまくいきませんでした" in win.result.toPlainText()
    assert win.run.isEnabled()


class _Store:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value):
        self.data[key] = value


def test_without_a_workspace_nothing_can_run(qapp, tmp_path):
    w = window.MainWindow(None, _Store())
    video = tmp_path / "game.mov"
    video.write_bytes(b"x")
    w.video.dropEvent(_Drop([video]))
    assert not w.run.isEnabled() and not w.open_folder.isEnabled()
    assert "決まっていません" in w.status.text()
    w.close()


def test_choosing_a_workspace_enables_running_and_is_remembered(qapp, tmp_path, monkeypatch):
    monkeypatch.delenv("FCP_PROJECTS_DIR", raising=False)
    store = _Store()
    w = window.MainWindow(None, store)
    video = tmp_path / "game.mov"
    video.write_bytes(b"x")
    w.video.dropEvent(_Drop([video]))
    chosen = tmp_path / "out"
    monkeypatch.setattr(
        window.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(chosen))
    )
    w.choose_workspace()
    assert w.workspace == chosen.resolve() and w.run.isEnabled()
    assert store.get(window.SETTING_WORKSPACE) == str(chosen.resolve())
    w.close()


def test_cancelled_dialog_changes_nothing(win, monkeypatch):
    before = win.workspace
    monkeypatch.setattr(
        window.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: "")
    )
    win.choose_workspace()
    assert win.workspace == before


def test_bad_workspace_is_refused_with_a_message(win):
    before = win.workspace
    assert win.set_workspace(Path("/")) is False
    assert win.workspace == before and "保存先にできません" in win.result.toPlainText()


def _slow_job(monkeypatch, release):
    """解析を、合図が出るまで終わらせない (実行中の状態を作る)。"""
    import threading

    gate = threading.Event()
    release.append(gate)
    monkeypatch.setattr(
        window.service,
        "understand_video_file",
        lambda path, **kw: gate.wait(30) and {"media": path},
    )


def test_second_analysis_cannot_start_while_one_is_running(win, tmp_path, monkeypatch, qapp):
    gates: list = []
    _slow_job(monkeypatch, gates)
    a = tmp_path / "a.mov"
    a.write_bytes(b"x")
    win.video.dropEvent(_Drop([a]))
    win.run.click()
    first = win._job
    assert first is not None and not win.run.isEnabled() and not win.change_folder.isEnabled()
    b = tmp_path / "b.mov"
    b.write_bytes(b"x")
    win.video.dropEvent(_Drop([b]))  # 解析中に別の動画を落としても、ボタンは有効にならない
    assert not win.run.isEnabled()
    win._start()
    assert win._job is first
    gates[0].set()
    QThreadPool.globalInstance().waitForDone(30000)
    qapp.processEvents()
    assert win._job is None and win.run.isEnabled() and win.change_folder.isEnabled()


def test_workspace_cannot_change_during_analysis(win, tmp_path, monkeypatch, qapp):
    gates: list = []
    _slow_job(monkeypatch, gates)
    a = tmp_path / "a.mov"
    a.write_bytes(b"x")
    win.video.dropEvent(_Drop([a]))
    win.run.click()
    before = win.workspace
    assert win.set_workspace(tmp_path / "other") is False
    assert win.workspace == before and not (tmp_path / "other").exists()
    gates[0].set()
    QThreadPool.globalInstance().waitForDone(30000)
    qapp.processEvents()


def test_stale_result_does_not_overwrite_a_newer_one(win, tmp_path):
    old = window._Job(tmp_path / "a.mov", use_speech=False)
    new = window._Job(tmp_path / "b.mov", use_speech=False)
    win._job = new
    win._finished(old, {"media": "OLD"})
    win._failed(old, "古い失敗")
    assert win._job is new and win.result.toPlainText() == ""


def test_source_zone_shows_only_the_latest_video(win, tmp_path):
    for name in ("a.mov", "b.mov"):
        (tmp_path / name).write_bytes(b"x")
        win.video.dropEvent(_Drop([tmp_path / name]))
    assert win.video.files.count() == 1 and "b.mov" in win.video.files.item(0).text()


def test_rejected_drop_keeps_the_list_and_the_target_in_sync(win, tmp_path):
    good = tmp_path / "a.mov"
    good.write_bytes(b"x")
    win.video.dropEvent(_Drop([good]))
    bad = tmp_path / "memo.txt"
    bad.write_text("x")
    win.video.dropEvent(_Drop([bad]))
    texts = [win.video.files.item(i).text() for i in range(win.video.files.count())]
    assert any("a.mov" in t and t.startswith("✓") for t in texts)  # 調べる対象が一覧に残る
    assert any("memo.txt" in t and t.startswith("×") for t in texts)
    assert win.source == good and win.run.isEnabled()


def test_results_from_the_worker_thread_are_applied_on_the_gui_thread(
    win, tmp_path, monkeypatch, qapp
):
    import threading

    seen = {}
    monkeypatch.setattr(window.service, "understand_video_file", lambda p, **k: {"media": "x"})
    monkeypatch.setattr(
        window,
        "summarize",
        lambda notes: seen.setdefault("worker", threading.current_thread()) and "ok",
    )
    a = tmp_path / "a.mov"
    a.write_bytes(b"x")
    win.video.dropEvent(_Drop([a]))
    win.run.click()
    QThreadPool.globalInstance().waitForDone(30000)
    qapp.processEvents()
    assert seen["worker"] is threading.main_thread()  # 結果の反映は、画面のスレッドで動く
    assert win.result.toPlainText() == "ok"


# --- 癖の学習 -----------------------------------------------------------------------------------


@pytest.fixture
def past_files(tmp_path):
    """過去の編集の FCPXML (許可フォルダの外)。"""
    import shutil

    folder = tmp_path / "past"
    folder.mkdir()
    paths = []
    for name in ("sample_titles.fcpxml", "sample_basic.fcpxml"):
        shutil.copy(Path(__file__).parent / "fixtures" / name, folder / name)
        paths.append(folder / name)
    return paths


def test_the_learn_button_needs_dropped_past_edits(win, past_files):
    assert not win.learn.isEnabled()
    win.past.dropEvent(_Drop(past_files))
    assert win.learn.isEnabled() and win.past_files == past_files


def test_dropping_the_same_past_edit_twice_does_not_double_it(win, past_files):
    win.past.dropEvent(_Drop(past_files))
    win.past.dropEvent(_Drop(past_files[:1]))
    assert win.past_files == past_files


def test_rejected_files_do_not_enable_learning(win, tmp_path):
    note = tmp_path / "memo.txt"
    note.write_text("x")
    win.past.dropEvent(_Drop([note]))
    assert not win.learn.isEnabled() and win.past_files == []


def test_learning_runs_in_the_background_and_shows_the_numbers(win, past_files, qapp):
    win.past.dropEvent(_Drop(past_files))
    win.learn.click()
    assert not win.learn.isEnabled() and not win.run.isEnabled()  # 数えている間は、押せない
    QThreadPool.globalInstance().waitForDone(60000)
    qapp.processEvents()
    text = win.result.toPlainText()
    assert "事実を数えました" in text and "癖.habits.json" in text
    assert (win.workspace / "癖.habits.json").exists()
    assert win.learn.isEnabled()
    # 読み取りだけ: 過去の編集の場所には、何も書かれない
    assert sorted(p.name for p in past_files[0].parent.iterdir()) == sorted(
        p.name for p in past_files
    )


def test_learning_and_analysis_never_run_at_the_same_time(
    win, past_files, tmp_path, monkeypatch, qapp
):
    import threading

    gate = threading.Event()
    monkeypatch.setattr(
        window.service, "analyze_habits_files", lambda paths, name=None: gate.wait(30) and {}
    )
    win.past.dropEvent(_Drop(past_files))
    video = tmp_path / "game.mov"
    video.write_bytes(b"x")
    win.video.dropEvent(_Drop([video]))
    win.learn.click()
    first = win._job
    assert first is not None and not win.run.isEnabled()
    win._start()
    win._start_learning()
    assert win._job is first  # 実行中は、どちらの開始も受け付けない
    gate.set()
    QThreadPool.globalInstance().waitForDone(30000)
    qapp.processEvents()


def test_a_failed_learning_is_shown_without_crashing(win, past_files, qapp, monkeypatch):
    def fail(paths, name=None):
        raise FcpAssistError("数えられるプロジェクトがありませんでした。")

    monkeypatch.setattr(window.service, "analyze_habits_files", fail)
    win.past.dropEvent(_Drop(past_files))
    win.learn.click()
    QThreadPool.globalInstance().waitForDone(30000)
    qapp.processEvents()
    assert "うまくいきませんでした" in win.result.toPlainText() and win.learn.isEnabled()


def test_without_a_workspace_learning_cannot_start(qapp, past_files):
    w = window.MainWindow(None, _Store())
    w.past.dropEvent(_Drop(past_files))
    assert not w.learn.isEnabled()
    w._start_learning()
    assert w._job is None
    w.close()


# --- レビュー指摘: 同じ実体の重複 / 消えたファイル / 一覧を空にする -----------------------------


def test_the_same_file_dropped_through_a_symlink_is_counted_once(win, past_files, tmp_path):
    link = tmp_path / "link.fcpxml"
    link.symlink_to(past_files[0])
    win.past.dropEvent(_Drop([past_files[0]]))
    win.past.dropEvent(_Drop([link]))
    assert win.past_files == [past_files[0]]  # 実体が同じものは、1 本だけ


def test_a_file_that_vanished_after_the_drop_is_skipped_and_the_rest_are_counted(
    win, past_files, qapp
):
    win.past.dropEvent(_Drop(past_files))
    past_files[0].unlink()
    win.learn.click()
    QThreadPool.globalInstance().waitForDone(60000)
    qapp.processEvents()
    text = win.result.toPlainText()
    assert "事実を数えました" in text and f"{past_files[0].name}: 見つかりません" in text


def test_if_every_dropped_file_vanished_it_says_so_clearly(win, past_files, qapp):
    win.past.dropEvent(_Drop(past_files))
    for path in past_files:
        path.unlink()
    win.learn.click()
    QThreadPool.globalInstance().waitForDone(60000)
    qapp.processEvents()
    assert "見つかりません" in win.result.toPlainText() and win.learn.isEnabled()


def test_the_past_list_can_be_emptied_and_filled_again(win, past_files):
    win.past.dropEvent(_Drop(past_files))
    assert win.clear_past.isEnabled()
    win.clear_past.click()
    assert win.past_files == [] and win.past.files.count() == 0
    assert not win.learn.isEnabled() and not win.clear_past.isEnabled()
    win.past.dropEvent(_Drop(past_files))  # 空にしたあとは、同じファイルを、また足せる
    assert win.past_files == past_files


def test_the_list_cannot_be_emptied_while_counting(win, past_files, monkeypatch, qapp):
    import threading

    gate = threading.Event()
    monkeypatch.setattr(
        window.service, "analyze_habits_files", lambda paths, name=None: gate.wait(30) and {}
    )
    win.past.dropEvent(_Drop(past_files))
    win.learn.click()
    assert not win.clear_past.isEnabled()
    win._clear_past()
    assert win.past_files == past_files  # 数えている間は、空にならない
    gate.set()
    QThreadPool.globalInstance().waitForDone(30000)
    qapp.processEvents()
