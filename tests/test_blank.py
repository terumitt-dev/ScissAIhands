"""動画から作る、素材 1 本のプロジェクト。"""

from __future__ import annotations

import xml.etree.ElementTree as ET  # noqa: S405
from fractions import Fraction

import pytest
from test_frame_grid import off_grid
from video_helpers import frames, write_video

from scissaihands import service
from scissaihands.analysis import probe
from scissaihands.analysis.ffmpeg import find_ffmpeg
from scissaihands.errors import FcpAssistError
from scissaihands.fcpxml import blank
from scissaihands.fcpxml.timecode import parse_time

try:
    FFMPEG = find_ffmpeg()
    probe.find_ffprobe()
except FcpAssistError:
    pytest.skip("ffmpeg / ffprobe がありません", allow_module_level=True)


@pytest.fixture
def video(projects_dir):
    return write_video(FFMPEG, projects_dir / "試合.mp4", frames(6.0, moving=(1, 3), cut_at=None))


def test_probe_reads_the_video(video):
    info = probe.probe(video)
    assert (info.width, info.height) == (160, 90)
    assert info.frame_rate == 30
    assert 5.9 < info.duration < 6.2
    assert not info.has_audio


def test_probe_refuses_non_video_and_unknown_suffix(projects_dir):
    bad = projects_dir / "x.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(FcpAssistError):
        probe.probe(bad)
    with pytest.raises(FcpAssistError):
        probe.probe(projects_dir / "x.txt")


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (Fraction(2967, 100), Fraction(30000, 1001)),  # 可変フレームレートの平均
        (Fraction(30000, 1001), Fraction(30000, 1001)),
        (Fraction(30), Fraction(30)),
        (Fraction(60), Fraction(60)),
        (Fraction(15), Fraction(15)),  # 標準にないものは、そのまま
    ],
)
def test_project_frame_rate(rate, expected):
    assert blank.project_frame_rate(rate) == expected


def _root(data):
    return ET.fromstring(data.split(b"\n", 2)[2])  # noqa: S314


def test_blank_project_is_on_the_frame_grid(video):
    info = probe.probe(video)
    for rate in (Fraction(30000, 1001), Fraction(24000, 1001), Fraction(30), Fraction(25)):
        data = blank.build_blank(video, probe.MediaInfo(**{**info.__dict__, "frame_rate": rate}))
        root = _root(data)
        assert off_grid(root) == []
        seq = root.find(".//sequence")
        fd = parse_time(root.find(".//format").get("frameDuration"))
        assert fd == 1 / rate
        # 動画より長くならず、1 フレーム未満しか短くならない
        length = parse_time(seq.get("duration"))
        assert length <= info.duration < length + fd


def test_blank_project_refers_to_the_media(video):
    root = _root(blank.build_blank(video, probe.probe(video), "試合 12/13"))
    rep = root.find(".//media-rep")
    assert rep.get("src").startswith("file:///") and rep.get("src").endswith(
        "%E8%A9%A6%E5%90%88.mp4"
    )
    assert root.find(".//project").get("name") == "試合 12/13"
    assert root.find(".//asset").get("hasAudio") is None


def test_too_short_video_is_refused(video):
    info = probe.probe(video)
    with pytest.raises(FcpAssistError):
        blank.build_blank(video, probe.MediaInfo(**{**info.__dict__, "duration": Fraction(1, 100)}))


def test_create_base_project_writes_a_new_file_and_never_overwrites(projects_dir, video):
    first = service.create_base_project_file(str(video))
    second = service.create_base_project_file(str(video))
    assert first["output"] == "試合.base.fcpxml"
    assert second["output"] == "試合.base-2.fcpxml"
    assert video.exists()


def test_base_project_is_valid_and_a_plan_can_be_applied(projects_dir, video, dtd_validator):
    base = service.create_base_project_file(str(video))["output"]
    dtd_validator(projects_dir / base, "1.15")
    plan = {
        "schema_version": 1,
        "cuts": [{"start": 1.0, "end": 4.0}],
        "slowmo": [{"start": 2.0, "end": 2.5, "speed": 50}],
    }
    plan_file = service.save_plan_file(plan, "p")["plan"]
    built = service.build_from_plan_file(base, plan_file)
    out = projects_dir / built["output"]
    dtd_validator(out, "1.15")
    assert off_grid(ET.parse(out).getroot()) == []  # noqa: S314
    assert built["applied"]["cuts"] == 1


def test_media_outside_allowed_folders_is_refused(projects_dir, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "x.mp4"
    outside.write_bytes(b"x")
    with pytest.raises(FcpAssistError):
        service.create_base_project_file(str(outside))
