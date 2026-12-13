"""動画の長さ・フレームレート・大きさ・音を ffprobe で読む (読み取り専用)。

ffmpeg と同じく、シェルを通さず、プロトコルは file だけ、入力の形式は拡張子から固定する。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # noqa: S404
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..errors import FcpAssistError
from ..security import MEDIA_DEMUXERS
from .ffmpeg import find_ffmpeg

TIMEOUT_S = 60.0
MAX_OUTPUT_BYTES = 256 * 1024
_COMMON = ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe", "/usr/bin/ffprobe")


@dataclass(frozen=True)
class MediaInfo:
    duration: Fraction  # 秒 (動画の長さ)
    start: Fraction  # 秒 (素材の開始時間。ふつうは 0)
    frame_rate: Fraction  # フレーム / 秒
    width: int
    height: int
    has_audio: bool
    audio_rate: int
    audio_channels: int


def find_ffprobe() -> str:
    found = shutil.which("ffprobe")
    if found:
        return found
    sibling = Path(find_ffmpeg()).with_name("ffprobe")  # ffmpeg の隣
    for candidate in (str(sibling), *_COMMON):
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise FcpAssistError("ffprobe が見つかりません。", hint="`brew install ffmpeg` で入ります。")


def _fraction(value: Any) -> Fraction | None:
    try:
        if isinstance(value, str) and "/" in value:
            num, _, den = value.partition("/")
            return Fraction(int(num), int(den))
        return Fraction(Decimal(str(value)))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _quarter_turn(video: dict[str, Any]) -> bool:
    """映像が 90 度か 270 度回して表示される (縦撮りなど) か。"""
    values = [(video.get("tags") or {}).get("rotate")]
    values += [d.get("rotation") for d in video.get("side_data_list") or [] if isinstance(d, dict)]
    for value in values:
        number = _fraction(value) if value is not None else None
        if number is not None and number % 180 == 90:
            return True
    return False


def probe(media: Path) -> MediaInfo:
    demuxer = MEDIA_DEMUXERS.get(media.suffix.lower())
    if demuxer is None:
        raise FcpAssistError(f"対応していないファイル形式です ({media.suffix or '拡張子なし'})。")
    cmd = [
        find_ffprobe(),
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-f",
        demuxer,
        "-of",
        "json",
        "-show_entries",
        "format=duration,start_time:stream=codec_type,width,height,avg_frame_rate,r_frame_rate,"
        "sample_rate,channels:stream_side_data=rotation:stream_tags=rotate",
        str(media),
    ]
    try:
        done = subprocess.run(  # noqa: S603
            cmd, capture_output=True, timeout=TIMEOUT_S, check=False, stdin=subprocess.DEVNULL
        )
    except subprocess.TimeoutExpired:
        raise FcpAssistError("動画の情報を読むのに時間がかかりすぎました。") from None
    if done.returncode != 0 or len(done.stdout) > MAX_OUTPUT_BYTES:
        raise FcpAssistError(
            "動画の情報を読めませんでした。",
            hint="壊れていないか、動画ファイルか確認してください。",
        )
    try:
        data = json.loads(done.stdout)
    except ValueError:
        raise FcpAssistError("動画の情報を読めませんでした。") from None
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise FcpAssistError("映像がありません。", hint="動画ファイルを指定してください。")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = data.get("format") or {}
    duration = _fraction(fmt.get("duration"))
    if duration is None or duration <= 0:
        raise FcpAssistError("動画の長さを読めませんでした。")
    rate = _fraction(video.get("avg_frame_rate")) or Fraction(0)
    if rate <= 0:
        rate = _fraction(video.get("r_frame_rate")) or Fraction(0)
    width, height = _int(video.get("width")), _int(video.get("height"))
    if rate <= 0 or width <= 0 or height <= 0:
        raise FcpAssistError("映像の大きさかフレームレートを読めませんでした。")
    if _quarter_turn(video):  # スマホの縦撮りなど。見える向きの大きさにする
        width, height = height, width
    return MediaInfo(
        duration=duration,
        start=_fraction(fmt.get("start_time")) or Fraction(0),
        frame_rate=rate,
        width=width,
        height=height,
        has_audio=audio is not None,
        audio_rate=_int((audio or {}).get("sample_rate"), 48000),
        audio_channels=_int((audio or {}).get("channels"), 2),
    )
