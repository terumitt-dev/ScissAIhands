"""動画 1 本を置いただけの FCPXML (編集プランを当てる、もとのプロジェクト) を作る。

FCP で書き出す手間をなくすためのもの。長さ・フレームレート・大きさは動画から読む。
時間はすべて、プロジェクトのフレーム長の整数倍にそろえる (FCP の取り込みの警告を避ける)。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET  # noqa: S405
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

from ..analysis.probe import MediaInfo
from ..errors import FcpAssistError
from .timecode import format_time

VERSION = "1.15"
# FCP の標準のフレームレート。平均値がどれかに近ければそろえる (可変フレームレート対策)
STANDARD_RATES = tuple(
    Fraction(n, d)
    for n, d in (
        (24000, 1001),
        (24, 1),
        (25, 1),
        (30000, 1001),
        (30, 1),
        (50, 1),
        (60000, 1001),
        (60, 1),
    )
)
_TOLERANCE = Fraction(2, 100)
MAX_NAME = 120


def project_frame_rate(rate: Fraction) -> Fraction:
    """標準のフレームレートのうち、いちばん近いもの (2% 以内) にそろえる。無ければそのまま。"""
    nearest = min(STANDARD_RATES, key=lambda std: abs(rate - std))
    if abs(rate - nearest) <= nearest * _TOLERANCE:
        return nearest
    limited = rate.limit_denominator(1001)
    if limited <= 0:
        raise FcpAssistError("フレームレートが不正です。")
    return limited


def _format_name(height: int, rate: Fraction) -> str | None:
    """FCP の標準の名前 (例 FFVideoFormat720p2997)。標準の組み合わせでないときは付けない。"""
    suffix = {
        Fraction(24000, 1001): "2398",
        Fraction(24): "24",
        Fraction(25): "25",
        Fraction(30000, 1001): "2997",
        Fraction(30): "30",
        Fraction(50): "50",
        Fraction(60000, 1001): "5994",
        Fraction(60): "60",
    }.get(rate)
    if suffix is None or height not in (720, 1080, 2160):
        return None
    return f"FFVideoFormat{height}p{suffix}"


def build_blank(media: Path, info: MediaInfo, name: str | None = None) -> bytes:
    """素材 1 本のプロジェクトの FCPXML を、バイト列で返す。"""
    rate = project_frame_rate(info.frame_rate)
    frame = 1 / rate  # 1 フレームの長さ (秒)
    frames = math.floor(info.duration / frame)
    if frames < 1:
        raise FcpAssistError("動画が短すぎます (1 フレームもありません)。")
    length = frames * frame
    title = (name or media.stem)[:MAX_NAME] or "video"

    root = ET.Element("fcpxml", version=VERSION)
    res = ET.SubElement(root, "resources")
    fmt = ET.SubElement(
        res,
        "format",
        id="r1",
        frameDuration=format_time(frame),
        width=str(info.width),
        height=str(info.height),
        colorSpace="1-1-1 (Rec. 709)",
    )
    std_name = _format_name(info.height, rate)
    if std_name:
        fmt.set("name", std_name)
    asset = ET.SubElement(
        res,
        "asset",
        id="r2",
        name=title,
        start=format_time(info.start),
        duration=format_time(info.duration),
        hasVideo="1",
        format="r1",
        videoSources="1",
    )
    if info.has_audio:
        asset.set("hasAudio", "1")
        asset.set("audioSources", "1")
        asset.set("audioChannels", str(info.audio_channels))
        asset.set("audioRate", str(info.audio_rate))
    ET.SubElement(
        asset,
        "media-rep",
        kind="original-media",
        src="file://" + quote(str(media.resolve()), safe="/"),
    )
    lib = ET.SubElement(root, "library")
    event = ET.SubElement(lib, "event", name=title)
    project = ET.SubElement(event, "project", name=title)
    seq = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=format_time(length),
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(seq, "spine")
    ET.SubElement(
        spine,
        "asset-clip",
        ref="r2",
        offset="0s",
        name=title,
        start=format_time(info.start),
        duration=format_time(length),
        format="r1",
        tcFormat="NDF",
    )
    ET.indent(root)
    body = ET.tostring(root, encoding="unicode")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + body + "\n").encode()
