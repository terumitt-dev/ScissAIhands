"""タイムライン (プロジェクトのシーケンス) の構造を扱う。"""

from __future__ import annotations

import xml.etree.ElementTree as ET  # noqa: S405
from dataclasses import dataclass
from fractions import Fraction

from ..errors import FcpAssistError
from .timecode import parse_time, raw_denominator

# spine の直下に置かれるクリップ類。マーカーを持てるもの。
MARKABLE_TAGS = frozenset(
    {"asset-clip", "clip", "video", "audio", "title", "ref-clip", "mc-clip", "sync-clip", "gap"}
)
# マーカーの置き場所の判定用 (FCPXML の DTD の並び順に基づく)
MARKER_TAGS = frozenset(
    {"marker", "chapter-marker", "rating", "keyword", "analysis-marker", "hidden-clip-marker"}
)
AFTER_MARKER_TAGS = frozenset(
    {
        "audio-channel-source",
        "audio-role-source",
        "sync-source",
        "filter-video",
        "filter-video-mask",
        "filter-audio",
        "metadata",
        "reserved",
    }
)


@dataclass(frozen=True)
class SequenceInfo:
    project_name: str
    element: ET.Element
    spine: ET.Element
    frame_duration: Fraction
    timebase: int  # 時刻を書くときの分母 (frameDuration の約分前の分母。例: 3000)
    tc_start: Fraction
    duration: Fraction


def _formats(root: ET.Element) -> dict[str, ET.Element]:
    resources = root.find("resources")
    if resources is None:
        return {}
    return {f.get("id", ""): f for f in resources.findall("format")}


def _sequence_for(project: ET.Element, formats: dict[str, ET.Element]) -> SequenceInfo | None:
    """1 つのプロジェクトのシーケンス。シーケンスや spine が無ければ None。読めなければ例外。"""
    sequence = project.find("sequence")
    if sequence is None:
        return None
    spine = sequence.find("spine")
    if spine is None:
        return None
    fmt = formats.get(sequence.get("format", ""))
    frame_text = fmt.get("frameDuration") if fmt is not None else None
    if not frame_text:
        raise FcpAssistError(
            f"プロジェクト「{project.get('name', '')}」のフレーム長が分かりません。",
            hint="フォーマット (format の frameDuration) が書かれた FCPXML が必要です。",
        )
    return SequenceInfo(
        project_name=project.get("name", ""),
        element=sequence,
        spine=spine,
        frame_duration=parse_time(frame_text),
        timebase=raw_denominator(frame_text) or parse_time(frame_text).denominator,
        tc_start=parse_time(sequence.get("tcStart", "0s")),
        duration=parse_time(sequence.get("duration", "0s")),
    )


def sequence_for(root: ET.Element, project: ET.Element) -> SequenceInfo | None:
    """root の中の 1 つのプロジェクト (project 要素) のシーケンス。"""
    return _sequence_for(project, _formats(root))


def list_sequences(root: ET.Element) -> list[SequenceInfo]:
    """全プロジェクトのシーケンスを返す。"""
    formats = _formats(root)
    result: list[SequenceInfo] = []
    for project in root.iter("project"):
        info = _sequence_for(project, formats)
        if info is not None:
            result.append(info)
    return result


def pick_sequence(root: ET.Element, project_name: str | None) -> SequenceInfo:
    """対象のシーケンスを 1 つ選ぶ。"""
    sequences = list_sequences(root)
    if not sequences:
        raise FcpAssistError(
            "プロジェクト (タイムライン) が見つかりません。",
            hint="イベントのクリップだけでなく、プロジェクトを書き出した FCPXML が必要です。",
        )
    if project_name is None:
        if len(sequences) == 1:
            return sequences[0]
        names = "、".join(f"「{s.project_name}」" for s in sequences)
        raise FcpAssistError(
            f"プロジェクトが複数あります: {names}",
            hint="project 引数でプロジェクト名を指定してください。",
        )
    matches = [s for s in sequences if s.project_name == project_name]
    if not matches:
        names = "、".join(f"「{s.project_name}」" for s in sequences)
        raise FcpAssistError(
            f"プロジェクト「{project_name}」が見つかりません。存在するのは: {names}",
            hint="名前を完全一致で指定してください。",
        )
    if len(matches) > 1:
        raise FcpAssistError(f"同じ名前のプロジェクトが複数あります: 「{project_name}」")
    return matches[0]


def has_time_remap(item: ET.Element) -> bool:
    """素材の時間とタイムラインの時間が 1 対 1 でない (速度が変わる) クリップか。

    - timeMap があれば、速度変更。
    - conform-rate は、scaleEnabled="0" なら時間を伸び縮みさせず、フレームを合わせるだけ
      (スマホ動画のようなフレームレートが可変・中途半端な素材に付く。時間の対応は 1 対 1)。
      scaleEnabled が "0" でなければ (既定は "1")、時間が伸び縮みするので、速度変更として扱う。
    """
    if item.find("timeMap") is not None:
        return True
    conform = item.find("conform-rate")
    return conform is not None and conform.get("scaleEnabled", "1") != "0"


def insert_marker(parent: ET.Element, marker: ET.Element) -> None:
    """DTD の要素の並び順を守って、parent にマーカーを入れる。

    既存のマーカー類があればその直後、なければ「マーカーより後ろに来る要素」の手前、
    それもなければ末尾に入れる。
    """
    children = list(parent)
    index = len(children)
    last_marker = max((i for i, c in enumerate(children) if c.tag in MARKER_TAGS), default=None)
    if last_marker is not None:
        index = last_marker + 1
    else:
        for i, child in enumerate(children):
            if child.tag in AFTER_MARKER_TAGS:
                index = i
                break
    # 見た目の整形 (XML としての意味は変わらない): 兄弟と同じ字下げにそろえる。
    # 各要素の tail は「次の要素の前の空白」、最後の要素の tail は親の閉じタグ前の空白。
    if children:
        if index == 0:
            marker.tail = parent.text
        elif index == len(children):
            marker.tail = children[-1].tail
            children[-1].tail = parent.text
        else:
            marker.tail = children[index - 1].tail
    parent.insert(index, marker)


def media_time_origin(root: ET.Element, clip: ET.Element) -> Fraction:
    """動画ファイルの先頭 (0 秒) が、クリップの素材の時間でいくつに当たるかを返す。

    クリップの start は、素材 (asset) の時間で書かれている。カメラのタイムコードなどで
    素材が 0 秒以外から始まるとき (asset の start が "3600s" など)、動画ファイルの先頭から
    の秒 (analyze_audio_peaks などの結果) に、その値を足すと素材の時間になる。
    """
    asset = find_asset(root, clip)
    if asset is None:
        raise FcpAssistError(
            f"クリップ「{clip.get('name', '')}」は、動画ファイルを直接使うクリップではありません。",
            hint=(
                "複合クリップなどは、素材の時間から換算できません。"
                'time_basis を "timeline" にして、タイムラインの時刻で指定してください。'
            ),
        )
    return parse_time(asset.get("start", "0s"))


def find_asset(root: ET.Element, clip: ET.Element) -> ET.Element | None:
    """クリップの ref が指す素材 (resources の asset) を返す。無ければ None。"""
    ref = clip.get("ref")
    resources = root.find("resources")
    if not ref or resources is None:
        return None
    return next((a for a in resources.findall("asset") if a.get("id") == ref), None)


def item_duration(root: ET.Element, item: ET.Element) -> Fraction:
    """タイムライン上の要素 (クリップ・ギャップなど) の長さを返す。

    asset-clip は duration を省略でき、そのときは参照する素材の長さが既定値になる
    (DTD)。クリップの start から素材の終わりまでを長さとする。
    長さが分からない要素は、0 秒として黙って扱わず、エラーにする (範囲の取りこぼしを防ぐ)。
    """
    text = item.get("duration")
    if text is not None:
        return parse_time(text)
    if item.tag == "asset-clip":
        asset = find_asset(root, item)
        if asset is not None and asset.get("duration") is not None:
            asset_start = parse_time(asset.get("start", "0s"))
            asset_end = asset_start + parse_time(asset.get("duration", "0s"))
            # start の省略は、ほかの処理 (位置の換算) と同じく 0 秒として読む。
            # 素材が 0 秒以外から始まるときは、長さの解釈がずれるので、推測せずエラーにする。
            start_text = item.get("start")
            if start_text is not None or asset_start == 0:
                start = parse_time(start_text or "0s")
                if asset_end > start:
                    return asset_end - start
    raise FcpAssistError(
        f"「{item.get('name', item.tag)}」({item.tag}) の長さ (duration) が分かりません。",
        hint="FCP から書き出し直した FCPXML を使ってください。",
    )


def is_connected(child: ET.Element) -> bool:
    """クリップの子要素が、接続されたもの (接続クリップ・接続したストーリーライン) か。

    lane が無いか lane="0" の子要素は、親のクリップ自身の中身 (DTD: 0 は省略と同じ)。
    """
    lane = child.get("lane")
    if lane is None:
        return False
    try:
        return int(lane) != 0
    except ValueError:
        return True  # 読めない lane は、安全側 (接続されたもの) として扱う
