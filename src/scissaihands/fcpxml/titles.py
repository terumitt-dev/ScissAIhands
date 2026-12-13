"""過去のタイトル (テロップ) を複製して、文字と時間だけ差し替えたタイトルを付ける。

ユーザーのテロップは、種類 (Motion のテンプレート)・フォント・色・位置・動きがテロップごとに違う。
そこで、過去の編集からタイトルを「テンプレート (引き出し)」として取り出し、場面に合うものを
選んで、複製し、次の 3 つだけを変える。

    - 文字 (text)
    - 時間 (どのクリップの、どの位置に、何秒間)
    - 重なるときの lane

見た目 (種類・フォント・色・位置・アニメーション) は、テンプレートのまま引き継ぐ。

- 時間はすべて分数。タイトルは、その時刻にあるクリップ (spine 直下) に接続する。
  接続するタイトルの offset は、親クリップの中の時間 (速度変更のあるクリップでも、タイムラインと
  同じ速さの時間) で書く。
- テンプレートが別のファイルのものなら、effect (タイトルの種類) を出力の resources にコピーする。
- ID (text-style-def の id、effect の id) は、文書の中で重ならないよう付け直す。
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET  # noqa: S405
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from ..errors import FcpAssistError
from .markers import _INVALID_XML_CHARS
from .timecode import format_time, format_time_on_grid, parse_time, snap_to_frame
from .timeline import (
    AFTER_MARKER_TAGS,
    MARKER_TAGS,
    item_duration,
    pick_sequence,
)

MAX_TITLES_PER_CALL = 100
MAX_TEXT_LENGTH = 100
MIN_DURATION = Fraction(1, 10)
MAX_DURATION = Fraction(30)
_FAR = Fraction(10**9)  # 「どこまでも」を表す、十分に大きな時間 (秒)
_EMOJI_RANGES = (
    (0x1F300, 0x1FAFF),  # 絵文字・記号・絵文字の拡張
    (0x1F1E6, 0x1F1FF),  # 国旗
    (0x2600, 0x27BF),  # その他の記号・装飾記号 (♪ ☆ なども、末尾にあれば絵文字のランとして分ける)
    (0x2B00, 0x2BFF),  # 矢印・星など
    (0x3030, 0x3030),
    (0x303D, 0x303D),
)
_EMOJI_JOINERS = {0x200D, 0xFE0F, 0x20E3}  # ZWJ、絵文字スタイル指定、囲み


@dataclass
class Template:
    """過去のタイトル 1 つ。複製の元になる。"""

    title: ET.Element
    effect: ET.Element
    source: int  # template_sources の何番目のファイルか
    descriptor: dict[str, Any]
    version: str = ""  # 元の FCPXML の版 (例: "1.15")
    resources: dict[str, ET.Element] = field(default_factory=dict)  # 元の resources (id → 要素)


def _is_emoji(ch: str) -> bool:
    code = ord(ch)
    return code in _EMOJI_JOINERS or any(lo <= code <= hi for lo, hi in _EMOJI_RANGES)


def split_trailing_emoji(text: str) -> tuple[str, str]:
    """文字の末尾の絵文字 (と、その前の空白) を分ける。(本文, 絵文字)。"""
    body = text.rstrip()
    end = len(body)
    while end > 0 and (_is_emoji(body[end - 1]) or body[end - 1] == " "):
        end -= 1
    emoji = body[end:].strip()
    # 絵文字だけの文字、または末尾に絵文字が無い文字は、分けない
    if not emoji or end == 0:
        return text, ""
    return body[:end].rstrip(), emoji


def _color_hex(value: str | None) -> str | None:
    """ "0.9 0.25 0.92 1" のような色 (0〜1) を "#E640EB" にする。"""
    if not value:
        return None
    try:
        parts = [float(v) for v in value.split()[:3]]
    except ValueError:
        return None
    if len(parts) != 3:
        return None
    return "#" + "".join(f"{round(min(max(p, 0.0), 1.0) * 255):02X}" for p in parts)


def _title_text(title: ET.Element) -> str:
    """タイトルの文字。ラン (text-style) の中身だけをつなぐ (XML の整形用の空白は入れない)。"""
    text = title.find("text")
    if text is None:
        return ""
    return "".join("".join(run.itertext()) for run in text if run.tag == "text-style").strip()


def _position_value(title: ET.Element) -> str | None:
    """タイトルの位置 (param の「位置」/ Position の値)。"""
    return next(
        (p.get("value") for p in title.findall("param") if p.get("name") in ("位置", "Position")),
        None,
    )


def _describe(title: ET.Element, effect: ET.Element, index: int) -> dict[str, Any]:
    definition = title.find("text-style-def/text-style")
    position = _position_value(title)
    duration = title.get("duration")
    return {
        "index": index,
        "effect": effect.get("name", ""),
        "font": definition.get("font") if definition is not None else None,
        "font_size": definition.get("fontSize") if definition is not None else None,
        "color": _color_hex(definition.get("fontColor")) if definition is not None else None,
        "bold": (definition.get("bold") == "1") if definition is not None else None,
        "position": position,
        "duration_seconds": round(float(parse_time(duration)), 3) if duration else None,
        "lane": title.get("lane"),
        "animated": title.find(".//keyframeAnimation") is not None,
        "sample_text": _title_text(title)[:60],
    }


def extract_templates(root: ET.Element, source: int = 0) -> list[Template]:
    """FCPXML の中のタイトルを、テンプレートとして取り出す (文書の並び順)。"""
    resources = root.find("resources")
    everything = {e.get("id"): e for e in resources if e.get("id")} if resources is not None else {}
    effects = {i: e for i, e in everything.items() if e.tag == "effect"}
    result: list[Template] = []
    for title in root.iter("title"):
        effect = effects.get(title.get("ref"))
        if effect is None or title.find("text") is None:
            continue
        result.append(
            Template(
                title=title,
                effect=effect,
                source=source,
                descriptor={},
                version=root.get("version", ""),
                resources=everything,
            )
        )
    return result


def _resource_identity(resource: ET.Element) -> str:
    """resources の 1 つを、ファイル内の id に頼らず識別する文字列 (effect は uid、ほかは属性)。"""
    if resource.tag == "effect":
        return f"effect:{resource.get('uid', '')}"
    attrs = sorted((k, v) for k, v in resource.attrib.items() if k != "id")
    return f"{resource.tag}:{attrs}"


def _appearance_key(template: Template) -> str:
    """見た目と動きを決めるものを、すべて含む文字列。文字・ID・長さ・場所だけが違うものは同じになる。

    除くもの: 文字 (text の中身)、name、offset、duration、lane (どこに付けるかで変わるもの)、
    text-style-def の id (付け替えられるもの)。種類 (effect) は uid で比べる。
    太字・縁取り・回転・キーフレームなど、残りの設定が 1 つでも違えば、別のテンプレートにする。
    """
    title = copy.deepcopy(template.title)
    for attr in ("offset", "duration", "name", "lane"):
        title.attrib.pop(attr, None)
    title.set("ref", template.effect.get("uid", ""))
    # タイトルの中のフィルターなどの参照も、ファイル内の id ではなく、参照先の中身で比べる
    # (別のファイルで、同じ id が別の effect を指していることがあるため)
    for element in title.iter():
        resource = template.resources.get(element.get("ref", ""))
        # text-style の ref は、文字スタイルの定義 (ts…) への参照で、resources の id (r…) ではない
        if element is not title and element.tag != "text-style" and resource is not None:
            element.set("ref", _resource_identity(resource))
    renamed: dict[str, str] = {}
    for number, definition in enumerate(title.iter("text-style-def")):
        renamed[definition.get("id", "")] = f"style{number}"
        definition.set("id", f"style{number}")
    for style in title.iter("text-style"):
        if style.get("ref") in renamed:
            style.set("ref", renamed[style.get("ref", "")])
    box = title.find("text")
    if box is not None:
        for run in box:
            run.text = None
    for element in title.iter():  # XML の整形用の空白は、見た目と関係ない
        if element.text is not None and not element.text.strip():
            element.text = None
        if element.tail is not None and not element.tail.strip():
            element.tail = None
    return ET.tostring(title, encoding="unicode")


def dedupe_templates(templates: list[Template]) -> list[Template]:
    """見た目と動きが完全に同じテンプレートだけを、1 つにまとめる。index を振り直す。

    違いが少しでもあれば、別のテンプレートとして残す (太字だけ違う、動きだけ違う、など)。
    """
    seen: set[str] = set()
    unique: list[Template] = []
    for template in templates:
        key = _appearance_key(template)
        if key in seen:
            continue
        seen.add(key)
        unique.append(template)
    for index, template in enumerate(unique):
        template.descriptor = _describe(template.title, template.effect, index)
    return unique


@dataclass(frozen=True)
class TitleRequest:
    """付けたいタイトル。time はタイムライン先頭からの時間。"""

    time: Fraction
    text: str
    template: int = 0
    duration: Fraction | None = None  # 省略するとテンプレートの長さ
    lines: tuple[str, ...] = ()  # 2 つ目以降の文字の枠 (例: 試合名)。足りない枠は、空にする


def version_tuple(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in text.split("."))
    except ValueError:
        return ()


def validate_text(text: Any, number: int) -> str:
    if not isinstance(text, str) or not text.strip():
        raise FcpAssistError(
            f"{number} 件目: テロップの文字が空です。", hint="文字を 1 文字以上で指定してください。"
        )
    if len(text) > MAX_TEXT_LENGTH:
        raise FcpAssistError(
            f"{number} 件目: テロップの文字が長すぎます ({len(text)} 文字)。",
            hint=f"{MAX_TEXT_LENGTH} 文字以内にしてください。",
        )
    if _INVALID_XML_CHARS.search(text):
        raise FcpAssistError(f"{number} 件目: テロップの文字に使えない制御文字が含まれています。")
    return text


def validate_line(text: Any, number: int) -> str:
    """2 行目以降の文字。空でもよい (その枠を空にする)。長さと制御文字は、本文と同じ。"""
    if not isinstance(text, str):
        raise FcpAssistError(f"{number} 件目: 2 行目以降の文字が文字列ではありません。")
    if len(text) > MAX_TEXT_LENGTH:
        raise FcpAssistError(
            f"{number} 件目: 2 行目以降の文字が長すぎます ({len(text)} 文字)。",
            hint=f"{MAX_TEXT_LENGTH} 文字以内にしてください。",
        )
    if _INVALID_XML_CHARS.search(text):
        raise FcpAssistError(f"{number} 件目: 2 行目以降の文字に使えない制御文字が含まれています。")
    return text


def add_titles(
    root: ET.Element,
    requests: list[TitleRequest],
    templates: list[Template],
    project_name: str | None = None,
) -> list[dict[str, Any]]:
    """root の spine のクリップに、テンプレートを複製したタイトルを接続する。

    root は呼び出し側が読み込んだ複製。1 件でも失敗したら例外にし、保存させない。
    """
    if not requests:
        raise FcpAssistError(
            "付けるタイトルがありません。", hint="titles を 1 件以上指定してください。"
        )
    if len(requests) > MAX_TITLES_PER_CALL:
        raise FcpAssistError(
            f"タイトルが多すぎます ({len(requests)} 件)。",
            hint=f"1 回あたり {MAX_TITLES_PER_CALL} 件までです。",
        )
    if not templates:
        raise FcpAssistError(
            "テンプレート (過去のタイトル) がありません。",
            hint="タイトルを含む過去の FCPXML を template_sources に指定してください。",
        )

    seq = pick_sequence(root, project_name)
    items = [c for c in seq.spine if c.tag != "transition"]
    taken = {e.get("id") for e in root.iter() if e.get("id")}
    fd = seq.frame_duration
    grid = seq.timebase

    # 先に全件を検証して、場所と値を確定する (途中で失敗しても木は触らない)
    plans: list[tuple[ET.Element, TitleRequest, Template, Fraction, Fraction]] = []
    for number, request in enumerate(requests, start=1):
        validate_text(request.text, number)
        for line in request.lines:
            validate_line(line, number)
        if not 0 <= request.template < len(templates):
            raise FcpAssistError(
                f"{number} 件目: テンプレート {request.template} がありません。",
                hint=(
                    f"0〜{len(templates) - 1} の index を指定してください"
                    "(一覧は fcp_list_title_templates)。"
                ),
            )
        if request.time < 0:
            raise FcpAssistError(
                f"{number} 件目: 時刻が負です。", hint="0 以上で指定してください。"
            )
        template = templates[request.template]
        boxes = len(template.title.findall("text"))
        if len(request.lines) > max(boxes - 1, 0):
            raise FcpAssistError(
                f"{number} 件目: このテンプレートの文字の枠は {boxes} つです "
                f"(本文 + 2 行目以降 {max(boxes - 1, 0)} つまで)。",
                hint="lines を減らすか、枠の多いテンプレートを選んでください。",
            )
        # 新しい版のタイトルを、古い版の文書に複製すると、古い版の定義では不正になることがある
        # (例: キーフレームの bezier は 1.15 から)。黙って不正なファイルを作らない。
        target_version = version_tuple(root.get("version", ""))
        if version_tuple(template.version) > target_version:
            raise FcpAssistError(
                f"{number} 件目: テンプレートの FCPXML の版 ({template.version}) が、"
                f"付ける先の版 ({root.get('version', '')}) より新しいです。",
                hint="付ける先を、テンプレートと同じ FCP から書き出し直してください。",
            )
        _check_extra_resources(template, number)
        default = parse_time(template.title.get("duration", "0s"))
        if request.duration is None and default <= 0:
            raise FcpAssistError(
                f"{number} 件目: このテンプレートには長さが書かれていません。",
                hint="duration を指定してください。",
            )
        duration = request.duration if request.duration is not None else default
        if not MIN_DURATION <= duration <= MAX_DURATION:
            raise FcpAssistError(
                f"{number} 件目: タイトルの長さが範囲外です。",
                hint=f"{float(MIN_DURATION):g}〜{float(MAX_DURATION):g} 秒で指定してください。",
            )
        absolute = seq.tc_start + snap_to_frame(request.time, fd)
        parent = _find_parent(root, items, absolute)
        if parent is None:
            raise FcpAssistError(
                f"{number} 件目: 時刻 {format_time(request.time)} はタイムラインの範囲外です。",
                hint=f"範囲は 0 〜 {format_time(seq.duration)} です (fcp_read_timeline で確認)。",
            )
        if parent.tag in ("gap", "audio"):
            raise FcpAssistError(
                f"{number} 件目: 「{parent.tag}」の上にはタイトルを付けられません (未対応)。",
                hint="映像のあるクリップの上の時刻を指定してください。",
            )
        # 長さは、同じ場面が途切れずに続く終わりで切る。別のカット (素材が飛ぶ所) には残さない。
        # ズームやスローで分割されただけの所 (同じ素材の続き) は、またいで延ばす
        end = _scene_end(root, items, parent)
        duration = min(snap_to_frame(duration, fd) or fd, end - absolute)
        plans.append((parent, request, template, absolute, duration))

    placed: list[dict[str, Any]] = []
    busy = _existing_lanes(root, items)
    for parent, request, template, absolute, duration in plans:
        clip_offset = parse_time(parent.get("offset", "0s"))
        local = parse_time(parent.get("start", "0s")) + (absolute - clip_offset)
        lane = _free_lane(busy, absolute, absolute + duration, template.title.get("lane"))
        effect_id = _ensure_effect(root, template.effect, taken)
        title = _clone(template, request, effect_id, lane, local, duration, grid, taken, root)
        _insert_connected(parent, title)
        busy.append((absolute, absolute + duration, lane))
        placed.append(
            {
                "text": request.text,
                "template": request.template,
                "effect": template.effect.get("name", ""),
                "timeline_start": format_time(absolute - seq.tc_start),
                "timeline_seconds": round(float(absolute - seq.tc_start), 3),
                "duration_seconds": round(float(duration), 3),
                "lane": lane,
                "clip_name": parent.get("name", ""),
            }
        )
    return placed


def _find_parent(
    root: ET.Element, items: list[ET.Element], absolute: Fraction
) -> ET.Element | None:
    for item in items:
        offset = parse_time(item.get("offset", "0s"))
        if offset > absolute:
            continue
        if absolute < offset + item_duration(root, item):
            return item
    return None


def _media_range(root: ET.Element, clip: ET.Element) -> tuple[Fraction, Fraction] | None:
    """クリップが映している素材の時間の範囲 (始め, 終わり)。速度変更は、timeMap で換算する。"""
    start = parse_time(clip.get("start", "0s"))
    end = start + item_duration(root, clip)
    time_map = clip.find("timeMap")
    if time_map is None:
        return start, end
    points = time_map.findall("timept")
    if len(points) != 2:  # 2 点より複雑な速度変更は、つながりを判定しない (切る側に倒す)
        return None
    (t0, v0), (t1, v1) = (
        (parse_time(p.get("time", "0s")), parse_time(p.get("value", "0s"))) for p in points
    )
    if t1 == t0:
        return None

    def value(t: Fraction) -> Fraction:
        return v0 + (t - t0) * (v1 - v0) / (t1 - t0)

    return value(start), value(end)


def _scene_end(root: ET.Element, items: list[ET.Element], parent: ET.Element) -> Fraction:
    """parent から続く、同じ場面の終わり (タイムラインの時間)。

    次のクリップが、同じ素材の、途切れず続く所なら、そのクリップの終わりまで延ばす。
    素材が飛ぶ (粗編集の継ぎ目) ところや、別の素材・空白では、そこで止める。
    """
    end = parse_time(parent.get("offset", "0s")) + item_duration(root, parent)
    if parent.tag != "asset-clip":
        return end
    current = parent
    for later in items[items.index(parent) + 1 :]:
        if (
            later.tag != "asset-clip"
            or later.get("ref") != current.get("ref")
            or parse_time(later.get("offset", "0s")) != end
        ):
            break
        a, b = _media_range(root, current), _media_range(root, later)
        if a is None or b is None or a[1] != b[0]:
            break
        end = parse_time(later.get("offset", "0s")) + item_duration(root, later)
        current = later
    return end


Busy = tuple[
    Fraction, Fraction, int
]  # (開始, 終わり, lane): タイムライン全体の時間 (開始タイムコードを含む)


def _existing_lanes(root: ET.Element, items: list[ET.Element]) -> list[Busy]:
    """シーケンス全体の、既存の接続クリップが使っている lane と時間 (タイムラインの時間)。

    接続クリップは、別の親クリップに付いていても、親の端をまたいで、このクリップの時間まで
    伸びていることがある。親ごとではなく、全体の時間で占有を見る。
    """
    busy: list[Busy] = []
    for parent in items:
        try:
            p_offset = parse_time(parent.get("offset", "0s"))
            p_start = parse_time(parent.get("start", "0s"))
        except FcpAssistError:
            continue  # 親の位置が読めないものは、ここでは扱えない (タイトルの付け先にもならない)
        for child in parent:
            lane_text = child.get("lane")
            if lane_text is None or child.get("offset") is None:
                continue
            try:
                lane = int(lane_text)
            except ValueError:
                continue
            if lane <= 0:
                continue
            try:
                # 親の中の時間 → タイムラインの時間
                # (速度変更のある親は、スロー後の時間で書かれている)
                c_start = p_offset + (parse_time(child.get("offset", "0s")) - p_start)
            except FcpAssistError:
                busy.append((-_FAR, _FAR, lane))
                continue
            try:
                # duration が省略された asset-clip は、素材の長さが既定値 (0 秒と見ない)
                busy.append((c_start, c_start + item_duration(root, child), lane))
            except FcpAssistError:
                # 長さが分からないものは、その時刻以降ずっと使っているものとして扱う
                busy.append((c_start, _FAR, lane))
    return busy


def _free_lane(busy: list[Busy], start: Fraction, end: Fraction, wanted: str | None) -> int:
    """時間が重ならない lane を選ぶ (既存と今回付けた分。start / end はタイムラインの時間)。"""
    try:
        lane = max(1, int(wanted)) if wanted is not None else 1
    except ValueError:
        lane = 1
    while any(
        b_lane == lane and b_start < end and start < b_end for b_start, b_end, b_lane in busy
    ):
        lane += 1
    return lane


def _ensure_effect(root: ET.Element, effect: ET.Element, taken: set[str | None]) -> str:
    """タイトルの種類 (effect) が出力の resources に無ければコピーして、その id を返す。"""
    resources = root.find("resources")
    if resources is None:
        raise FcpAssistError("FCPXML に resources がありません。")
    uid = effect.get("uid")
    for existing in resources.findall("effect"):
        if existing.get("uid") == uid:
            return existing.get("id", "")
    new_id = unique_id("r", taken)
    clone = copy.deepcopy(effect)
    clone.set("id", new_id)
    clone.tail = resources[-1].tail if len(resources) else None
    resources.append(clone)
    return new_id


def unique_id(prefix: str, taken: set[str | None]) -> str:
    n = 1
    while f"{prefix}{n}" in taken:
        n += 1
    new_id = f"{prefix}{n}"
    taken.add(new_id)
    return new_id


def _extra_references(template: Template) -> list[ET.Element]:
    """タイトルの中 (フィルターなど) から、元の resources のものを参照している要素。

    タイトル自身の ref と、text-style の ref (文字スタイルの定義への参照) は含めない。
    """
    found = []
    for element in template.title.iter():
        if element is template.title:
            continue
        if element.get("ref") in template.resources:
            found.append(element)
    return found


def _check_extra_resources(template: Template, number: int) -> None:
    """effect 以外 (素材・形式など) を参照するテンプレートは、複製できないので断る。"""
    for element in _extra_references(template):
        resource = template.resources[element.get("ref", "")]
        if resource.tag != "effect":
            raise FcpAssistError(
                f"{number} 件目: このテンプレートは、{resource.tag} (素材・形式など) を参照する"
                f"もの (<{element.tag}>) を含むため、未対応です。",
                hint="ほかのテンプレートを選んでください。",
            )


def _clone(
    source: Template,
    request: TitleRequest,
    effect_id: str,
    lane: int,
    local: Fraction,
    duration: Fraction,
    grid: int,
    taken: set[str | None],
    root: ET.Element,
) -> ET.Element:
    template = source.title
    title = copy.deepcopy(template)
    title.set("ref", effect_id)
    # タイトルの中のフィルターなどが参照する effect も、出力の resources に移して、参照を付け替える
    # (元の id のままだと、出力に定義が無いか、同じ id の別のものを指してしまう)
    # title (複製) と template (元) は同じ形で、iter() の順序も同じ。
    # 対応させて、元の参照先を調べる
    for original, copied in zip(
        [title, *(e for e in title.iter() if e is not title)],
        [template, *(e for e in template.iter() if e is not template)],
        strict=True,
    ):
        if original is title:
            continue
        resource = source.resources.get(copied.get("ref", ""))
        if resource is not None and resource.tag == "effect":
            original.set("ref", _ensure_effect(root, resource, taken))
    title.set("lane", str(lane))
    title.set("offset", format_time_on_grid(local, grid))
    title.set("duration", format_time_on_grid(duration, grid))
    # 文字の差し替え
    _set_text(title, request.text, request.lines)
    # text-style-def の id を、文書の中で重ならないように付け直す
    renamed: dict[str, str] = {}
    for definition in title.iter("text-style-def"):
        old_id = definition.get("id", "")
        new_id = unique_id("ts", taken)
        definition.set("id", new_id)
        renamed[old_id] = new_id
    for style in title.iter("text-style"):
        if style.get("ref") in renamed:
            style.set("ref", renamed[style.get("ref", "")])
    first_line = request.text.strip().splitlines()[0] if request.text.strip() else ""
    effect_name = (
        template.get("name", "").rsplit(" - ", 1)[-1] if " - " in template.get("name", "") else ""
    )
    title.set("name", f"{first_line} - {effect_name}" if effect_name else first_line)
    return title


def _set_text(title: ET.Element, text: str, lines: tuple[str, ...] = ()) -> None:
    """テンプレートの文字の枠 (text) を、新しい文字に差し替える。

    1 つ目の枠が本文、2 つ目以降が lines。lines が足りない枠は、空にする
    (テンプレートに残っていた、過去の動画の文字を、そのまま出さないため)。
    """
    boxes = title.findall("text")
    if not boxes:
        raise FcpAssistError("このテンプレートには文字 (text) がありません。")
    for number, box in enumerate(boxes):
        value = text if number == 0 else (lines[number - 1] if number - 1 < len(lines) else "")
        _fill_box(title, box, value)


def _fill_box(title: ET.Element, box: ET.Element, text: str) -> None:
    """1 つの枠の中身を、新しい文字に差し替える。

    枠に 2 つのラン (本文と、末尾の絵文字) があれば、その形に合わせる。
    絵文字が無い文字では、2 つ目のラン (と、その text-style-def) を外す。
    """
    runs = [c for c in box if c.tag == "text-style"]
    if not runs:
        raise FcpAssistError("このテンプレートの文字の形式に対応していません (text-style が無い)。")
    box.text = None
    body, emoji = split_trailing_emoji(text)
    if len(runs) >= 2:
        runs[0].text = body
        for extra in runs[2:]:
            _drop_run(title, box, extra)
        if emoji:
            runs[1].text = emoji
        else:
            _drop_run(title, box, runs[1])
    else:
        runs[0].text = text
    for run in box:
        run.tail = None


def _drop_run(title: ET.Element, box: ET.Element, run: ET.Element) -> None:
    ref = run.get("ref")
    box.remove(run)
    if ref and not any(s.get("ref") == ref for s in title.iter("text-style") if s is not run):
        for definition in list(title.findall("text-style-def")):
            if definition.get("id") == ref:
                title.remove(definition)


def _insert_connected(parent: ET.Element, title: ET.Element) -> None:
    """DTD の順序を守って、接続クリップ (タイトル) を親に入れる。

    親の子の並びは、(設定) → 接続クリップ → マーカー → フィルターなど → metadata。
    マーカー類や、それより後ろに来る要素の手前に入れる。
    """
    children = list(parent)
    index = len(children)
    for i, child in enumerate(children):
        if child.tag in MARKER_TAGS or child.tag in AFTER_MARKER_TAGS:
            index = i
            break
    # 見た目の整形 (意味は変わらない)
    if children:
        if index == 0:
            title.tail = parent.text
        elif index == len(children):
            title.tail = children[-1].tail
            children[-1].tail = parent.text
        else:
            title.tail = children[index - 1].tail
    parent.insert(index, title)


def list_descriptors(templates: list[Template]) -> list[dict[str, Any]]:
    return [t.descriptor for t in templates]
