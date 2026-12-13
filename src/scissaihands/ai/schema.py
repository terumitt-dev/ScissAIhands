"""AI に返させる、プランの JSON の形 (JSON Schema)。

AI が決めるのは、粗編集・スロー・ズーム・テロップ・導入。締め (outro) と、素材のクリップの位置は、
AI には決めさせず、呼ぶ側が決める (AI がパスを作らないように)。
"""

from __future__ import annotations

from typing import Any

from ..fcpxml import plan

_TIME = {"type": "number", "minimum": 0, "maximum": 86400}
_REASON = {"type": "string", "maxLength": plan.MAX_REASON_LENGTH}
_TEXT = {"type": "string", "minLength": 1, "maxLength": 200}


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


_REGION = _obj(
    {
        "x": {"type": "number", "minimum": 0, "maximum": 1},
        "y": {"type": "number", "minimum": 0, "maximum": 1},
        "scale": {"type": "number", "minimum": 1, "maximum": 4},
    },
    ["scale"],
)

PLAN_SCHEMA: dict[str, Any] = _obj(
    {
        "title": {"type": "string", "minLength": 1, "maxLength": plan.MAX_TITLE_LENGTH},
        "cuts": {
            "type": "array",
            "maxItems": plan.MAX_CUTS,
            "items": _obj(
                {"start": _TIME, "end": _TIME, "reason": _REASON}, ["start", "end", "reason"]
            ),
        },
        "slowmo": {
            "type": "array",
            "maxItems": plan.MAX_SLOWMO,
            "items": _obj(
                {
                    "start": _TIME,
                    "end": _TIME,
                    "speed": {"type": "number", "minimum": 5, "maximum": 99},
                    "reason": _REASON,
                },
                ["start", "end", "reason"],
            ),
        },
        "zoom": {
            "type": "array",
            "maxItems": plan.MAX_ZOOM,
            "items": _obj(
                {"start": _TIME, "end": _TIME, "to": _REGION, "from": _REGION, "reason": _REASON},
                ["start", "end", "to", "reason"],
            ),
        },
        "telops": {
            "type": "array",
            "maxItems": plan.MAX_TELOPS,
            "items": _obj(
                {
                    "time": _TIME,
                    "text": _TEXT,
                    "lines": {
                        "type": "array",
                        "maxItems": plan.MAX_LINES,
                        "items": {"type": "string", "maxLength": 200},
                    },
                    "duration": {"type": "number", "exclusiveMinimum": 0, "maximum": 60},
                    "template": {"type": "integer", "minimum": 0},
                    "reason": _REASON,
                },
                ["time", "text", "template", "reason"],
            ),
        },
        "intro": _obj(
            {
                "text": _TEXT,
                "lines": {
                    "type": "array",
                    "maxItems": plan.MAX_LINES,
                    "items": {"type": "string", "maxLength": 200},
                },
                "template": {"type": "integer", "minimum": 0},
                "duration": {"type": "number", "exclusiveMinimum": 0, "maximum": 60},
                "reason": _REASON,
            },
            ["text", "template", "reason"],
        ),
    },
    ["title", "cuts", "slowmo", "zoom", "telops"],
)
