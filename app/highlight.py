"""
Module tô màu từ khóa vi phạm (Giai đoạn 1 - Dictionary-based Highlighting)
Dùng cho Web Demo v1 (MVP) trước khi nâng cấp lên XAI Attention/LIME ở Tuần 5.
"""

from __future__ import annotations

import html
import re
from typing import Iterable, List

BAD_WORDS: List[str] = [
    # Từ ngữ thô tục / chửi thề phổ biến & teencode viết tắt
    "địt", "đm", "dm", "đcm", "dcm", "dkm", "đkm", "vkl", "vcl", "cl", "clmm",
    "lồn", "lon", "cặc", "cac", "buồi", "đéo", "deo", "vãi", "vl", "cc",
    "mẹ mày", "con mẹ mày", "má mày", "tiên sư", "bố láo", "láo",
    # Công kích, miệt thị, thù ghét
    "ngu", "óc chó", "oc cho", "súc vật", "suc vat", "chó", "con cho", "cút", "cut",
    "khùng", "điên", "bê đê", "pê đê", "bắc kỳ", "bac ky", "nam kỳ", "nam ky",
    "trung cẩu", "phản quốc", "phan quoc", "đồ điên", "vô học", "mất dạy",
    "lừa đảo", "lua dao", "rác rưởi", "rac ruoi", "thằng chó", "con chó",
    "chết mẹ", "chet me", "xàm", "tào lao",
]


def highlight_toxic_words(text: str, bad_words: Iterable[str] = BAD_WORDS) -> str:
    """Dò quét và tô màu nền đỏ cho các từ/cụm từ nằm trong danh sách vi phạm."""
    if not text or not str(text).strip():
        return ""

    raw = str(text)
    sorted_phrases = sorted({w.strip().lower() for w in bad_words if w.strip()}, key=len, reverse=True)
    if not sorted_phrases:
        return html.escape(raw)

    # Khớp theo ranh giới từ Unicode để tránh tô nhầm một phần của từ vô hại
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(p) for p in sorted_phrases) + r")(?!\w)",
        flags=re.IGNORECASE | re.UNICODE,
    )

    parts: List[str] = []
    last_idx = 0
    for match in pattern.finditer(raw):
        start, end = match.span()
        if start > last_idx:
            parts.append(html.escape(raw[last_idx:start]))
        matched_text = html.escape(match.group(0))
        parts.append(
            f'<span style="background-color: #e74c3c; color: #ffffff; '
            f'padding: 2px 6px; border-radius: 4px; font-weight: 600;">{matched_text}</span>'
        )
        last_idx = end

    if last_idx < len(raw):
        parts.append(html.escape(raw[last_idx:]))

    return "".join(parts)
