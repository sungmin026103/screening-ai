"""PDF에서 그래프 그림 찾기: 'Fig. N' 제목과 그 위의 그림 영역 → 패널별 이미지(figure_auto.py가 읽는다)."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

import figure_auto as FA
import pdf_tables as T

CAPTION = re.compile(r"^(?:Fig(?:ure)?s?\.?|FIG(?:URE)?\.?)\s*(\d{1,2})\b[.:|]?", re.I)
MENTION = re.compile(r"^\S+\s*\d+\s*[A-Za-z]?\s*(?:[,;)]|\b(?:shows?|presents?|and|indicates?|illustrates?|depicts?|demonstrates?|in|were|was|are|is)\b)")
DPI = 300


@dataclass
class Fig:
    name: str
    page: int
    bbox: tuple                 # x0, top, x1, bottom (pt)
    caption: str


def _caps(lines, mid) -> list[dict]:
    out = []
    for i, ln in enumerate(lines):
        for k, w in enumerate(ln):
            if k and w["x0"] - ln[k - 1]["x1"] < 10:
                continue
            side = [w]
            for x in ln[k + 1:]:
                if x["x0"] - side[-1]["x1"] > 10:
                    break
                side.append(x)
            text = " ".join(x["text"] for x in side)
            m = CAPTION.match(text)
            if not m or MENTION.match(text):
                continue
            x0, size, parts, last = w["x0"], w["size"], [text], max(x["bottom"] for x in side)
            for ln2 in lines[i + 1:i + 30]:                      # 이어지는 제목 줄(같은 단, 줄 간격 안)
                seg = [x for x in ln2 if x["x0"] >= x0 - 12 and (x0 > mid - 20 or side[-1]["x1"] > mid + 20 or x["x0"] < mid)]
                if not seg:
                    continue
                if min(x["top"] for x in seg) - last > 0.9 * size or abs(seg[0]["size"] - size) > 1.2:
                    break
                parts.append(" ".join(x["text"] for x in seg))
                last = max(x["bottom"] for x in seg)
            out.append({"name": m.group(1), "x0": x0, "x1": max(x["x1"] for x in side), "top": w["top"], "bottom": last,
                        "text": " ".join(parts)[:2500]})
    return out


def _boxes(page) -> list[tuple]:
    """그림을 이루는 것(이미지·도형)의 네모. 쪽 전체 배경과 긴 괘선은 뺀다."""
    W, H = page.width, page.height
    out = []
    for o in page.images + page.rects + page.curves + page.lines:
        x0, t, x1, b = max(0, o["x0"]), max(0, o["top"]), min(W, o["x1"]), min(H, o["bottom"])
        w, h = x1 - x0, b - t
        if w < 0 or h < 0 or (w > .95 * W and h > .9 * H) or (h < 2 and w > .35 * W) or (w < 2 and h > .5 * H):
            continue
        out.append((x0, t, x1, b))
    return out


def find_figures(data: bytes, max_pages: int = 60) -> list[Fig]:
    import pdfplumber
    figs = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for no, page in enumerate(pdf.pages[:max_pages], 1):
            if not re.search(r"(?i)\bfig", page.extract_text() or ""):
                continue
            mid = page.width / 2
            caps = _caps(T._lines(page), mid)
            groups: dict[int, list] = {}
            for b in _boxes(page):
                best, dist = None, 1e9
                for i, c in enumerate(caps):
                    cx = (b[0] + b[2]) / 2
                    apart = max(0, c["x0"] - 20 - cx, cx - max(c["x1"], c["x0"] + 100) - 20)
                    if c["top"] >= b[3] - 6:                      # 제목 위에 그림(보통)
                        d = c["top"] - b[3] + 3 * apart
                    elif b[1] >= c["bottom"] - 6:                 # 제목이 그림 위
                        d = 400 + b[1] - c["bottom"] + 3 * apart
                    else:                                         # 제목이 그림 옆
                        d = 200 + apart
                    if d < dist:
                        best, dist = i, d
                if best is not None:
                    groups.setdefault(best, []).append(b)
            for i, c in enumerate(caps):
                bs = groups.get(i, [])
                over = [v for v in bs if v[3] <= c["top"] + 6]
                if over and max(v[3] for v in over) - min(v[1] for v in over) >= 50:
                    bs = over                                    # 제목 위에 그림이 있으면 아래 것(출판사 로고 등)은 버린다
                if not bs:
                    continue
                x0, t, x1, b = min(v[0] for v in bs), min(v[1] for v in bs), max(v[2] for v in bs), max(v[3] for v in bs)
                if x1 - x0 < 60 or b - t < 50:
                    continue
                low = c["top"] - 2 if c["top"] >= b - 6 else page.height
                figs.append(Fig(c["name"], no, (max(0, x0 - 45), max(0, t - 12), min(page.width, x1 + 12), min(low, b + 40)), c["text"]))
    return figs


def _grow(data: bytes, f: Fig) -> tuple:
    """그림 윗변에 이미 잉크가 걸쳐 있으면(영역이 덜 잡힘) 빈 띠(6pt)가 나올 때까지 위로 넓힌다."""
    import numpy as np
    x0, t, x1, b = f.bbox
    g = np.asarray(T.render(data, f.page, (x0, 0, x1, b), scale=2, pad=0).convert("L")) < 200
    ink, y = g.any(1), int(t * 2)
    while y > 0 and ink[max(0, y - 1):y + 12].any():
        y -= 1
    return (x0, min(t, y / 2), x1, b)


def image(data: bytes, f: Fig, dpi: int = DPI) -> bytes:
    im = T.render(data, f.page, _grow(data, f), scale=dpi / 72, pad=0)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def panels(png: bytes) -> list[bytes]:
    """그림을 그래프(축이 있는 칸)별로 자른다."""
    return [FA.crop_bytes(png, b) for b in FA.find_panels(png)]
