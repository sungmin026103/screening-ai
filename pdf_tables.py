"""PDF 표에서 '평균 ± 오차' 칸을 원문 그대로 읽는다(AI를 쓰지 않는다 → 숫자를 지어낼 수 없다).

순서: 글자 좌표 → 줄 → 칸(가로 간격) → '평균 ± 오차' 칸의 세로 정렬로 열 → 머리글·행 이름 연결.
확실하지 않으면 값을 내지 않거나(열이 겹침) 표·칸에 flags를 단다. 칸마다 쪽·좌표·원문을 남겨 화면에서 원본과 대조한다.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

NUM = r"[-−–]?\s?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.·]\d+)?|\.\d+)"
PM = r"(?:±|\+\s?/\s?[-−–]|\+[-−–]|∓)"
MARK = r"(?:\s*(?:[*#†‡§¶$&^@]+|[a-zA-Z]{1,3}(?:,[a-zA-Z])*|,))*"
VALUE = re.compile(rf"({NUM})\s*(?:[*#†‡§]\s*){{0,4}}{PM}\s*({NUM})\s*%?({MARK}(?:\s*[(\[][^()\[\]]{{1,40}}[)\]])?{MARK})")     # 뒤의 (범위)·(n=6)까지
PAREN = re.compile(rf"({NUM})\s*\(\s*({NUM})\s*\)({MARK})")
SIX = re.compile(rf"({NUM}) 6 ({NUM})({MARK})")          # 옛 PDF: ± 글자가 6으로 저장된 경우
CAPTION = re.compile(r"^(?:Supplementary\s+)?Table\s*(\d+|[IVX]+|S\d+)\b\s*[.:|]?", re.I)
MEAN_PAREN = re.compile(r"means?\s*(?:values?\s*)?\(\s*(?:±\s*)?(?:S\.?D|S\.?E|standard)", re.I)
MEAN_SIX = re.compile(r"means?\s*(?:values?\s*)?6\s*(?:S\.?\s?D|S\.?\s?E|standard)", re.I)


GLYPH = r"(?:\(cid:\d+\)|[^\w\s.,;:()\[\]{}<>±∓+\-−–—=≈~≤≥/%&|*†‡§¶#$'\"’‘“”°·×•])"            # 글꼴이 깨져 알 수 없는 기호
MEAN_GLYPH = re.compile(rf"means?\s*(?:values?\s*)?({GLYPH})\s*(?:S\.?\s?D|S\.?\s?E|standard)", re.I)


def broken_pm(text: str) -> tuple[str, bool]:
    """± 대신 저장된 깨진 기호 → (그 기호 또는 '', 짐작만 되는 경우?). 논문이 'mean ? SEM'이라고 같은 기호로 적었을 때만 ±로 본다."""
    found = MEAN_GLYPH.search(text)
    uses = re.findall(rf"\d\s*({GLYPH})\s*\d", text)
    if found and uses.count(found.group(1)) >= 3:
        return found.group(1), False
    return "", "±" not in text and any(uses.count(g) >= 6 for g in set(uses))


def _mend(page, glyph: str):
    """깨진 기호를 ±로 바꾼다. U+F0B1은 Symbol 글꼴의 ±."""
    for c in page.chars:
        if c["text"] == "\uf0b1" or glyph and c["text"] == glyph:
            c["text"] = "±"
    return page


DEBUG: list[str] = []            # 표를 버린 이유(벤치마크가 출력)


@dataclass
class Cell:
    raw: str
    mean: float
    disp: float
    mean_text: str
    disp_text: str
    bbox: tuple                 # (x0, top, x1, bottom) pt
    two_lines: bool = False     # 평균과 ±오차가 위아래 두 줄


@dataclass
class Row:
    section: str
    label: str
    cells: dict                 # 열 번호 → Cell
    texts: dict = field(default_factory=dict)     # 이름 칸과 값 칸 사이의 글자 칸(예: n 열)
    headers: list | None = None  # 표 중간에 머리글이 다시 나오면 그 아래 행의 머리글


@dataclass
class Table:
    page: int                   # 1부터
    name: str
    caption: str
    notes: str
    headers: list[str]
    rows: list[Row]
    bbox: tuple
    flags: list[str] = field(default_factory=list)
    stub: str = ""              # 행 이름 칸들의 머리글(예: 'Parameter n')
    rotate: int = 0             # 누운 표를 바로 세운 각도(좌표는 세운 뒤 기준)


def to_float(s: str) -> float:
    s = re.sub(r"\s", "", s).replace("−", "-").replace("–", "-").replace("·", ".")
    return float(s.replace(",", ""))


@dataclass
class Seg:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    values: list = field(default_factory=list)
    words: list = field(default_factory=list)

    @property
    def mid(self):
        return (self.x0 + self.x1) / 2


def _lines(page) -> list[list[dict]]:
    """글자 → 줄. 위첨자(작고 올라간 글자)는 버린다: '0.42¹'의 각주 번호가 숫자에 붙는 사고를 막는다."""
    words = page.extract_words(x_tolerance=1.5, y_tolerance=2, extra_attrs=["size"], keep_blank_chars=False)
    words = [w for w in words if w.get("upright", True)]
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"] + w["bottom"]) / 2):
        c = (w["top"] + w["bottom"]) / 2
        for r in reversed(rows[-3:]):
            big = max(r, key=lambda x: x["size"])
            if big["top"] - 1 <= c <= big["bottom"] + 1 and abs(c - (big["top"] + big["bottom"]) / 2) < 0.55 * big["size"]:
                r.append(w)
                break
        else:
            rows.append([w])
    out = []
    for r in rows:
        r.sort(key=lambda w: w["x0"])
        keep = []
        for i, w in enumerate(r):
            near = [x["size"] for x in r if x is not w and abs(x["x0"] - w["x0"]) < 90]
            base = max(near, default=w["size"])
            if w["size"] < 0.82 * base:
                ref = min((x for x in r if x["size"] >= 0.95 * base), key=lambda x: abs(x["x0"] - w["x0"]), default=None)
                if ref is not None and w["bottom"] < ref["bottom"] - 0.12 * base:      # 위첨자
                    continue
            keep.append(w)
        if keep:
            out.append(keep)
    return sorted(out, key=lambda r: min(w["top"] for w in r))


# 칸 전체와 맞춰 보는 정규식이라 MARK(중첩 반복)를 쓰면 긴 문장에서 시간이 폭발한다 → 반복이 겹치지 않는 표시만
_MK = r"[*#†‡§¶$&^@+,\s]*(?:[a-zA-Z]{1,3}(?:,[a-zA-Z]){0,4})?[*#†‡§¶$&^@+,\s]*"
_ERR_ONLY = re.compile(rf"{PM}\s*({NUM})%?({_MK})")
_MEAN_ONLY = re.compile(rf"({NUM})%?({_MK})({PM})?")
_NUM_ONLY = re.compile(rf"({NUM})%?({_MK})")


def _fold(lines: list[list[dict]]) -> list[list[dict]]:
    """평균 아래 줄에 '± 오차'가 놓인 칸을 한 칸으로 합친다('12.3' / '± 0.4', '12.3 ±' / '0.4').
    그 줄의 ± 칸이 모두 바로 위 숫자 하나씩과 짝지어질 때만. 하나라도 어긋나면 그대로 둔다(값을 내지 않는다)."""
    out: list[list[dict]] = []
    for ln in lines:
        low = [s for s in _segments(ln, VALUE) if not s.values and len(s.text) < 40]
        for back in (1, 2):                                      # 2: 행 이름이 두 줄의 가운데에 놓인 표
            if len(out) < back:
                break
            up_line = out[-back]
            ups = [(s, m) for s in _segments(up_line, VALUE) if not s.values and len(s.text) < 40 and (m := _MEAN_ONLY.fullmatch(s.text))]
            tail = any(m.group(3) for _s, m in ups)              # 윗줄이 '12.3 ±'로 끝나는 표
            errs = [(s, m) for s in low if (m := (_NUM_ONLY if tail else _ERR_ONLY).fullmatch(s.text))]
            if not errs or not ups:
                continue
            pairs, used = [], set()
            for s, m in errs:
                hit = [k for k, (u, um) in enumerate(ups) if _overlap(u.x0, u.x1, s.x0, s.x1) > 0 and bool(um.group(3)) == tail
                       and 0 < s.top - u.top < 2.3 * u.size]
                if len(hit) != 1 or hit[0] in used:
                    pairs = []
                    break
                used.add(hit[0])
                pairs.append((ups[hit[0]], (s, m)))
            if not pairs or tail and len(pairs) != sum(bool(m.group(3)) for _s, m in ups):
                continue
            if back == 2:                                        # 가운데 줄은 이름만 있어야 한다
                left = min(u.x0 for (u, _), _e in pairs)
                if any(w["x1"] > left for w in out[-1]) or any(w["x0"] < left for w in up_line):
                    continue
                up_line += out.pop()
            gone = {id(w) for (u, _), (s, _m) in pairs for w in u.words + s.words}
            for (u, um), (s, m) in pairs:
                marks = f"{um.group(2)}{m.group(2)}".strip()
                up_line.append({**u.words[0], "text": f"{um.group(1).strip()} ± {m.group(1).strip()}" + (f" {marks}" if marks else ""),
                                "x0": min(u.x0, s.x0), "x1": max(u.x1, s.x1), "top": u.top, "bottom": s.bottom, "two": True})
            up_line[:] = sorted((w for w in up_line if id(w) not in gone), key=lambda w: w["x0"])
            ln = [w for w in ln if id(w) not in gone]
            break
        if ln:
            out.append(ln)
    return out


def _segments(line: list[dict], value_re) -> list[Seg]:
    """한 줄 → 칸. 칸 사이 간격은 글자 크기의 0.75배 이상. ± 앞뒤는 넓어도 잇는다."""
    segs: list[Seg] = []
    for w in line:
        t = w["text"]
        if segs:
            s = segs[-1]
            gap = w["x0"] - s.x1
            joint = re.match(rf"^{PM}", t) or re.search(rf"{PM}$", s.text)
            if gap < 0.75 * w["size"] or (joint and gap < 3 * w["size"]):
                s.text += ("" if gap < 0.12 * w["size"] else " ") + t
                s.x1, s.top, s.bottom = max(s.x1, w["x1"]), min(s.top, w["top"]), max(s.bottom, w["bottom"])
                s.words.append(w)
                continue
        segs.append(Seg(t, w["x0"], w["x1"], w["top"], w["bottom"], w["size"], words=[w]))
    out: list[Seg] = []
    for s in segs:
        ms = list(value_re.finditer(s.text))
        rest = value_re.sub("", s.text).strip(" ,;|")
        if ms and not rest:
            n = len(s.text)
            for m in ms:                                        # 한 칸에 값이 여럿이면 글자 비율로 나눈다
                q = Seg(m.group(0).strip(), s.x0 + (s.x1 - s.x0) * m.start() / n, s.x0 + (s.x1 - s.x0) * m.end() / n,
                        s.top, s.bottom, s.size) if len(ms) > 1 else s
                q.values = [m]
                out.append(q)
        elif ms and ms[-1].end() >= len(s.text.rstrip()) - 1 and len(ms) == 1 and ms[0].start() > 0 \
                and re.search(r"[A-Za-z)%]\s$", s.text[:ms[0].start()]):       # '이름 12.3 ± 0.4'가 붙은 칸
            cut = s.x0 + (s.x1 - s.x0) * ms[0].start() / len(s.text)
            out.append(Seg(s.text[:ms[0].start()].strip(), s.x0, cut - 1, s.top, s.bottom, s.size))
            out.append(Seg(ms[0].group(0).strip(), cut, s.x1, s.top, s.bottom, s.size, [ms[0]]))
        else:
            out.append(s)
    return out


def _overlap(a0, a1, b0, b1) -> float:
    return min(a1, b1) - max(a0, b0)


def _columns(rows: list[list[Seg]]) -> list[list[float]] | None:
    """값 칸의 가로 범위를 겹치는 것끼리 묶는다. 한 줄의 두 값이 같은 열이 되면 None(구분 불가)."""
    cols: list[list[float]] = []
    for s in sorted((s for r in rows for s in r if s.values), key=lambda s: s.x0):
        if cols and _overlap(cols[-1][0], cols[-1][1], s.x0, s.x1) > 0.15 * min(cols[-1][1] - cols[-1][0], s.x1 - s.x0):
            cols[-1][1] = max(cols[-1][1], s.x1)
        else:
            cols.append([s.x0, s.x1])
    for r in rows:
        hit = [_col_of(s, cols) for s in r if s.values]
        if len(hit) != len(set(hit)):
            return None
    return cols


def _col_of(s: Seg, cols) -> int:
    return max(range(len(cols)), key=lambda i: _overlap(cols[i][0], cols[i][1], s.x0, s.x1))


def _split_header(s: Seg, cols) -> list[Seg]:
    """열 간격이 좁아 붙어 버린 머리글을 열 경계에서 나눈다. 나눈 조각이 저마다 자기 열 위에 있을 때만."""
    on = [i for i, c in enumerate(cols) if _overlap(c[0], c[1], s.x0, s.x1) > 0]
    if len(on) < 2 or len(s.words) < 2:
        return [s]
    mids = [(cols[a][1] + cols[b][0]) / 2 for a, b in zip(on, on[1:])]
    if any(w["x0"] < m - 1 and w["x1"] > m + 1 and min(m - w["x0"], w["x1"] - m) > 0.35 * (w["x1"] - w["x0"])
           for w in s.words for m in mids):
        return [s]                                               # 경계 한가운데를 지나는 단어 → 여러 열에 걸친 머리글
    parts: list[list[dict]] = [[] for _ in on]
    for w in s.words:
        c = (w["x0"] + w["x1"]) / 2
        parts[sum(c > m for m in mids)].append(w)
    if not all(parts):
        return [s]
    out = []
    for i, ws in zip(on, parts):
        x0, x1 = min(w["x0"] for w in ws), max(w["x1"] for w in ws)
        if _overlap(cols[i][0], cols[i][1], x0, x1) < 0.4 * min(x1 - x0, cols[i][1] - cols[i][0]):
            return [s]
        out.append(Seg(" ".join(w["text"] for w in ws), x0, x1, s.top, s.bottom, s.size, words=ws))
    # 조각 사이 간격이 보통 띄어쓰기보다 넓지 않으면 한 문장일 수 있다
    gaps = [b.x0 - a.x1 for a, b in zip(out, out[1:])]
    inner = [b["x0"] - a["x1"] for ws in parts for a, b in zip(ws, ws[1:])]
    return out if min(gaps) > 1.25 * max(inner, default=0.2 * s.size) or min(gaps) > 0.5 * s.size else [s]


def _header_cols(s: Seg, cols, rules) -> list[int]:
    """머리글 칸이 가리키는 열. 바로 아래 가로줄이 여러 열에 걸치면 그 열 전부."""
    for x0, x1, y in rules:
        if s.bottom - 1 <= y <= s.bottom + 1.2 * s.size and x0 <= s.x0 + 3 and x1 >= s.x1 - 3:
            under = [i for i, c in enumerate(cols) if x0 - 3 <= (c[0] + c[1]) / 2 <= x1 + 3]
            if 1 < len(under) < len(cols):
                return under
    direct = [i for i, c in enumerate(cols) if _overlap(c[0], c[1], s.x0, s.x1) > 0]
    if direct:
        return direct
    best = min(range(len(cols)), key=lambda i: abs((cols[i][0] + cols[i][1]) / 2 - s.mid))
    width = max(cols[best][1] - cols[best][0], 20)
    return [best] if abs((cols[best][0] + cols[best][1]) / 2 - s.mid) < width else []


def _join(parts) -> str:
    return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


def find_tables(data: bytes, max_pages: int = 60) -> tuple[list[Table], list[str]]:
    """(표 목록, 경고)."""
    import pdfplumber
    tables, warns = [], []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        glyph, unsure = broken_pm(" ".join((p.extract_text() or "") for p in pdf.pages[:max_pages]))
        for p in pdf.pages[:max_pages]:
            _mend(p, glyph)
        if unsure:
            warns.append("이 PDF는 숫자 사이의 기호 하나를 글자로 읽을 수 없습니다(±로 보이지만 확실하지 않음). 표는 직접 확인하세요.")
        texts = " ".join((p.extract_text() or "") for p in pdf.pages[:max_pages])
        six = bool(MEAN_SIX.search(texts)) and "±" not in texts
        below = _caption_side([p for p in pdf.pages[:max_pages] if "±" in (p.extract_text() or "")])
        for no, page in enumerate(pdf.pages[:max_pages], 1):
            sideways = sum(1 for c in page.chars if not c.get("upright", True))
            if sideways > 0.5 * max(len(page.chars), 1) and sideways > 200:
                got = _sideways(data, no, six, glyph)
                tables += got
                if not got and CAPTION.search(page.extract_text() or "") is None and "elbaT" in re.sub(r"\s", "", page.extract_text() or ""):
                    warns.append(f"{no}쪽: 옆으로 누운 표를 읽지 못했습니다. 직접 확인하세요.")
                continue
            tables += _page_tables(page, no, six, below)
    if glyph:
        for t in tables:
            t.flags.append("이 PDF는 ± 기호의 글꼴이 깨져 있습니다. 숫자를 원본과 꼭 대조하세요")
    if len(texts.strip()) < 200:
        warns.append("글자가 없는(스캔) PDF라 표를 읽지 못합니다. 직접 입력하세요.")
    return tables, warns


def _sideways(data: bytes, no: int, six: bool, glyph: str = "") -> list[Table]:
    """옆으로 누운 쪽을 바로 세워 읽는다."""
    import pdfplumber
    from pypdf import PdfReader, PdfWriter
    for deg in (90, 270):
        w = PdfWriter()
        w.add_page(PdfReader(io.BytesIO(data)).pages[no - 1])
        w.pages[0].rotate(deg)
        buf = io.BytesIO()
        w.write(buf)
        with pdfplumber.open(io.BytesIO(buf.getvalue())) as pdf:
            page = _mend(pdf.pages[0], glyph)
            chars = [c for c in page.chars if c.get("upright", True)]
            line = sorted(chars, key=lambda c: (round(c["top"]), c["x0"]))[:4000]
            if len(chars) < 0.5 * len(page.chars) or "Table" not in "".join(c["text"] for c in line).replace("TABLE", "Table"):
                continue                                         # 거꾸로 섰으면 'Table'이 읽히지 않는다
            out = _page_tables(page, no, six)
            for t in out:
                t.rotate = deg
            if out:
                return out
    return []


def _captions(lines, mid, no) -> list[dict]:
    caps = []
    for li, line in enumerate(lines):
        for wi, w in enumerate(line):
            word = w["text"]
            if word == "T" and wi + 1 < len(line) and line[wi + 1]["text"].upper().startswith("ABLE"):     # 작은 대문자
                word = "TABLE"
            if not re.match(r"^(Table|TABLE|Supplementary)", word) or (wi and w["x0"] - line[wi - 1]["x1"] < 10):
                continue
            side = line[wi:]
            for k in range(1, len(side)):                       # 두 단 사이 여백에서 끊는다
                if side[k]["x0"] - side[k - 1]["x1"] > 10 and side[k]["x0"] > mid - 5 and w["x0"] < mid - 40:
                    side = side[:k]
                    break
            text = re.sub(r"^T ABLE", "TABLE", " ".join(x["text"] for x in side))
            m = CAPTION.match(text)
            if m and not _MENTION.match(text):
                caps.append({"li": li, "x0": w["x0"], "x1": side[-1]["x1"], "name": m.group(1), "top": w["top"],
                             "words": side, "size": w["size"]})
            else:
                DEBUG.append(f"p{no} 제목 아님: {text[:60]}")
    return caps


_MENTION = re.compile(r"^\w+\s*\w+\s*(?:[,;)]|(?:shows?|presents?|summari[sz]es|lists?|and|indicates?|illustrates?|displays?|"
                      r"reports?|provides?|describes?|contains?|demonstrates?|in|were|was|are|is|also)\b)")
_NUMERIC = re.compile(rf"{PM}|^\(?[-−]?\d+[.·]\d+\)?")


def _spills(block, x0, mid) -> bool:
    """제목 쪽 반쪽에 숫자가 있는 줄의 절반 이상에서 반대쪽에도 숫자가 이어지면 전체 폭 표."""
    both = one = 0
    for ln in block:
        pm = [w["x0"] for w in ln if _NUMERIC.search(w["text"])]
        here = [x for x in pm if (x < mid) == (x0 < mid - 30)]
        if here:
            one += 1
            both += len(here) < len(pm)
    return one > 0 and both >= 0.5 * one


def _region(c: dict, caps, lines, rules, mid, width, height) -> tuple[float, float, float, float, bool]:
    """이 제목이 가리키는 표가 있을 가로·세로 범위 (left, right, 위, 아래, 옆 제목?)."""
    x0, x1, top = c["x0"], c["x1"], c["top"]
    if x0 > mid - 30:                                            # 제목이 표 오른쪽에 놓인 학술지
        for a, b, y in rules:
            if a < mid - 30 and mid < b <= x0 + 5 and top - 20 <= y <= top + 80:
                nxt = min((o["top"] for o in caps if o["top"] > top + 20), default=height)
                return 0, x0 - 2, top - 20, nxt - 8, True
    nxt = min((o["top"] for o in caps if o["top"] > top + 3), default=height)
    near = abs((x0 + x1) / 2 - mid) < 25
    # 다른 표·쪽 장식의 가로줄에 속지 않게: 제목과 같은 곳에서 시작하거나(왼쪽 정렬) 제목이 가운데 놓인 경우만
    wide = any(a < mid - 30 and b > mid + 30 and (a <= x0 + 40 if x0 < mid - 30 else near)
               for a, b, y in rules if top < y < min(top + 260, nxt)) or (x0 < mid - 30 and x1 > mid + 30)
    beside = any(o is not c and abs(o["top"] - top) < 60 and (o["x0"] > mid - 30) != (x0 > mid - 30) for o in caps)
    if not wide and not beside and (x0 < mid - 30 or near):      # 제목은 짧아도 값이 가운데 너머까지 이어지는 표
        wide = _spills(_cut(lines, 0, width, top - 1, nxt)[:40], x0, mid)
    left, right = (0, width) if wide else (0, mid + 4) if x0 < mid - 30 else (mid - 6, width)
    stop = min((o["top"] for o in caps if o["top"] > top + 3 and left - 2 <= o["x0"] <= right), default=height)
    return left, right, top - 1, stop, False


def _cut(lines, left, right, y0, y1) -> list[list[dict]]:
    out = []
    for ln in lines:
        ws = [w for w in ln if w["x0"] >= left - 1 and w["x1"] <= right + 1]
        if ws and y0 <= min(w["top"] for w in ws) < y1 - 1:
            out.append(ws)
    return out


def _above(c: dict, caps, lines, rules, mid, width) -> list[list[dict]]:
    """제목이 표 아래에 놓인 학술지: 제목 바로 위에 이어진 표 줄(본문 문장이 나오면 거기서 끊는다)."""
    prev = max((o["top"] for o in caps if o["top"] < c["top"] - 3 and abs(o["x0"] - c["x0"]) < 60), default=0)
    wide = c["x1"] > mid + 30 or any(a <= c["x0"] + 40 and a < mid - 30 and b > mid + 30 and c["top"] - 400 < y < c["top"] for a, b, y in rules)
    wide = wide or c["x0"] < mid - 30 and _spills(_cut(lines, 0, width, max(prev, c["top"] - 250), c["top"]), c["x0"], mid)
    left, right = (0, width) if wide or c["x0"] > mid - 30 and abs((c["x0"] + c["x1"]) / 2 - mid) < 25 else \
        (0, mid + 4) if c["x0"] < mid - 30 else (mid - 6, width)
    block = _cut(lines, left, right, prev, c["top"])
    out, seen = [], False
    for ws in reversed(block):
        segs = _segments(ws, VALUE)
        if any(s.values for s in segs):
            seen = True
        elif len(segs) == 1 and len(segs[0].text) > (70 if seen else 200):
            break
        out.append(ws)
        if len(out) > 70:
            break
    return out[::-1] if seen else []


def _page_tables(page, no: int, six: bool, below: bool = False) -> list[Table]:
    """below=True: 제목이 표 아래에 있는 학술지."""
    lines = _fold(_lines(page))
    if not lines:
        return []
    width, height = float(page.width), float(page.height)
    mid = width / 2
    rules = [(e["x0"], e["x1"], e["top"]) for e in page.edges if e["orientation"] == "h" and e["x1"] - e["x0"] > 15]
    caps = _captions(lines, mid, no)
    out = []
    for c in caps:
        if below:
            sub = _above(c, caps, lines, rules, mid, width)
            if not sub:
                continue
            t = _build([c["words"]] + sub, c["name"], no, rules, six)
        else:
            left, right, y0, y1, side = _region(c, caps, lines, rules, mid, width, height)
            sub = _cut(lines, left, right, y0, y1)
            if side:
                sub = [c["words"]] + sub
            t = _build(sub, c["name"], no, rules, six)
        if t is not None:
            if below or side:                                    # 제목의 나머지 줄(SD/SEM·n 설명이 여기 있다)
                rest = []
                for ln in lines[c["li"] + 1:c["li"] + 25]:
                    ws = [w for w in ln if w["x0"] >= c["x0"] - 3 and (w["x1"] <= width if below else True)]
                    if not ws or min(w["top"] for w in ws) - (rest[-1][0]["bottom"] if rest else c["words"][0]["bottom"]) > 1.2 * c["size"] \
                            or max(w["size"] for w in ws) > c["size"] + 0.6:
                        break
                    rest.append(ws)
                t.caption = _join([t.caption] + [w["text"] for ws in rest for w in ws])[:1200]
            out.append(t)
    return out


def _caption_side(pages) -> bool:
    """논문 전체에서 표 제목이 표 아래에 놓이는가. 위아래 중 한쪽에만 값이 있는 제목으로 센다."""
    up = down = 0
    for page in pages:
        lines = _fold(_lines(page))
        width, mid = float(page.width), float(page.width) / 2
        rules = [(e["x0"], e["x1"], e["top"]) for e in page.edges if e["orientation"] == "h" and e["x1"] - e["x0"] > 15]
        caps = _captions(lines, mid, 0)
        for c in caps:
            left, right, y0, y1, side = _region(c, caps, lines, rules, mid, width, float(page.height))
            under = side or any(g.values for ln in _cut(lines, left, right, c["words"][0]["bottom"] - 1, y1)
                                for g in _segments(ln, VALUE))
            over = bool(_above(c, caps, lines, rules, mid, width))
            up += under and not over
            down += over and not under
    return down > up


def _build(lines, name, no, rules, six) -> Table | None:
    if not lines:
        return None
    plain = [" ".join(w["text"] for w in ln) for ln in lines]
    head_text = " ".join(plain[:60])
    value_re = VALUE
    rows = [_segments(ln, value_re) for ln in lines]
    flags = []
    if not any(s.values for r in rows for s in r):
        if MEAN_PAREN.search(head_text):
            value_re = PAREN
        elif six:
            value_re = SIX
            flags.append("이 PDF는 ± 기호가 6으로 저장돼 있습니다. 숫자를 원본과 꼭 대조하세요")
        else:
            DEBUG.append(f"p{no} 표{name}: ± 없음 · {len(lines)}줄 · {plain[0][:50]}")
            return None
        rows = [_segments(ln, value_re) for ln in lines]
    vi = [i for i, r in enumerate(rows) if any(s.values for s in r)]
    if not vi:
        return None
    first, last = vi[0], vi[0]
    if first > 30:                                               # 캡션과 너무 멀다 → 본문에서 표를 언급한 줄
        DEBUG.append(f"p{no} 표{name}: 첫 값이 {first}줄 뒤")
        return None
    for i in vi[1:]:                                             # 값 없는 줄이 5줄 넘게 이어지면 표가 끝난 것
        gap = [r for r in rows[last + 1:i]]
        prose = sum(1 for r in gap if len(r) == 1 and len(r[0].text) > 60)
        if i - last > 6 or prose >= 2:
            break
        last = i
    body = rows[first:last + 1]
    cols = _columns(body)
    if cols is None:
        return Table(no, name, plain[0][:400], "", [], [], _bbox(lines[:last + 1]),
                     ["열을 구분하지 못해 값을 읽지 않았습니다. 원본을 보고 직접 입력하세요"])
    xl = cols[0][0]
    # 캡션(표 이름 줄부터 머리글 전까지) / 머리글
    h0 = 1
    while h0 < first and not _is_header(rows[h0], cols, xl):
        h0 += 1
    caption = _join(plain[:h0])
    h1 = next((i for i in range(h0 + 1, first) if _is_data(rows[i], cols, xl)), first)     # ± 없는 값 줄부터는 머리글이 아니다
    headers = _headers(rows[h0:h1], cols, rules, xl)
    stub_head = _join(s.text for r in rows[h0:h1] for s in r if s.x1 < xl - 2 and not _overlaps_any(s, cols))
    y = [min(s.top for s in r) for r in body]
    pitch = [b - a for a, b in zip([v for v, r in zip(y, body) if any(s.values for s in r)],
                                   [v for v, r in zip(y, body) if any(s.values for s in r)][1:])]
    pitch = sorted(pitch)[len(pitch) // 2] if pitch else 0
    out_rows, section, pending, cur_headers = [], "", [], None
    lx = _label_x(body, xl)
    for k, r in enumerate(body):
        vals = [s for s in r if s.values]
        rest = [s for s in r if not s.values]
        labels = [s for s in rest if s.mid < xl]
        outer = [s for s in labels if s.x1 < lx - 1]             # 이름 칸보다 왼쪽: 묶음 이름이거나 옆에 붙은 표 제목
        labels = [s for s in labels if s not in outer]
        if not vals:
            over = [s for s in rest if s.mid >= xl and not MARKS_ONLY.fullmatch(s.text)]
            if len(over) >= max(2, len(cols) / 2) and not any(re.match(r"[<>=≤≥~\s]*[-−]?[\d.]", s.text)
                                                               for s in over):
                cur_headers = _headers([r], cols, rules, xl)     # 표 중간에 새 머리글
                section, pending = _join(s.text for s in labels), []
            elif labels:
                txt = _join(s.text for s in labels)
                if MARKS_ONLY.fullmatch(txt):
                    continue
                if over:                                         # ± 없는 값 줄(중앙값 등)의 이름을 다음 행에 붙이지 않는다
                    pending = []
                    continue
                prev = out_rows[-1] if out_rows and k and any(s.values for s in body[k - 1]) else None
                nxt = body[k + 1] if k + 1 < len(body) else []
                nxt_named = any(s.values for s in nxt) and any(not s.values and s.mid < xl for s in nxt)
                close = pitch and y[k] - y[k - 1] < 0.85 * pitch if k else False
                if prev is not None and nxt_named and (prev.label.endswith("-") or re.match(r"^[a-z(\[/%]", txt) or close):
                    glue = "" if prev.label.endswith("-") else " "           # 앞 행 이름이 다음 줄로 이어짐
                    prev.label = (prev.label.rstrip("-") if glue == "" else prev.label) + glue + txt
                else:
                    pending.append(txt)
            continue
        label = _join(s.text for s in labels[:1])
        texts = {i: s.text for i, s in enumerate(labels[1:])}
        row_flag_join = bool(pending) and (not label or re.match(r"^[a-z(\[/]", label))
        if row_flag_join:
            label = _join([pending.pop(), label])
        if pending:
            section, pending = _join(pending), []
        if outer:
            section = _join(s.text for s in outer)
        cells = {}
        for s in vals:
            m = s.values[0]
            cells[_col_of(s, cols)] = Cell(s.text, to_float(m.group(1)), abs(to_float(m.group(2))), m.group(1).strip(),
                                           m.group(2).strip(), (s.x0, s.top, s.x1, s.bottom), any(w.get("two") for w in s.words))
        out_rows.append(Row(section, label, cells, texts, cur_headers))
    # 마지막 행 이름이 다음 줄로 이어지는 경우는 notes에 섞일 수 있으므로 이름이 빈 행만 표시한다
    if any(not r.label for r in out_rows):
        flags.append("이름을 읽지 못한 행이 있습니다")
    if len(set(headers)) < len(headers) or not all(headers):
        flags.append("열 머리글이 비었거나 겹칩니다. 어느 군인지 원본에서 확인하세요")
    if any(len(h) > 60 or re.search(r"±\s*\d|[pP]\s*[<≤=]|\w\.\s+[A-Z]", h) for h in headers):
        flags.append("열 머리글에 다른 글이 섞였습니다. 어느 군인지 원본에서 확인하세요")
    size = max((s.size for r in body for s in r), default=8)
    notes = []
    for r, text in list(zip(rows, plain))[last + 1:last + 13]:
        if min(s.size for s in r) > size + 0.4 or CAPTION.match(text):
            break
        notes.append(text)
    return Table(no, name, caption, _join(notes)[:1500], headers, out_rows, _bbox(lines[:last + 1 + min(len(notes), 4)]), flags,
                 stub_head)


def _label_x(body, xl) -> float:
    """행 이름 칸이 시작하는 x. 왼쪽 글자 칸이 여러 줄로 서 있으면 거의 모든 값 줄에 있는 것 중 가장 왼쪽."""
    vrows = [[s for s in r if not s.values and s.mid < xl] for r in body if any(s.values for s in r)]
    bands: list[list[float]] = []
    for s in sorted((s for r in vrows for s in r), key=lambda s: s.x0):
        if bands and s.x0 < bands[-1][1]:
            bands[-1][1] = max(bands[-1][1], s.x1)
        else:
            bands.append([s.x0, s.x1])
    for a, b in bands:
        if sum(any(a <= s.mid <= b for s in r) for r in vrows) >= 0.8 * len(vrows):
            return a
    return 0.0


def _overlaps_any(s, cols) -> bool:
    return any(_overlap(c[0], c[1], s.x0, s.x1) > 0 for c in cols)


def _is_header(r: list[Seg], cols, xl) -> bool:
    """값 열 위에 놓인 짧은 칸들이 있는 줄. 긴 문장(캡션 이어짐)은 아니다."""
    if len(r) == 1 and len(_split_header(r[0], cols)) == 1:
        if len(r[0].text) > 45 or r[0].x0 < xl - 5 and r[0].x1 > cols[0][1]:
            return False
    return any(s.x1 >= xl for s in r)


MARKS_ONLY = re.compile(r"[\W_]*(?:[a-e]{1,4}(?:[,\s]+[a-e]{1,4})*)?[\W_]*")


def _headers(hrows, cols, rules, xl) -> list[str]:
    parts: list[list[str]] = [[] for _ in cols]
    for k, r in enumerate(hrows):
        segs = [p for s in r if s.x1 >= xl - 2 or _overlaps_any(s, cols) for p in _split_header(s, cols)
                if not MARKS_ONLY.fullmatch(p.text) and len(p.text) <= 70]           # 긴 문장은 제목의 뒷부분
        where = [_header_cols(s, cols, rules) for s in segs]
        direct = [{i for i, c in enumerate(cols) if _overlap(c[0], c[1], s.x0, s.x1) > 0} for s in segs]
        for j, w in enumerate(where):                            # 옆 칸에 제 머리글이 있는 열까지 차지하지 않는다
            others = set().union(*(d for q, d in enumerate(direct) if q != j)) if len(segs) > 1 else set()
            if len(w) > 1 and direct[j] and others & set(w):
                where[j] = sorted(direct[j])
        if len(segs) == 1 and len(where[0]) < len(cols) and len(cols) > 2 and k + 1 < len(hrows) \
                and abs(segs[0].mid - (cols[0][0] + cols[-1][1]) / 2) < 0.12 * (cols[-1][1] - cols[0][0]):
            low = _headers(hrows[k + 1:], cols, rules, xl)       # 표 가운데 놓인 머리글 하나('Groups')는 모든 열에
            if all(low) and len(set(low)) == len(low):
                where = [list(range(len(cols)))]
        chunk = len(cols) // len(segs) if segs else 0
        # 묶음 머리글(가로줄 없음): 아래 머리글이 같은 순서로 되풀이되면 열을 똑같이 나눈다. 가운데가 맞을 때만
        if 1 < len(segs) < len(cols) and len(cols) % len(segs) == 0 and all(len(w) <= 1 for w in where) and k + 1 < len(hrows):
            low = _headers(hrows[k + 1:], cols, rules, xl)
            if all(low) and all(low[i] == low[i % chunk] for i in range(len(cols))):
                spans = [(cols[j * chunk][0], cols[(j + 1) * chunk - 1][1]) for j in range(len(segs))]
                if all(a - 3 <= s.mid <= b + 3 for s, (a, b) in zip(segs, spans)):
                    where = [list(range(j * chunk, (j + 1) * chunk)) for j in range(len(segs))]
        for s, w in zip(segs, where):
            for i in w:
                parts[i].append(s.text)
    return [_join(p) for p in parts]


def _is_data(r: list[Seg], cols, xl) -> bool:
    """± 가 없는 값 줄(범위·p값·점수). 이름이 있고 열 위 칸이 대부분 숫자. n을 적은 줄은 머리글로 본다."""
    over = [s for s in r if s.mid >= xl - 2]
    label = _join(s.text for s in r if s.mid < xl - 2)
    num = [s for s in over if re.fullmatch(r"[<>=≤≥~\s]*[-−]?[\d.,]+(?:\s*[-–−]\s*[\d.,]+)?\s*%?[\W a-e]*", s.text)]
    return bool(label) and len(over) >= 2 and len(num) >= 0.6 * len(over) \
        and not re.match(r"^(n\b|no\.?\b|number|sample|dose|dosage|day|week|time)", label, re.I)


def _bbox(lines) -> tuple:
    ws = [w for ln in lines for w in ln]
    return (min(w["x0"] for w in ws), min(w["top"] for w in ws), max(w["x1"] for w in ws), max(w["bottom"] for w in ws))


# ---------------------------------------------------------------------------
# 원본 대조: 그림으로 다시 읽기(OCR), 화면에 보여 줄 표 그림
# ---------------------------------------------------------------------------
def render(data: bytes, page: int, bbox: tuple, marks: list[tuple] = (), scale: float = 2.2, pad: float = 8, rotate: int = 0):
    """표 부분 그림(PIL). marks: [(bbox, 색)] 칸에 네모를 친다."""
    import pypdfium2 as pdfium
    from PIL import ImageDraw
    im = pdfium.PdfDocument(data)[page - 1].render(scale=scale, rotation=rotate).to_pil().convert("RGB")
    d = ImageDraw.Draw(im)
    for (x0, t, x1, b), color in marks:
        d.rectangle([(x0 - 2) * scale, (t - 1.5) * scale, (x1 + 2) * scale, (b + 1.5) * scale], outline=color, width=3)
    x0, t, x1, b = bbox
    return im.crop((max(0, int((x0 - pad) * scale)), max(0, int((t - pad) * scale)),
                    min(im.width, int((x1 + pad) * scale)), min(im.height, int((b + pad) * scale))))


def ocr_check(data: bytes, page: int, cells: list[Cell], rotate: int = 0) -> list[str]:
    """PDF에 저장된 글자와 눈에 보이는 글자가 같은지 그림에서 다시 읽어 비교: 'same' | 'diff' | 'unread'."""
    try:
        import pypdfium2 as pdfium
        import pytesseract
        scale = 5.0
        im = pdfium.PdfDocument(data)[page - 1].render(scale=scale, rotation=rotate).to_pil().convert("L")
    except Exception:
        return ["unread"] * len(cells)
    from PIL import ImageOps
    out = []
    for c in cells:
        x0, t, x1, b = c.bbox
        crop = ImageOps.expand(im.crop((int((x0 - 2) * scale), int((t - 1.5) * scale), int((x1 + 2) * scale),
                                        int((b + 1.5) * scale))), 20, 255)
        try:
            text = pytesseract.image_to_string(crop, config="--psm 6" if c.two_lines else "--psm 7")
        except Exception:
            out.append("unread")
            continue
        out.append(_same_numbers(text, c))
    return out


def _same_numbers(text: str, c: Cell) -> str:
    norm = lambda s: re.sub(r"[^\d.]", "", s.replace("·", ".").replace(",", ""))  # noqa: E731
    t = re.sub(r"\s", "", text).replace("·", ".").replace(",", "").replace("O", "0").replace("l", "1")
    a, b = norm(c.mean_text), norm(c.disp_text)
    if not re.search(r"\d", t):
        return "unread"
    i = t.find(a)
    return "same" if i >= 0 and t.find(b, i + len(a)) >= 0 else "diff"
