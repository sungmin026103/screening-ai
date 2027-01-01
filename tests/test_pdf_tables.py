"""표 읽기 엔진: 모든 열, 위첨자, 묶음 머리글, 이어진 행 이름, 누운 표, 오래된 ± 글꼴, 구분 불가 표."""
import io

import pytest

import pdf_tables as T

canvas = pytest.importorskip("reportlab.pdfgen.canvas")
from reportlab.lib.pagesizes import A4  # noqa: E402

X = [230, 310, 390, 470]


def make(rows, heads=("HU", "HU+AX", "HU", "HU+AX"), spans=("Male", "Female"), caption="Table 2. Muscle weight.", rot=False,
         notes="Values are means ± SEM, n = 6 per group.", sup=False, wrap="", xs=X, rule=False, right_text=False):
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=A4)
    if rot:
        c.translate(A4[0], 0)
        c.rotate(90)
    H = A4[0] if rot else A4[1]

    def t(x, y, s, sz=8, ctr=False):
        c.setFont("Helvetica", sz)
        (c.drawCentredString if ctr else c.drawString)(x, H - y, s)
    t(60, 80, caption)
    for i, h in enumerate(spans):
        k = len(xs) // len(spans)
        t(sum(xs[i * k:(i + 1) * k]) / k, 95, h, ctr=True)
    for x, h in zip(xs, heads):
        t(x, 106, h, ctr=True)
    if rule:
        c.line(60, H - 110, 520, H - 110)
    y = 120
    for label, vals in rows:
        t(60, y, label)
        for x, v in zip(xs, vals):
            t(x, y, v, ctr=True)
            if sup:
                c.setFont("Helvetica", 5)
                c.drawString(x + 24, H - y + 3, "1")
        y += 16
    if wrap:
        t(60, y - 7, wrap)
    t(60, y + 14, notes, 7)
    t(60, y + 200, "Body text goes here and goes on and on for a while in this paper.", 10)
    c.showPage()
    c.save()
    return b.getvalue()


ROWS = [("Soleus weight (mg)", ["45.0 ± 8.02", "53.6 ± 6.71", "40.1 ± 5.5", "50.2 ± 4.4"]),
        ("Body weight", ["200 ± 10", "1,210 ± 11", "−1.5 ± 0.9", "155 ± 8"])]


def one(data):
    ts, warns = T.find_tables(data)
    assert len(ts) == 1, (ts, warns)
    return ts[0]


@pytest.mark.parametrize("rot", [False, True])
@pytest.mark.parametrize("rule", [False, True])
def test_reads_every_column_with_spanning_headers(rot, rule):
    t = one(make(ROWS, rot=rot, rule=rule))
    assert t.headers == ["Male HU", "Male HU+AX", "Female HU", "Female HU+AX"] and not t.flags
    assert [[c.raw for c in r.cells.values()] for r in t.rows] == [[x.replace("−", "-") for x in v] for _, v in ROWS]
    assert t.rows[1].cells[1].mean == 1210 and t.rows[1].cells[2].mean == -1.5 and t.rows[1].cells[2].disp == 0.9
    assert "n = 6" in t.notes and bool(t.rotate) == rot


def test_superscript_footnote_digit_is_not_glued_to_the_number():
    t = one(make(ROWS, sup=True))
    assert t.rows[0].cells[0].disp == 8.02 and t.rows[1].cells[0].disp == 10


def test_wrapped_row_name():
    data = make([ROWS[0], ("Gastrocnemius", ROWS[1][1])], wrap="muscle weight (g)")
    assert T.find_tables(data)[0][0].rows[1].label.startswith("Gastrocnemius")


def test_old_font_where_plus_minus_is_six():
    rows = [(a, [v.replace("±", "6").replace("−", "-") for v in b]) for a, b in ROWS]
    t = one(make(rows, notes="Values are means 6 SEM, n = 6 per group."))
    assert t.rows[0].cells[0].mean == 45 and t.rows[0].cells[0].disp == 8.02 and any("6으로" in f for f in t.flags)


def test_unseparable_columns_give_no_numbers():
    t = one(make([("A", ["1.0 ± 0.1", "", "2.0 ± 0.2"]), ("B", ["", "3.0 ± 0.3", ""])], xs=[230, 251, 272],
                 heads=("a", "", "b"), spans=()))
    assert not t.rows and t.flags


def test_body_text_is_not_a_table():
    assert T.find_tables(make([], notes="Table 2 shows that weight was 5.0 ± 0.3 g in rats fed the diet for a long time here."))[0] == []


def test_mean_paren_only_when_declared():
    rows = [("Weight", ["45.0 (8.0)", "53.6 (6.7)"])]
    kw = dict(xs=X[:2], heads=("C", "T"), spans=())
    assert one(make(rows, notes="Values are mean (SD).", **kw)).rows[0].cells[1].disp == 6.7
    assert T.find_tables(make(rows, notes="Values are median (IQR).", **kw))[0] == []


def test_ocr_agrees_and_detects_mismatch():
    pytest.importorskip("pytesseract")
    import shutil
    if not shutil.which("tesseract"):
        pytest.skip("tesseract 없음")
    data = make(ROWS)
    t = one(data)
    cells = list(t.rows[0].cells.values())
    assert T.ocr_check(data, 1, cells) == ["same"] * 4
    cells[0].disp_text = "3.02"
    assert T.ocr_check(data, 1, cells)[0] == "diff"


def test_range_after_value_is_ignored_and_n_kept_in_raw():
    rows = [("Weight", ["45.0 ± 8.0 (40–60)", "53.6 ± 6.7 (n=5)"])]
    c = one(make(rows, xs=X[:2], heads=("C", "T"), spans=())).rows[0].cells
    assert (c[0].mean, c[0].disp, c[1].disp) == (45, 8, 6.7) and "n=5" in c[1].raw


def test_sentence_starting_with_table_is_not_a_caption():
    assert T.find_tables(make(ROWS, caption="Table 2 shows the muscle weight of all groups"))[0] == []


def _two_tables(below):
    """표 두 개. below면 제목이 표 아래: 표 1 제목 밑에 표 2 값이 온다."""
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=A4)
    H, y = A4[1], 80

    def t(x, y, s, sz=8):
        c.setFont("Helvetica", sz)
        c.drawString(x, H - y, s)
    for k, (cap, label, v) in enumerate((("Table 1. Weights. Values are mean ± SD (n = 8).", "Weight", ["10.0 ± 1.0", "12.0 ± 1.1"]),
                                         ("Table 2. Lipids. Values are mean ± SEM (n = 5).", "TG", ["80.0 ± 3.0", "60.0 ± 2.0"]))):
        if not below:
            t(60, y, cap)
            y += 14
        for x, h in ((230, "HFD"), (390, "HFD+X")):
            t(x, y, h)
        for i in range(3):
            y += 13
            t(60, y, f"{label} {i}")
            for x, q in zip((220, 385), v):
                t(x, y, q)
        y += 14
        if below:
            t(60, y, cap)
        y += 40
    c.save()
    return b.getvalue()


@pytest.mark.parametrize("below", [False, True])
def test_caption_position_never_swaps_tables(below):
    ts, _ = T.find_tables(_two_tables(below))
    got = {t.name: (t.rows[0].label, t.rows[0].cells[1].mean, "SEM" in t.caption + t.notes) for t in ts}
    assert got == {"1": ("Weight 0", 12.0, False), "2": ("TG 0", 60.0, True)}


def test_median_row_inside_a_table_is_not_a_new_header():
    rows = [ROWS[0], ("Atria", ["0.07 (0.06–0.09)", "0.11 (0.10–0.12)", "0.10 (0.08–0.12)", "0.10 (0.09–0.11)"]), ROWS[1]]
    t = one(make(rows))
    assert [r.headers for r in t.rows] == [None, None] and t.rows[1].label == "Body weight"


def stacked(rows, style="under", label="top"):
    """평균과 ±오차가 위아래 두 줄인 표. style: under='12.3'/'± 0.4', tail='12.3 ±'/'0.4'. label: 이름이 놓인 줄."""
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=A4)
    c.setFont("Helvetica", 8)
    c.drawString(60, 760, "Table 2. Muscle weight. Values are mean ± SEM.")
    for x, h in zip(X, ("CON", "HU", "AX1", "AX2")):
        c.drawCentredString(x, 744, h)
    y = 728
    for name, vals in rows:
        c.drawString(60, y - (5 if label == "middle" else 0), name)
        for x, v in zip(X, vals):
            m, d = v.split(" ± ")
            c.drawCentredString(x, y, m + (" ±" if style == "tail" else ""))
            c.drawCentredString(x, y - 10, d if style == "tail" else "± " + d)
        y -= 26
    c.drawString(60, y - 10, "n = 8 rats per group.")
    c.showPage()
    c.save()
    return b.getvalue()


TWO = [("Soleus (mg)", ["45.0 ± 8.02", "53.6 ± 6.71", "40.1 ± 5.5", "50.2 ± 4.4"]), ("Plantaris (mg)", ["200 ± 10", "210 ± 11", "190 ± 9", "155 ± 8"]),
       ("Body weight (g)", ["300 ± 12", "310 ± 13", "320 ± 14", "330 ± 15"])]


@pytest.mark.parametrize("style", ["under", "tail"])
@pytest.mark.parametrize("label", ["top", "middle"])
def test_mean_and_error_on_two_lines(style, label):
    t = one(stacked(TWO, style, label))
    assert t.headers == ["CON", "HU", "AX1", "AX2"]
    assert [(r.label, [c.raw for c in r.cells.values()]) for r in t.rows] == TWO
    assert all(c.two_lines for r in t.rows for c in r.cells.values())
    if label == "top" and style == "under":
        pytest.importorskip("pytesseract")
        assert "diff" not in T.ocr_check(stacked(TWO), 1, list(t.rows[0].cells.values()))


def test_two_lines_that_do_not_pair_give_no_numbers():
    """오차 줄의 칸이 위 숫자와 짝이 안 맞으면 추측하지 않는다."""
    w = lambda text, x, top: {"text": text, "x0": x, "x1": x + 20, "top": top, "bottom": top + 8, "size": 8}  # noqa: E731
    lines = [[w("12.3", 100, 10), w("14.1", 200, 10)], [w("±0.4", 100, 20), w("±0.5", 300, 20)]]
    assert T._fold([list(x) for x in lines]) == lines


def test_broken_plus_minus_glyph():
    txt = "Values are mean (cid:6) SEM. 12.3 (cid:6) 0.4 14.1 (cid:6) 0.5 9.9 (cid:6) 0.2"
    assert T.broken_pm(txt) == ("(cid:6)", False)
    assert T.broken_pm(txt.replace("mean (cid:6) SEM", "ages")) == ("", False)            # 근거가 없으면 ±라고 하지 않는다
    assert T.broken_pm("12 (cid:2) 14 " * 6) == ("", True)
    assert T.broken_pm("Values are mean ± SEM 12.3 ± 0.4 " * 5) == ("", False)


def test_table_with_broken_glyph_is_read_and_flagged(monkeypatch):
    """글꼴이 깨진 PDF 흉내: 모든 ±가 (cid:6)으로 나온다."""
    import pdfplumber
    real = pdfplumber.page.Page.chars.fget

    def chars(self):
        got = real(self)
        if not getattr(self, "_broken", False):
            self._broken = True
            for c in got:
                c["text"] = "(cid:6)" if c["text"] == "±" else c["text"]
        return got
    monkeypatch.setattr(pdfplumber.page.Page, "chars", property(chars))
    t = one(make(ROWS))
    assert [c.raw for c in t.rows[0].cells.values()] == ROWS[0][1] and any("깨져" in f for f in t.flags)


def test_long_sentences_do_not_hang():
    """두 줄 합치기의 정규식이 긴 문장에서 몇 분씩 멈추던 버그(37.29)."""
    import time
    t0 = time.time()
    for text in ("12 " + "abcdefghij" * 20 + " -", "± 12 " + "ab," * 60 + "-", "12.3 " + "*# a" * 60):
        for rx in (T._MEAN_ONLY, T._ERR_ONLY, T._NUM_ONLY):
            rx.fullmatch(text)
    assert time.time() - t0 < 0.5


def test_star_before_the_plus_minus():
    """'6.80 * ± 3.36'처럼 유의 표시가 ± 앞에 놓인 표."""
    t = one(make([("WBC", ["6.80 * ± 3.36", "8.46 ± 2.67", "8.86 ## ± 1.85", "11.1 ± 2.8"])]))
    assert [(c.mean, c.disp) for c in t.rows[0].cells.values()] == [(6.8, 3.36), (8.46, 2.67), (8.86, 1.85), (11.1, 2.8)]
