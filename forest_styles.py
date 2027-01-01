"""SR Studio V36 — 논문용 forest plot 디자인 (V1 / V2).

인천대 카로티노이드 파이프라인의 forest_styles.py(V1/V2) 디자인을 그대로 옮기되,
CSV 파일 대신 메모리의 값(연구별 효과크기·pooled 결과)을 받아 matplotlib Figure를 돌려준다.

V1: 제목 + 부제, Study | forest | SMD (95% CI), 강조된 pooled 행, navy/blue 팔레트.
V2: 제목, Study | SMD (95% CI) | forest, 연한 zebra 행, teal 팔레트, 가로 규칙선 없음.
공통: 범례 상자(한 줄, 들어가는 최대 글자 크기) + 하단 Heterogeneity 줄.

캔버스는 논문 삽입 폭(6.3 in ≈ 16 cm)으로 그린다. 따라서 아래 pt 값이 인쇄물에서 보이는 실제 크기다.
본문 12 pt, 제목 14 pt. 통계값은 다시 추정하지 않고 받은 값을 그대로 그린다.

같은 렌더러를 leave-one-out, robustness 요약, trim-and-fill 비교 그림에도 써서
메타분석 figure 전체가 한 가지 디자인 언어를 갖도록 한다.
"""
from __future__ import annotations

import logging as _logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager as _fm  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

_logging.getLogger("matplotlib.font_manager").setLevel(_logging.ERROR)

# ---------------------------------------------------------------------------
# 글꼴: Calibri가 있으면 Calibri, 없으면 동봉한 Carlito(Calibri와 글자 폭이 같은 OFL 글꼴).
# 한글이 섞인 outcome 이름은 CJK 글꼴로 자동 대체(matplotlib 글리프 단위 fallback).
# ---------------------------------------------------------------------------
_FONT_DIR = Path(__file__).resolve().parent / "fonts"
if _FONT_DIR.exists():
    for _f in sorted(_FONT_DIR.glob("*.ttf")):
        try:
            _fm.fontManager.addfont(str(_f))
        except Exception:
            pass


def _has_font(name: str) -> bool:
    try:
        _fm.findfont(_fm.FontProperties(family=name), fallback_to_default=False)
        return True
    except Exception:
        return False


def _first_font(cands=("Calibri", "Carlito", "Arial", "Liberation Sans")) -> str:
    for c in cands:
        if _has_font(c):
            return c
    return "DejaVu Sans"


FONT = _first_font()
_CJK = [c for c in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "AppleGothic") if _has_font(c)]
RC = {
    "font.family": [FONT] + _CJK + ["DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold",
    "mathtext.cal": FONT,
}

RED_PI = "#D62828"
FIGW = 6.3          # inch = 인쇄 폭(약 16 cm)
PT = 12             # 제목·범례를 제외한 모든 글자
PT_TITLE = 14
PT_LEGEND_MAX = 12  # 범례는 한 줄에 다 들어갈 때까지 줄인다
ROW = 0.235         # 연구 1행 높이(inch)
MIN_FOREST_W = 1.9  # forest 영역 최소 폭(inch). 라벨이 길면 캔버스를 넓혀 확보한다.

V1_PAL = dict(navy="#0F1F3D", blue="#0B4FA8", sub="#6B9BD8", band="#EAF1FB", ink="#111111",
              ci="#3A3F4A", rule="#3A4A66", zero="#555555", fav_other="#5A6272",
              leg_face="#F7F9FC", leg_edge="#C9D1DC")
V2_PAL = dict(teal="#1F4E60", sub="#6E98A6", zebra="#F4F5F7", ink="#111111", ci="#1E2A38",
              zero="#333333", leg_face="white", leg_edge="#8A93A0")

# 알려진 outcome의 짧은 제목과 효과 방향(인천대 파이프라인 FAVOURS_DIRECTIONS와 동일).
SHORT_TITLES = {
    "WAT": "White adipose tissue (WAT)", "TG": "Triglycerides (TG)", "TC": "Total cholesterol (TC)",
    "HEPATIC_TG": "Hepatic triglycerides", "HEPATIC TG": "Hepatic triglycerides",
    "ADIPOCYTE_SIZE": "Adipocyte size", "ADIPOCYTE SIZE": "Adipocyte size",
    "FAS": "Fatty acid synthase (FAS)", "PPARA": "PPARα", "PPARΑ": "PPARα", "UCP1": "UCP1",
}
# 이 단어가 들어간 outcome은 '증가가 유익'으로 기본 설정한다(사용자가 화면에서 바꿀 수 있음).
INCREASE_BENEFICIAL_HINTS = (
    "ppar", "ucp1", "adiponectin", "hdl", "muscle mass", "lean", "grip", "strength", "csa", "fiber",
    "bmd", "bone mineral", "bv/tv", "tb.n", "tb.th", "pgc", "sirt", "ampk", "cpt1", "oxidation",
    "antioxidant", "sod", "gpx", "catalase", "survival", "endurance",
)


def short_title(outcome: str) -> str:
    key = clean_label(outcome)
    hit = SHORT_TITLES.get(key.upper(), SHORT_TITLES.get(key.upper().replace(" ", "_")))
    return hit or clean_label(key.replace("_", " "))


def clean_label(s) -> str:
    """엑셀 셀 안 줄바꿈·연속 공백을 한 칸으로(라벨이 두 줄로 그려져 겹치는 것 방지)."""
    return re.sub(r"\s+", " ", str(s)).strip()


def default_favours(outcome: str) -> tuple[str, str]:
    """(왼쪽, 오른쪽) 라벨. 감소가 유익하면 왼쪽이 Intervention."""
    low = str(outcome).lower().replace("α", "a")
    if any(h in low for h in INCREASE_BENEFICIAL_HINTS):
        return ("Favours Control", "Favours Intervention")
    return ("Favours Intervention", "Favours Control")


# ---------------------------------------------------------------------------
# 입력 구조
# ---------------------------------------------------------------------------
@dataclass
class Pooled:
    mu: float
    ci_lb: float
    ci_ub: float
    pi_lb: float | None = None
    pi_ub: float | None = None


@dataclass
class ForestOptions:
    style: int = 3                       # 3 = mono-blue(기본, 박테리오루베린 최종 figure), 1 = V1, 2 = V2
    title: str = ""
    subtitle: str | None = None          # V1에서만 사용
    favours: tuple[str, str] | None = ("Favours Intervention", "Favours Control")
    effect_label: str = "SMD"
    pooled_label: str | None = None      # None이면 V1 'Pooled effect (random effects)', V2 'Overall'
    show_pi: bool = True
    x_limits: tuple[float, float] | None = None
    footer_lines: list[str] = field(default_factory=list)
    legend_items: list[tuple[str, str]] | None = None
    left_header: str = "Study (year)"    # V2 왼쪽 열 제목
    ref_line: float | None = None        # 예: leave-one-out의 전체 추정치(파란 점선)
    pi_label: str = "95% prediction interval"
    rename: dict = field(default_factory=dict)   # 그림에 표시할 이름 {원래 라벨: 새 라벨}
    legend_mode: str = "auto"            # auto(한 줄, 너무 작으면 두 줄) | one(항상 한 줄) | two(두 줄) | none(숨김)
    fav_highlight: int | None = None     # favours 라벨 중 강조색(Intervention) 쪽: 0 = 왼쪽, 1 = 오른쪽
    strip: list | None = None            # mono: 하단 통계 칸 [(큰 글자, 작은 글자), …]
    model_label: str = ""                # mono: 'Pooled effect' 아래 회색 글자
    side_note: str = ""                  # mono: 'Overall effect' 아래 한 줄(예: 대조군 대비 % 변화)
    side_test: tuple | None = None       # mono: 오른쪽 'Subgroup difference' (큰 p 글자, 검정 통계량)


# ---------------------------------------------------------------------------
# 보조 함수
# ---------------------------------------------------------------------------
def _m(v) -> str:
    return f"{float(v):.2f}".replace("-", "−")


def _ci_txt(y, lb, ub) -> str:
    return f"{_m(y)} [{_m(lb)}, {_m(ub)}]"


def year_of(study) -> int:
    m = re.search(r"(\d{4})", str(study))
    return int(m.group(1)) if m else 10 ** 9


def nice_ticks(lo: float, hi: float, n: int = 7) -> np.ndarray:
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return np.array([lo - 1, lo, lo + 1])
    raw = span / max(n - 1, 1)
    mag = 10 ** np.floor(np.log10(raw)) if raw > 0 else 1
    step = mag
    for mult in (1, 2, 2.5, 5, 10):
        step = mult * mag
        if span / step <= n - 1:
            break
    return np.arange(np.floor(lo / step) * step, np.ceil(hi / step) * step + step / 2, step)


def _finite(*vals) -> list[float]:
    out = []
    for v in vals:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            out.append(f)
    return out


def x_range(values, x_limits=None):
    if x_limits is not None:
        lo, hi = float(x_limits[0]), float(x_limits[1])
        return lo, hi, nice_ticks(lo, hi, 7)
    vals = _finite(0.0, *values)
    lo, hi = min(vals), max(vals)
    ticks = nice_ticks(lo, hi, 7)
    return min(lo, ticks.min()), max(hi, ticks.max()), ticks


def new_figure(figsize=(6.4, 4.8)) -> Figure:
    """pyplot 상태와 무관한 Agg Figure. Streamlit의 다중 스레드/재실행에서도 안전하다."""
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig


def subplots(nrows=1, ncols=1, figsize=(6.4, 4.8), **kw):
    fig = new_figure(figsize)
    axes = fig.subplots(nrows, ncols, **kw)
    return fig, axes


_TW_CACHE: dict = {}


def tw(s: str, size: float, weight: str = "normal") -> float:
    """문자열의 실제 렌더 폭(inch). 매 호출 독립 Agg 캔버스로 측정(스레드 안전) + 결과 캐시."""
    key = (s, float(size), weight, FONT)
    if key in _TW_CACHE:
        return _TW_CACHE[key]
    with mpl.rc_context(RC):
        fig = new_figure()
        t = fig.text(0, 0, s, fontsize=size, weight=weight)
        renderer = fig.canvas.get_renderer()
        w = t.get_window_extent(renderer=renderer).width / fig.dpi
    if len(_TW_CACHE) > 20000:
        _TW_CACHE.clear()
    _TW_CACHE[key] = w
    return w


def _ci(ax, x0, x1, y, color, lw=0.8, cap=0.035):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, zorder=2, solid_capstyle="butt")
    for xx in (x0, x1):
        ax.plot([xx, xx], [y - cap, y + cap], color=color, lw=lw, zorder=2)


def _dia(ax, lb, est, ub, y, color, dy):
    ax.add_patch(Polygon([(lb, y), (est, y - dy), (ub, y), (est, y + dy)],
                         facecolor=color, edgecolor=color, zorder=4))


def _sym(ax, kind, cx, y, color_sq, color_dia, hw=0.09):
    if kind == "sq":
        ax.add_patch(Rectangle((cx - 0.035, y - 0.035), 0.07, 0.07, facecolor=color_sq, edgecolor=color_sq))
    elif kind == "dot":
        ax.plot([cx], [y], marker="o", ms=4.2, color=color_sq)
    elif kind in ("ci", "pi"):
        col, lw = ("#222222", 0.8) if kind == "ci" else (RED_PI, 1.3)
        _ci(ax, cx - hw, cx + hw, y, col, lw=lw)
    elif kind.startswith("dia"):
        col = kind.split(":", 1)[1] if ":" in kind else color_dia
        _dia(ax, cx - hw, cx, cx + hw, y, col, 0.045)
    elif kind.startswith("ref"):
        col = kind.split(":", 1)[1] if ":" in kind else color_dia
        ax.plot([cx, cx], [y - 0.06, y + 0.06], color=col, lw=1.0, ls=(0, (3, 2)))
    else:
        ax.plot([cx, cx], [y - 0.06, y + 0.06], color="#555555", lw=0.8, ls=(0, (2, 1.6)))


LEGEND_MIN_ONE_ROW = 9.5   # 한 줄이면 이 크기보다 작아질 때 두 줄로 나눈다


def _legend_fit(items, avail, symw, pad, mgap, margin, fs_max):
    fs = fs_max
    while True:
        widths = [symw + pad + tw(lab, fs) * 1.04 for _, lab in items]
        if sum(widths) + mgap * (len(items) - 1) + 2 * margin <= avail or fs <= 5:
            return fs, widths
        fs = round(fs - 0.1, 1)


def _legend_one_row(ax, x0, x1, y, items, color_sq, color_dia, face, edge, mode: str = "auto"):
    """범례 상자(y = 위 가장자리). 반환: 상자 높이.
    auto: 한 줄로 9.5 pt 이상이 안 되면 두 줄(위·아래 균형). one: 항상 한 줄 — 내용 폭에 맞춘 상자를 가운데에.
    two: 항상 두 줄."""
    symw, pad, mgap, margin = (0.14, 0.04, 0.08, 0.06) if mode == "one" else (0.20, 0.05, 0.14, 0.10)
    avail = x1 - x0
    fs, widths = _legend_fit(items, avail, symw, pad, mgap, margin, PT_LEGEND_MAX)
    rows = [list(zip(items, widths))]
    if mode == "one":                          # 6.3 in 폭에서 기본 5항목은 약 8 pt
        line_h = fs / 72 * 1.75
        h = line_h + fs / 72 * 0.35
        bw = min(avail, sum(widths) + mgap * (len(items) - 1) + 2 * margin)
        bx = x0 + (avail - bw) / 2
        ax.add_patch(FancyBboxPatch((bx, y), bw, h, boxstyle="round,pad=0,rounding_size=0.03",
                                    facecolor=face, edgecolor=edge, lw=0.7, zorder=0))
        yy, x = y + h / 2, bx + margin
        for (kind, lab), w in zip(items, widths):
            _sym(ax, kind, x + symw / 2, yy, color_sq, color_dia, hw=0.06)
            ax.text(x + symw + pad, yy, lab, fontsize=fs, va="center", ha="left", color="#222222")
            x += w + mgap
        return h
    if (mode == "two" or fs < LEGEND_MIN_ONE_ROW) and len(items) >= 3:
        cut = (len(items) + 1) // 2
        groups = [items[:cut], items[cut:]]
        fs = min(_legend_fit(g, avail, symw, pad, mgap, margin, PT_LEGEND_MAX - 1)[0] for g in groups)
        rows = [list(zip(g, [symw + pad + tw(lab, fs) * 1.04 for _, lab in g])) for g in groups]
    line_h = fs / 72 * 1.75
    h = line_h * len(rows) + fs / 72 * 0.35
    ax.add_patch(FancyBboxPatch((x0, y), avail, h, boxstyle="round,pad=0,rounding_size=0.03",
                                facecolor=face, edgecolor=edge, lw=0.7, zorder=0))
    top = y + fs / 72 * 0.175 + line_h / 2
    for ri, row in enumerate(rows):
        yy = top + ri * line_h
        total = sum(w for _, w in row)
        if len(rows) == 1:
            gap = (avail - 2 * margin - total) / max(len(row) - 1, 1)
            x = x0 + margin
        else:                                   # 두 줄: 같은 간격으로 가운데 정렬
            gap = mgap * 1.6
            x = x0 + (avail - total - gap * (len(row) - 1)) / 2
        for (kind, lab), w in row:
            _sym(ax, kind, x + symw / 2, yy, color_sq, color_dia)
            ax.text(x + symw + pad, yy, lab, fontsize=fs, va="center", ha="left", color="#222222")
            x += w + gap
    return h


def _wrap(text: str, width_in: float, size: float = PT) -> list[str]:
    """footer 문장이 캔버스 폭을 넘으면 단어 단위로 줄바꿈한다(수식 $..$ 포함 줄은 그대로)."""
    if "$" in text or tw(text, size) <= width_in:
        return [text]
    words, out, cur = text.split(" "), [], ""
    for w_ in words:
        trial = (cur + " " + w_).strip()
        if cur and tw(trial, size) > width_in:
            out.append(cur)
            cur = w_
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out


def _split_label(lab: str):
    i = lab.find(" (")
    return (lab[:i], lab[i + 1:]) if i > 0 else (lab, "")


def default_legend(effect_label: str = "SMD", show_pi: bool = True):
    items = [("sq", "Study estimate"), ("ci", "95% CI (study)"), ("dia", "Pooled estimate (95% CI)")]
    if show_pi:
        items.append(("pi", "95% prediction interval"))
    items.append(("zero", f"Line of no effect ({effect_label} = 0)"))
    return items


def het_line(i2, tau2_L2, tau2_L3) -> str:
    parts = []
    if i2 is not None and np.isfinite(i2):
        parts.append(f"I² = {float(i2):.1f}%")
    if tau2_L2 is not None and np.isfinite(tau2_L2):
        parts.append(f"τ²(L2) = {float(tau2_L2):.3f}")
    if tau2_L3 is not None and np.isfinite(tau2_L3):
        parts.append(f"τ²(L3) = {float(tau2_L3):.3f}")
    return "Heterogeneity: " + "; ".join(parts) if parts else ""


# ---------------------------------------------------------------------------
# 공통 렌더러
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# mono-blue (스타일 3) — 박테리오루베린 최종 02_make_figures.py의 draw_forest와 같은 배치·색·글자 크기
# ---------------------------------------------------------------------------
MONO = dict(ink="#16243a", acc="#13243b", grey="#6b7280", main="#4a78a8", line="#d6dce4", dark="#163b5f",
            sig="#2f6aa8", ns="#b4c5d9", sub="#6f95bf", pi="#b9cbe0", zero="#8a94a3")


def format_p(p) -> str:
    """이탤릭 p: 유의하면 기준값(< 0.05 / 0.01 / 0.001), 아니면 실제 값."""
    p = float(p)
    s = "< 0.001" if p < .001 else "< 0.01" if p < .01 else "< 0.05" if p < .05 else f"= {p:.3f}"
    return f"$\\mathit{{p}}$ {s}"


def _render_mono(rows, pooled: Pooled | None, opts: ForestOptions):
    C = MONO
    sub = any(r[0] == "header" for r in rows)
    if sub:                                   # 최종 subgroup 그림: pooled 행·하단 통계 칸 없음
        pooled = None
    show_pi = bool(opts.show_pi and pooled is not None and pooled.pi_lb is not None
                   and np.isfinite(pooled.pi_lb) and pooled.pi_ub is not None and np.isfinite(pooled.pi_ub))
    strip = [c for c in (opts.strip or []) if c] if pooled is not None else []
    ind = .22 if sub else 0.0
    # 연구 이름이 길면 그만큼 오른쪽 전체를 민다(원본은 고정 2.85 in)
    lab_w = max([tw(r[1], 15) + ind for r in rows if r[0] == "study"] +
                [tw(r[1], 15.5, "bold") for r in rows if r[0] == "header"] + [0.0])
    d = max(0.0, .38 + lab_w + .3 - 2.85)
    LX, PX0, PX1, VX, RULE_R, X0 = .38, 2.85 + d, 5.05 + d, 5.35 + d, 8.0 + d, 8.35 + d
    W, RH = 12.0 + d, .37

    vals = [v for r in rows if r[0] in ("study", "subtotal") for v in r[2:5]]
    if pooled is not None:
        vals += [pooled.mu, pooled.ci_lb, pooled.ci_ub] + ([pooled.pi_lb, pooled.pi_ub] if show_pi else [])
    if opts.ref_line is not None:
        vals.append(opts.ref_line)
    if opts.x_limits is not None:
        lo, hi = map(float, opts.x_limits)
    else:
        v = _finite(0.0, *vals)
        lo, hi = min(v), max(v)
        pad = .05 * (hi - lo or 1); lo, hi = lo - pad, hi + pad
    stp = next(s_ for s_ in (.5, 1, 2, 5, 10, 20, 50, 100) if (hi - lo) / s_ <= 5)   # 2.2 in 축에 눈금 ≤ 5개
    ticks = [round(t, 6) + 0.0 for t in np.arange(np.ceil(lo / stp) * stp, hi + 1e-9, stp)]   # +0.0: −0 방지

    def mx(v):
        return PX0 + (float(v) - lo) / (hi - lo) * (PX1 - PX0)

    hh = {"header": 1.15, "study": 1, "subtotal": 1.1, "gap": .55}
    TOP = 1.3 + (.35 if opts.subtitle else 0)
    left_h = TOP + sum(hh.get(r[0], 1) for r in rows) * RH + .1
    left_h += (.4 + (.62 if show_pi else .3)) if pooled is not None else .3
    left_h += .33 + (2.0 if strip else .58 + .3) + .15
    right_h = TOP - .25 + (2.375 + (.35 if opts.side_note else 0) if pooled is not None else 0) + (1.8 if opts.side_test else 0) + \
        (.3 + .56 * 6 if opts.legend_mode != "none" else 0) + .4
    H = max(left_h, right_h)

    with mpl.rc_context(RC):
        fig = new_figure((W, H))
        a = fig.add_axes([0, 0, 1, 1])
        a.set_xlim(0, W); a.set_ylim(0, H); a.axis("off")

        def T(x, y, s_, **k):
            return a.text(x, y, s_, va="center", **k)

        def HL(x0, x1, y, lw=.8, c="#c9d0d9"):
            a.plot([x0, x1], [y, y], color=c, lw=lw, solid_capstyle="butt")

        def dia(x0, xm, x1, y, h, c):
            a.add_patch(Polygon([[x0, y], [xm, y + h], [x1, y], [xm, y - h]], color=c, lw=0, zorder=5))

        def head(y, t):
            HL(X0, W - .3, y + .22, lw=1.0, c=C["ink"]); T(X0, y, t, fontsize=14.5, fontweight="bold", color=C["grey"])

        a.add_patch(Rectangle((.22, H - .62), .06, .5, color=C["main"], lw=0))
        T(.38, H - .37, opts.title, fontsize=20, fontweight="bold", color=C["ink"])
        if opts.subtitle:
            T(.38, H - .8, opts.subtitle, fontsize=14, color=C["grey"])
        Hy = H - TOP + .25
        T(LX, Hy, opts.left_header if opts.left_header != "Study (year)" else "Study", fontsize=15.5,
          fontweight="bold", color=C["ink"])
        T(VX + 1.3, Hy, f"{opts.effect_label} [95% CI]", fontsize=15, fontweight="bold", color=C["ink"], ha="center")

        se = [(r[4] - r[3]) / 3.92 for r in rows if r[0] == "study"]
        wmax = max([1 / s_ ** 2 for s_ in se if s_ > 0] or [1.0])
        y = H - TOP; ytop = y; first = True
        for kind, lab, e, lb, ub, *extra in rows:
            h = hh.get(kind, 1) * RH
            extra = extra[0] if extra else None
            if kind == "header":
                if not first:
                    HL(LX, RULE_R, y - .02, c=C["line"])
                first = False
                t = T(LX, y - h * .55, lab, fontsize=15.5, fontweight="bold", color=C["acc"])
                if extra:
                    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
                    xe = a.transData.inverted().transform((bb.x1, 0))[0]
                    T(max(LX + 1.75, xe + .2), y - h * .55, extra, fontsize=12.5, color=C["grey"])
            elif kind == "study":
                yc = y - h / 2; sg = ub < 0 or lb > 0; c = C["sig"] if sg else C["ns"]
                a.plot([mx(lb), mx(ub)], [yc, yc], color=c, lw=1.2, zorder=3)
                for v in (lb, ub):
                    a.plot([mx(v)] * 2, [yc - .045, yc + .045], color=c, lw=1.2, zorder=3)
                s_ = (ub - lb) / 3.92
                wr = (1 / s_ ** 2) / wmax if s_ > 0 else 1.0
                a.plot(mx(e), yc, "s", ms=.72 * (4 + 10 * np.sqrt(wr)), color=c, mec="white", mew=.6, zorder=4)
                T(LX + ind, yc, lab, fontsize=15, color=C["ink"])
                T(VX, yc, f"{_m(e)} ({_m(lb)}, {_m(ub)})", fontsize=14.5, color=c if sg else C["ink"],
                  fontweight="bold" if sg else "normal")
            elif kind == "subtotal":
                yc = y - h / 2
                dia(mx(lb), mx(e), mx(ub), yc, .13, C["sub"])
                T(LX + ind, yc, "Subtotal", fontsize=15, fontweight="bold", color=C["dark"])
                if extra:
                    T(LX + 1.75, yc, extra, fontsize=12.5, color=C["grey"])
                T(VX, yc, f"{_m(e)} ({_m(lb)}, {_m(ub)})", fontsize=15, fontweight="bold", color=C["dark"])
            y -= h
        ybot = y - .1
        HL(LX, RULE_R, ybot, lw=.9, c=C["ink"])
        ypi = ybot - .3
        if pooled is not None:
            yp = ybot - .4
            dia(mx(pooled.ci_lb), mx(pooled.mu), mx(pooled.ci_ub), yp, .17, C["acc"])
            T(LX, yp + .07, opts.pooled_label or "Pooled effect", fontsize=18, fontweight="bold", color=C["acc"])
            if opts.model_label:
                T(LX, yp - .3, opts.model_label, fontsize=12.5, color=C["grey"])
            T(VX, yp + .07, f"{_m(pooled.mu)} ({_m(pooled.ci_lb)}, {_m(pooled.ci_ub)})", fontsize=16,
              fontweight="bold", color=C["acc"])
            ypi = yp - .3
            if show_pi:
                T(VX, yp - .3, f"95% PI {_m(pooled.pi_lb)} to {_m(pooled.pi_ub)}", fontsize=13.5, color=C["ink"])
                ypi = yp - .62
                a.add_patch(Rectangle((mx(pooled.pi_lb), ypi - .045), mx(pooled.pi_ub) - mx(pooled.pi_lb), .09,
                                      color=C["pi"], lw=0, zorder=3))
        if lo < 0 < hi:
            a.plot([mx(0)] * 2, [ytop + .1, ypi - .15], color=C["zero"], lw=.9, ls=(0, (3, 2)), zorder=1)
        if opts.ref_line is not None:
            a.plot([mx(opts.ref_line)] * 2, [ytop + .1, ypi - .15], color=C["acc"], lw=1.1, zorder=1)
        ya = ypi - .33
        a.plot([mx(ticks[0]) - .1, mx(ticks[-1]) + .1], [ya, ya], color=C["ink"], lw=.9)
        for t in ticks:
            a.plot([mx(t)] * 2, [ya - .06, ya], color=C["ink"], lw=.9)
            T(mx(t), ya - .24, f"{t:g}".replace("-", "−"), fontsize=14.5, color=C["ink"], ha="center")
        T((PX0 + PX1) / 2, ya - .58, opts.effect_label, fontsize=15, color=C["ink"], ha="center")
        if strip:
            HL(LX, RULE_R, ya - .88)
            ys = ya - 1.3; cw = (RULE_R - LX) / len(strip)
            for i, (big, small) in enumerate(strip):
                cx = LX + cw * (i + .5)
                T(cx, ys, big, fontsize=19, fontweight="bold", color=C["ink"], ha="center")
                T(cx, ys - .45, small, fontsize=13.5, color=C["grey"], ha="center")
                if i:
                    a.plot([LX + cw * i] * 2, [ys - .5, ys + .35], color="#cfd5dd", lw=.8)

        yl = Hy
        if pooled is not None:
            head(yl, "Overall effect")
            T(X0, yl - .625, f"{opts.effect_label} = {_m(pooled.mu)}", fontsize=20, fontweight="bold", color=C["acc"])
            T(X0, yl - 1.25, f"95% CI {_m(pooled.ci_lb)} to {_m(pooled.ci_ub)}", fontsize=16, color=C["ink"])
            if show_pi:
                T(X0, yl - 1.635, f"95% PI {_m(pooled.pi_lb)} to {_m(pooled.pi_ub)}", fontsize=16, color=C["grey"])
            if opts.side_note:
                T(X0, yl - 2.02, opts.side_note, fontsize=14, color=C["ink"])
                yl -= .35
            yl -= 2.375
        if opts.side_test:
            head(yl, "Subgroup difference")
            T(X0, yl - .525, opts.side_test[0], fontsize=20, fontweight="bold", color=C["acc"])
            T(X0, yl - 1.065, opts.side_test[1], fontsize=16, color=C["grey"])
            yl -= 1.8
        if opts.legend_mode != "none":
            head(yl, "Legend")
            items = [("sig", "Significant"), ("ns", "Not significant")]
            items += [("sub", "Subtotal (95% CI)")] if sub else []
            items += [("pool", f"{opts.pooled_label or 'Pooled effect'} (95% CI)")] if pooled is not None else []
            items += [("pi", "95% prediction interval")] if show_pi else []
            items += [("ref", "Overall estimate")] if opts.ref_line is not None else []
            ix, tx, yy = X0 + .32, X0 + .85, yl - .05
            for k_, lab in items:
                yy -= .56
                if k_ in ("sig", "ns"):
                    c = C["sig"] if k_ == "sig" else C["ns"]
                    a.add_patch(Rectangle((ix - .1, yy - .1), .2, .2, color=c, lw=0))
                    a.plot([ix - .28, ix + .28], [yy] * 2, color=c, lw=1.6)
                elif k_ in ("sub", "pool"):
                    dia(ix - .3, ix, ix + .3, yy, .13, C["sub"] if k_ == "sub" else C["acc"])
                elif k_ == "pi":
                    a.add_patch(Rectangle((ix - .3, yy - .07), .6, .14, color=C["pi"], lw=0))
                elif k_ == "ref":
                    a.plot([ix, ix], [yy - .2, yy + .2], color=C["acc"], lw=1.4)
                T(tx, yy, lab, fontsize=15, color=C["ink"])
    return fig


def render(rows, pooled: Pooled | None, opts: ForestOptions, marker: str = "sq"):
    """rows: (kind, label, est, lb, ub, extra) 목록. kind = study | header | subtotal | gap.
    pooled=None이면 pooled 행 없이 그린다. 좌표는 inch(캔버스 = 인쇄 크기)."""
    if int(opts.style) == 3:
        ren = {clean_label(k): clean_label(v) for k, v in (opts.rename or {}).items() if str(v).strip()}
        rows = [(r[0], ren.get(clean_label(r[1]), clean_label(r[1])) if r[1] is not None else r[1]) + tuple(r[2:])
                for r in rows]
        return _render_mono(rows, pooled, opts)
    style = 1 if int(opts.style) != 2 else 2
    ren = {clean_label(k): clean_label(v) for k, v in (opts.rename or {}).items() if str(v).strip()}
    rows = [(r[0], ren.get(clean_label(r[1]), clean_label(r[1])) if r[1] is not None else r[1]) + tuple(r[2:])
            for r in rows]
    pal = V1_PAL if style == 1 else V2_PAL
    mk = pal["ink"] if style == 1 else pal["teal"]
    dia_col = pal["blue"] if style == 1 else pal["teal"]
    indent = 0.15 if any(k == "header" for k, *_ in rows) else 0.0
    show_pi = bool(opts.show_pi and pooled is not None and pooled.pi_lb is not None
                   and np.isfinite(pooled.pi_lb) and pooled.pi_ub is not None and np.isfinite(pooled.pi_ub))
    pooled_label = opts.pooled_label or ("Pooled effect (random effects)" if style == 1 else "Overall")
    est_head = f"{opts.effect_label} (95% CI)"
    pi_lab = opts.pi_label
    pooled_txt = _ci_txt(pooled.mu, pooled.ci_lb, pooled.ci_ub) if pooled is not None else ""
    pi_txt = f"{_m(pooled.pi_lb)} to {_m(pooled.pi_ub)}" if show_pi else ""

    vals = []
    for k, _lab, e, lb, ub, *_ in rows:
        if k in ("study", "subtotal"):
            vals += [e, lb, ub]
    if pooled is not None:
        vals += [pooled.ci_lb, pooled.ci_ub, pooled.mu]
        if show_pi:
            vals += [pooled.pi_lb, pooled.pi_ub]
    if opts.ref_line is not None:
        vals.append(opts.ref_line)
    lo, hi, ticks = x_range(vals, opts.x_limits)

    # ---- 열 폭: 실제로 그릴 문자열로 측정
    left = [indent + tw(lab, PT) for k, lab, *_ in rows if k == "study"]
    left += [indent + tw(lab, PT, "bold") for k, lab, *_ in rows if k == "subtotal"]
    left += [tw(lab, PT, "bold") for k, lab, *_ in rows if k == "header"]
    if show_pi:
        left.append(tw(pi_lab, PT))
    if style == 2:
        left += [tw(opts.left_header, PT, "bold")]
        if pooled is not None:
            left.append(tw(pooled_label, PT, "bold"))
    w_left = max(left) if left else 1.0
    est_strings = [tw(_ci_txt(e, lb, ub), PT, "bold" if k == "subtotal" else "normal")
                   for k, lab, e, lb, ub, *_ in rows if k in ("study", "subtotal")]
    est_strings += [tw(est_head, PT, "bold")]
    if pooled is not None:
        est_strings.append(tw(pooled_txt, PT, "bold"))
    if show_pi:
        est_strings.append(tw(pi_txt, PT))
    w_est = max(est_strings)
    cs = 0.04
    W = FIGW
    if style == 1:
        need = cs + w_left + 0.16 + MIN_FOREST_W + 0.18 + w_est + 0.04
    else:
        need = cs + w_left + 0.20 + w_est + 0.25 + MIN_FOREST_W + 0.10
    W = max(FIGW, need)
    if style == 1:
        ce = W - 0.04 - w_est
        fx0, fx1 = cs + w_left + 0.16, ce - 0.18
    else:
        ce = cs + w_left + 0.20
        fx0, fx1 = ce + w_est + 0.25, W - 0.10

    def mapx(v):
        return fx0 + (float(v) - lo) / (hi - lo) * (fx1 - fx0)

    pool_two = (style == 1 and pooled is not None
                and cs + tw(pooled_label, PT, "bold") + 0.08 > mapx(min(pooled.ci_lb, pooled.mu)))

    # ---- 세로 배치(위에서부터 inch)
    y_title = 0.14
    has_sub = style == 1 and bool(opts.subtitle)
    if style == 1:
        y_head = y_title + 0.30
        y_rule = y_head + 0.17
        y = y_rule + 0.21
    else:
        y_head = y_title + 0.32
        y = y_head + 0.25
    ypos = []
    for k, *_ in rows:
        if k == "gap":
            ypos.append(None)
            y += ROW * 0.5
        else:
            ypos.append(y)
            y += ROW
    y_last = max([v for v in ypos if v is not None], default=y)
    bh = 0.40 if pool_two else 0.25
    if pooled is not None:
        y_pool = y_last + ROW + (0.12 if pool_two else 0.06)
        y_pi = y_pool + bh / 2 + 0.16
        y_bottom_data = y_pi if show_pi else y_pool + bh / 2 - 0.04
    else:
        y_pool = y_pi = None
        y_bottom_data = y_last + 0.08
    y_ax = y_bottom_data + 0.20
    y_tick = y_ax + 0.06
    y_fav = y_tick + 0.34
    y_leg = (y_fav + 0.20) if opts.favours else (y_tick + 0.32)
    H = y_leg + 1.6

    with mpl.rc_context(RC):
        fig = new_figure((W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)

        tcol = pal["navy"] if style == 1 else pal["ink"]
        ax.text(cs, y_title, opts.title, fontsize=PT_TITLE, weight="bold", color=tcol, va="center")
        if style == 1:
            if has_sub:
                ax.text(cs, y_head, opts.subtitle, fontsize=PT, color="#1E2A44", va="center")
            ax.text(ce, y_head, est_head, fontsize=PT, weight="bold", color=pal["navy"], va="center")
            ax.plot([0, W], [y_rule, y_rule], color=pal["rule"], lw=0.9)
            y_zero_top = y_rule
        else:
            ax.text(cs, y_head, opts.left_header, fontsize=PT, weight="bold", va="center")
            ax.text(ce, y_head, est_head, fontsize=PT, weight="bold", va="center")
            y_zero_top = y_head + 0.12
        if lo <= 0 <= hi:
            ax.plot([mapx(0)] * 2, [y_zero_top, y_bottom_data + 0.05], color=pal["zero"], lw=0.7,
                    ls=(0, (3, 2.4)), zorder=1)
        if opts.ref_line is not None and lo <= opts.ref_line <= hi:
            ax.plot([mapx(opts.ref_line)] * 2, [y_zero_top, y_bottom_data + 0.05], color=dia_col, lw=0.9,
                    ls=(0, (4, 2.2)), zorder=1)

        stripe = 0
        for (k, lab, est, lb, ub, _extra), yy in zip(rows, ypos):
            if k == "gap":
                continue
            if k == "header":
                stripe = 0
                ax.text(cs, yy, lab, fontsize=PT, weight="bold",
                        color=pal["navy"] if style == 1 else pal["teal"], va="center")
                continue
            if k == "study":
                if style == 2:
                    if stripe % 2 == 1:
                        ax.add_patch(Rectangle((0, yy - ROW / 2), W, ROW, facecolor=pal["zebra"],
                                               edgecolor="none", zorder=0))
                    stripe += 1
                ax.text(cs + indent, yy, lab, fontsize=PT, va="center", color=pal["ink"])
                _ci(ax, mapx(lb), mapx(ub), yy, pal["ci"])
                if marker == "dot":
                    ax.plot([mapx(est)], [yy], marker="o", ms=5.2, color=mk, zorder=3)
                else:
                    ax.add_patch(Rectangle((mapx(est) - 0.045, yy - 0.045), 0.09, 0.09,
                                           facecolor=mk, edgecolor=mk, zorder=3))
                ax.text(ce, yy, _ci_txt(est, lb, ub), fontsize=PT, va="center", color=pal["ink"])
            elif k == "subtotal":
                scol = pal["blue"] if style == 1 else pal["ink"]
                ax.text(cs + indent, yy, lab, fontsize=PT, weight="bold", color=scol, va="center")
                _dia(ax, mapx(lb), mapx(est), mapx(ub), yy, pal["sub"], 0.06)
                ax.text(ce, yy, _ci_txt(est, lb, ub), fontsize=PT, weight="bold", color=scol, va="center")

        if pooled is not None:
            pcol = pal["navy"] if style == 1 else pal["ink"]
            if style == 1:
                ax.add_patch(FancyBboxPatch((0, y_pool - bh / 2), W, bh, boxstyle="round,pad=0,rounding_size=0.03",
                                            facecolor=pal["band"], edgecolor="none", zorder=0))
            if pool_two:
                l1, l2 = _split_label(pooled_label)
                ax.text(cs, y_pool - 0.095, l1, fontsize=PT, weight="bold", color=pcol, va="center")
                ax.text(cs, y_pool + 0.095, l2, fontsize=PT, weight="bold", color=pcol, va="center")
            else:
                ax.text(cs, y_pool, pooled_label, fontsize=PT, weight="bold", color=pcol, va="center")
            _dia(ax, mapx(pooled.ci_lb), mapx(pooled.mu), mapx(pooled.ci_ub), y_pool, dia_col, 0.07)
            ax.text(ce, y_pool, pooled_txt, fontsize=PT, weight="bold", color=pcol, va="center")
            if show_pi:
                ax.text(cs, y_pi, pi_lab, fontsize=PT, va="center", color=pal["ink"])
                _ci(ax, mapx(pooled.pi_lb), mapx(pooled.pi_ub), y_pi, RED_PI, lw=1.4, cap=0.045)
                ax.text(ce, y_pi, pi_txt, fontsize=PT, va="center", color=pal["ink"])

        ax.plot([fx0, fx1], [y_ax, y_ax], color="#222222", lw=0.8)
        for t in ticks:
            if t < lo - 1e-9 or t > hi + 1e-9:
                continue
            ax.plot([mapx(t)] * 2, [y_ax, y_ax + 0.04], color="#222222", lw=0.8)
            ax.text(mapx(t), y_tick, f"{t:g}".replace("-", "−"), fontsize=PT, ha="center", va="top")

        if opts.favours:
            fav_l, fav_r = opts.favours
            hi_idx = opts.fav_highlight
            if hi_idx is None:
                hi_idx = 0 if "Intervention" in fav_l else (1 if "Intervention" in fav_r else None)
            if style == 1:
                def fc(s_, i_):
                    return pal["blue"] if i_ == hi_idx else pal["fav_other"]
            else:
                def fc(s_, i_):
                    return "#222222"
            lab_l, lab_r = f"← {fav_l}", f"{fav_r} →"
            z = mapx(0) if lo <= 0 <= hi else (fx0 + fx1) / 2
            x_left_edge = z - 0.08 - tw(lab_l, PT)
            x_right_edge = z + 0.08 + tw(lab_r, PT)
            shift = 0.0
            if x_right_edge > W - 0.04:
                shift = (W - 0.04) - x_right_edge
            elif x_left_edge < cs:
                shift = cs - x_left_edge
            ax.text(z - 0.08 + shift, y_fav, lab_l, fontsize=PT, color=fc(fav_l, 0), ha="right", va="center")
            ax.text(z + 0.08 + shift, y_fav, lab_r, fontsize=PT, color=fc(fav_r, 1), ha="left", va="center")

        if opts.legend_mode == "none":
            lh, yf = 0.0, y_leg + 0.02
        else:
            items = opts.legend_items or default_legend(opts.effect_label, show_pi)
            lh = _legend_one_row(ax, 0.0, W, y_leg, items, mk, dia_col, pal["leg_face"], pal["leg_edge"],
                                 opts.legend_mode)
            yf = y_leg + lh + 0.24
        lines = []
        for ln in [ln for ln in opts.footer_lines if ln]:
            lines += _wrap(ln, W - 2 * cs)
        for line in lines:
            ax.text(cs, yf, line, fontsize=PT, va="center", color="#222222")
            yf += 0.24
        H2 = (yf - 0.24 + 0.14) if lines else (y_leg + lh + 0.08)
        ax.set_ylim(H2, 0)
        fig.set_size_inches(W, H2)
    return fig


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------
def forest_rows(labels, est, lb, ub):
    return [("study", str(lab), float(e), float(l_), float(u)) + (None,)
            for lab, e, l_, u in zip(labels, est, lb, ub)]


def forest_figure(labels, est, lb, ub, pooled: Pooled, opts: ForestOptions):
    """연구별 forest plot(V1 또는 V2)."""
    return render(forest_rows(labels, est, lb, ub), pooled, opts)


def subgroup_figure(groups: list[dict], pooled: Pooled, opts: ForestOptions, qm: tuple | None = None):
    """groups: [{"name", "labels", "est", "lb", "ub", "sub_est", "sub_lb", "sub_ub", "k", "n_studies"}].
    qm: (Q_M, df, p). V1/V2 subgroup forest."""
    if int(opts.style) == 3:
        rows = []
        for g in groups:
            rows.append(("header", str(g["name"]), None, None, None,
                         f"$\\mathit{{k}}$ = {int(g['k'])} / {int(g['n_studies'])} studies"))
            rows += forest_rows(g["labels"], g["est"], g["lb"], g["ub"])
            rows.append(("subtotal", "Subtotal", float(g["sub_est"]), float(g["sub_lb"]), float(g["sub_ub"]),
                         format_p(g["p"]) if g.get("p") is not None else None))
            rows.append(("gap", "", None, None, None, None))
        rows.pop()
        side = None
        if qm is not None and all(v is not None for v in qm):
            q, dfq, pq = qm[:3]
            stat = (f"$\\mathit{{F}}$({int(dfq)}, {int(qm[3])}) = {q:.2f}" if len(qm) > 3 and qm[3] is not None
                    else f"$\\mathit{{Q}}_M$ = {q:.2f}, df = {int(dfq)}")
            side = (format_p(pq), stat)
        return render(rows, pooled, ForestOptions(**{**opts.__dict__, "side_test": side}))
    style = 1 if int(opts.style) != 2 else 2
    rows = []
    for g in groups:
        rows.append(("header", str(g["name"]), None, None, None, None))
        rows += forest_rows(g["labels"], g["est"], g["lb"], g["ub"])
        lab = (f"Subtotal (k = {int(g['k'])}, {int(g['n_studies'])} studies)" if style == 1
               else f"Subtotal (k = {int(g['k'])})")
        rows.append(("subtotal", lab, float(g["sub_est"]), float(g["sub_lb"]), float(g["sub_ub"]), None))
        rows.append(("gap", "", None, None, None, None))
    if rows and rows[-1][0] == "gap":
        rows.pop()
    sub_col = V1_PAL["sub"] if style == 1 else V2_PAL["sub"]
    tot_col = V1_PAL["blue"] if style == 1 else V2_PAL["teal"]
    items = [("sq", "Study estimate"), ("ci", "95% CI (study)"), (f"dia:{sub_col}", "Subgroup estimate"),
             (f"dia:{tot_col}", "Overall estimate")]
    if opts.show_pi:
        items.append(("pi", "95% prediction interval"))
    items.append(("zero", f"No effect ({opts.effect_label} = 0)"))
    footer = list(opts.footer_lines)
    if qm is not None and all(v is not None for v in qm):
        q, dfq, pq = qm
        p_txt = "p < 0.001" if pq < 0.001 else f"p = {pq:.3f}"
        footer.append(f"Test for subgroup differences: $Q_{{\\mathrm{{M}}}}$ = {q:.2f}, df = {int(dfq)}, {p_txt}")
    o2 = ForestOptions(**{**opts.__dict__, "legend_items": items, "footer_lines": footer})
    return render(rows, pooled, o2)


def save_figure(fig, fmt: str = "png", dpi: int = 600) -> bytes:
    """PNG/TIFF/PDF/SVG 바이트. TIFF는 LZW 압축."""
    import io
    buf = io.BytesIO()
    fmt = fmt.lower()
    kw = dict(bbox_inches="tight", pad_inches=0.03, facecolor="white")
    if fmt in ("tif", "tiff"):
        fig.savefig(buf, format="tiff", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"}, **kw)
    elif fmt in ("pdf", "svg"):
        fig.savefig(buf, format=fmt, **kw)
    else:
        fig.savefig(buf, format="png", dpi=dpi, **kw)
    return buf.getvalue()
