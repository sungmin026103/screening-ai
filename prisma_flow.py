"""PRISMA 2020 흐름도(DB 검색만 있는 신규 리뷰 양식; Page et al. BMJ 2021;372:n71, CC BY 4.0).

앱이 아는 수(가져온 문헌·중복·초록 단계 제외)는 자동으로, 전문 단계는 사용자가 적는다.
모르는 값은 그림에 'n = ?'로 남기고, 앞뒤가 맞지 않으면 problems()가 알린다.
"""
from __future__ import annotations

import io
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import forest_styles as F

STATE_KEY = "prisma"


def parse_reasons(text: str) -> list[tuple[str, int]]:
    """'사유: 12' 형식을 한 줄에 하나씩."""
    out = []
    for ln in str(text or "").splitlines():
        name, _, num = ln.rpartition(":")
        num = num.strip().replace(",", "").removeprefix("n=").strip()
        if name.strip() and num.isdigit():
            out.append((name.strip(), int(num)))
    return out


def compute(auto: dict, user: dict) -> dict:
    """auto: identified, sources, duplicates, screened, excluded_ai, excluded_human(초록 단계, 앱 기록) / user: 화면 입력."""
    n = {k: auto.get(k) for k in ("identified", "sources", "duplicates", "screened", "excluded_ai")}
    if user.get("sources") is not None:
        n["sources"] = dict(parse_reasons(user["sources"]))
    human = (auto.get("excluded_human") or 0) + int(user.get("excluded_more") or 0)
    n["excluded_human"] = human
    known = n["screened"] is not None and (n["excluded_ai"] is not None or user.get("excluded_more") is not None)
    n["excluded"] = (n["excluded_ai"] or 0) + human if known else None
    n["sought"] = n["screened"] - n["excluded"] if known else None
    n["not_retrieved"] = user.get("not_retrieved")
    n["assessed"] = n["sought"] - n["not_retrieved"] if n["sought"] is not None and n["not_retrieved"] is not None else None
    n["reasons"] = parse_reasons(user.get("reasons"))
    n["included_reports"] = (n["assessed"] - sum(v for _, v in n["reasons"])
                             if n["assessed"] is not None and n["reasons"] else None)
    n["included_studies"] = user.get("included_studies") or n["included_reports"]
    return n


def problems(n: dict) -> list[str]:
    out = []
    for k, label in (("sought", "전문을 찾은 문헌"), ("assessed", "전문을 평가한 문헌"), ("included_reports", "최종 포함 문헌")):
        if n.get(k) is not None and n[k] < 0:
            out.append(f"{label} 수가 음수({n[k]})입니다. 제외 수를 확인하세요.")
    if None not in (n.get("identified"), n.get("duplicates"), n.get("screened")) \
            and n["identified"] - n["duplicates"] != n["screened"]:
        out.append("찾은 문헌 − 중복 ≠ 선별한 문헌입니다.")
    if n.get("sources") and n.get("identified") is not None and sum(n["sources"].values()) != n["identified"]:
        out.append(f"DB별 문헌 수의 합({sum(n['sources'].values()):,})이 찾은 문헌({n['identified']:,})과 다릅니다.")
    if n.get("included_studies") is not None and n.get("included_reports") is not None \
            and n["included_studies"] > n["included_reports"]:
        out.append("포함 연구 수가 포함 논문 수보다 많습니다.")
    return out


def _n(v) -> str:
    return "n = ?" if v is None else f"n = {v:,}"


def figure(n: dict):
    """세로 흐름도. 색은 앱 기본(forest_styles.MONO)."""
    C = F.MONO
    src = n.get("sources") or {}
    ident = f"Records identified from databases ({_n(n.get('identified'))})"
    if len(src) > 1:
        ident += "".join(f"\n   {k} (n = {v:,})" for k, v in src.items())
    exc = f"Records excluded ({_n(n.get('excluded'))})"
    if n.get("excluded_ai"):
        exc += f"\n   by automation tool (n = {n['excluded_ai']:,})\n   by a human (n = {n['excluded_human']:,})"
    reas = "Reports excluded:" + ("".join(f"\n   {k} (n = {v:,})" for k, v in n["reasons"]) or " (n = ?)")
    inc = f"Studies included in review ({_n(n.get('included_studies'))})"
    if n.get("included_reports") is not None and n["included_reports"] != n.get("included_studies"):
        inc += f"\nReports of included studies ({_n(n['included_reports'])})"
    rows = [
        (ident, f"Records removed before screening:\n   Duplicate records removed ({_n(n.get('duplicates'))})"),
        (f"Records screened ({_n(n.get('screened'))})", exc),
        (f"Reports sought for retrieval ({_n(n.get('sought'))})", f"Reports not retrieved ({_n(n.get('not_retrieved'))})"),
        (f"Reports assessed for eligibility ({_n(n.get('assessed'))})", reas),
        (inc, None),
    ]
    wrap = lambda t: "\n".join(textwrap.fill(x, 46, subsequent_indent="      ", replace_whitespace=False,  # noqa: E731
                                             drop_whitespace=False) for x in t.split("\n"))
    rows = [(wrap(a), wrap(b) if b else None) for a, b in rows]
    h = [0.2 * max(a.count("\n") + 1, (b or "").count("\n") + 1) + 0.3 for a, b in rows]
    gap, W = 0.42, 8.2
    H = sum(h) + gap * (len(rows) - 1) + 0.3
    with plt.rc_context(F.RC):
        fig = plt.figure(figsize=(W, H), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, W), ylim=(0, H))
        ax.axis("off")
        x1, x2, bw = 0.62, 4.55, 3.45

        def box(x, y, hh, text):
            ax.add_patch(FancyBboxPatch((x, y), bw, hh, boxstyle="round,pad=0,rounding_size=0.05", fc="white",
                                        ec=C["ink"], lw=0.9))
            ax.text(x + 0.13, y + hh / 2, text, va="center", ha="left", fontsize=9.5, color=C["ink"], linespacing=1.35)

        def arrow(a, b):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=0.9, color=C["ink"],
                                         shrinkA=0, shrinkB=0))
        top, spans = H - 0.15, []
        for i, (a, b) in enumerate(rows):
            y = top - h[i]
            box(x1, y, h[i], a)
            if b:
                box(x2, y, h[i], b)
                arrow((x1 + bw, y + h[i] / 2), (x2, y + h[i] / 2))
            if i < len(rows) - 1:
                arrow((x1 + bw / 2, y), (x1 + bw / 2, y - gap))
            spans.append((y, top))
            top = y - gap
        for label, i, j in (("Identification", 0, 0), ("Screening", 1, 3), ("Included", 4, 4)):
            y0, y1 = spans[j][0], spans[i][1]
            ax.add_patch(Rectangle((0.15, y0), 0.3, y1 - y0, fc=C["main"], ec="none"))
            ax.text(0.3, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", color="white",
                    fontsize=9 if j > i else 7.2, fontweight="bold")
    return fig


def export(n: dict) -> dict[str, bytes]:
    out = {}
    with plt.rc_context(F.RC):
        fig = figure(n)
        for fmt in ("png", "pdf", "svg"):
            buf = io.BytesIO()
            fig.savefig(buf, format=fmt, dpi=600 if fmt == "png" else None, facecolor="white")
            out[f"PRISMA_2020_flow.{fmt}"] = buf.getvalue()
        plt.close(fig)
    return out
