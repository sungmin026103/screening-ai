"""검색 전략 부록(Supplementary Table S1) Word 파일: 줄번호 검색 기록·DB별 전체 검색식·민감도 비교·PRISMA-S 16항목.

앱이 모르는 값(다른 DB의 건수·검색일, 동료 검토자 등)은 노란 [빈칸]으로 남긴다.
"""
from __future__ import annotations

import io

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

import search_builder as S
import search_live as L

LABEL = {1: "Maximum sensitivity", 2: "Sensitivity-oriented", 3: "Balanced", 4: "Precision-oriented", 5: "Maximum precision"}
DESIGN = {1: "Population and intervention only; controlled vocabulary, text words and proximity operators; no filters or limits",
          2: "Population and intervention only; controlled vocabulary and title/abstract terms; no filters or limits",
          3: "Strategy 2 plus study-design filter and limits",
          4: "Strategy 3 plus outcome concept (or intervention restricted to title/major headings when no outcome concept is set)",
          5: "Strategy 4 with population and intervention restricted to title/major headings"}
PLATFORM = {"PubMed": "NLM", "Embase": "Embase.com, Elsevier", "Scopus": "Elsevier", "Web of Science": "[indexes searched, e.g. SCI-EXPANDED], Clarivate",
            "Cochrane Library": "Wiley", "Europe PMC": "EMBL-EBI", "OpenAlex": "OurResearch"}


def _text(par, text: str, bold: bool = False) -> None:
    """[빈칸]은 노란색으로. 검색식 안의 [Mesh] 같은 태그는 칠하지 않는다(빈칸은 'fill:'로 시작)."""
    import re
    for part in re.split(r"(\[fill: [^\]]+\]|\[indexes searched[^\]]+\])", text):
        if not part:
            continue
        r = par.add_run(part.replace("[fill: ", "["))
        r.bold = bold
        if part.startswith(("[fill: ", "[indexes searched")):
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW


def _table(doc, head: list[str], rows: list[list], widths: list[float]) -> None:
    t = doc.add_table(rows=1, cols=len(head))
    t.style, t.autofit = "Table Grid", False
    for col, w in zip(t.columns, widths):
        col.width = Cm(w)
    for i, row in enumerate([head] + rows):
        cells = t.rows[0].cells if i == 0 else t.add_row().cells
        for c, v, w in zip(cells, row, widths):
            c.width = Cm(w)
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            _text(p, str(v), bold=i == 0)
    tr = t.rows[0]._tr.get_or_add_trPr()                      # 쪽이 넘어가면 머리행 반복
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    tr.append(h)
    doc.add_paragraph()


def to_docx(search: dict) -> bytes:
    cs, lim, exclude, version = S.from_state(search)
    dbs = [d for d in S.DBS if d in (search.get("dbs") or S.MAIN_DBS)]
    sig = L.signature(search)
    live = search.get("live") or {}
    live = live if live.get("sig") == sig else {}
    hist = search.get("history") or {}
    hist = hist if hist.get("sig") == sig and hist.get("version") == version else {}
    seeds, rows = live.get("seeds") or [], live.get("rows") or {}

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(10)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2)
    n = iter("abcdef")

    def title(text):
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        _text(p, f"Table S1{next(n)}. {text}", bold=True)

    title("Line-by-line PubMed search" + (f" (run on {hist['date']})" if hist else " (search date: [fill: date])"))
    lines = hist.get("rows") or L.history(cs, lim, exclude, version, run=False)
    _table(doc, ["#", "Query", "Records"], [[r["no"], r["query"], f"{r['hits']:,}" if r.get("hits") is not None else "[fill: n]"] for r in lines], [1.2, 13, 2.8])

    title("Full search strategy for each database, as run")
    for db in dbs:
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        _text(p, f"{db} ({PLATFORM[db]})", bold=True)
        q = doc.add_paragraph()
        r = q.add_run(S.build_query(cs, db, lim, exclude, version))
        r.font.name, r.font.size = "Courier New", Pt(9)
        hits = (rows.get(str(version)) or {}).get({"PubMed": "pubmed", "Europe PMC": "epmc"}.get(db, ""))
        _text(doc.add_paragraph(), f"Date searched: {live['date'] if hits is not None else '[fill: date]'}. "
                                   f"Records retrieved: {format(hits, ',') if hits is not None else '[fill: n]'}.")

    title("Sensitivity of alternative strategies in PubMed")
    def recall(v):
        return f"{len(rows[str(v)]['found'])}/{len(seeds)} ({100 * len(rows[str(v)]['found']) / len(seeds):.0f}%)"
    _table(doc, ["Strategy", "Design", "Records", "Relative recall"],
           [[f"{v}. {LABEL[v]}" + (" (used)" if v == version else ""), DESIGN[v],
             f"{rows[str(v)]['pubmed']:,}" if str(v) in rows else "[fill: n]",
             recall(v) if str(v) in rows and seeds else "[fill: recall]"] for v in S.VERSIONS], [3.8, 8, 2.2, 3])
    if seeds:
        p = doc.add_paragraph()
        _text(p, "Relative recall = benchmark articles retrieved / benchmark articles indexed in PubMed. Benchmark PMIDs: " +
              ", ".join(s["pmid"] for s in seeds) + ".")

    title("PRISMA-S checklist")
    limits = []
    if version >= 3:
        if lim.year_from or lim.year_to:
            limits.append(f"publication years {lim.year_from or 'inception'} to {lim.year_to or 'present'}")
        if lim.english_only:
            limits.append("English language")
        if lim.exclude_human_only:
            limits.append("records indexed only as human studies excluded")
        if exclude:
            limits.append("terms excluded with NOT: " + ", ".join(exclude))
    filt = {"animal": "Simple animal-study filter (Table S1b), not a validated filter. [fill: cite the SYRCLE filter if used instead]",
            "rct": "Randomised-trial filter based on the Cochrane Highly Sensitive Search Strategy (Table S1b). [fill: citation]"}
    used = [f"{d} ({PLATFORM[d]})" for d in dbs]
    _table(doc, ["Item", "PRISMA-S topic", "Reported information"], [
        [1, "Database name", "; ".join(used) + "."],
        [2, "Multi-database searching", "Each database was searched separately. [fill: confirm]"],
        [3, "Study registries", "[fill: registries searched, or none]"],
        [4, "Online resources and browsing", "[fill: resources, or none]"],
        [5, "Citation searching", "[fill: backward/forward citation searching, or none]"],
        [6, "Contacts", "[fill: authors or experts contacted, or none]"],
        [7, "Other methods", "[fill: other methods, or none]"],
        [8, "Full search strategies", "Tables S1a and S1b."],
        [9, "Limits and restrictions", ("; ".join(limits) + ". Justification: [fill: reason].") if limits else "No limits were applied."],
        [10, "Search filters", filt[lim.study] if version >= 3 and lim.study in filt else "No published search filter was used."],
        [11, "Prior work", "[fill: strategies adapted from earlier reviews, or none]"],
        [12, "Updates", "[fill: how and when the search was updated, or not updated]"],
        [13, "Dates of searches", "Table S1b. [fill: last search date for every database]"],
        [14, "Peer review", "[fill: name or role of the person who peer reviewed the strategy with PRESS 2015]"],
        [15, "Total records", "Table S1b and the PRISMA flow diagram."],
        [16, "Deduplication", "[fill: method and software]"],
    ], [1.2, 4.5, 11.3])
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
