"""프로젝트 결과를 zip 하나로 묶는다(내보내기 화면). 만들 수 없는 항목은 이유를 돌려준다."""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import streamlit as st

import ai_screening as A
import meta_sections as M
import prisma_flow as P
import prisma_page
import search_builder as S
from dedup import screening_export
from pdf_analyzer import extraction_to_dataframe
from projects import load_project_state
from utils import dataframe_to_excel_bytes


def items(active: str, records) -> list[dict]:
    """[{name, ready, note, make}] — make()는 {zip 안 경로: bytes}."""
    ss = st.session_state
    ai = ss.get("ai_screen") or load_project_state(active, A.STATE_KEY)
    result = ss.get("screening_result")
    pdf = ss.get("pdf_extractions") or []
    search = load_project_state(active, "search_builder", {}) or {}
    cs = [S.Concept(c.get("name") or "Concept", c.get("role", "P"), S.lines(c.get("headings", "")),
                    S.lines(c.get("terms", "")), c.get("explode", True)) for c in search.get("concepts") or []]
    lim = S.Limits(**(search.get("limits") or {}))
    meta = ss.get("_bundle_meta")
    has_meta = bool(ss.get("meta_raw"))

    def queries():
        body = "\n\n".join(f"## {db}\n{S.build_query(cs, db, lim, search.get('exclude') or [])}" for db in S.DBS)
        return {"01_Search/search_strategies.txt": body.encode("utf-8-sig")}

    def screening():
        out = {"02_Screening/Records.xlsx": dataframe_to_excel_bytes(screening_export(records))}
        if ai and ai.get("decisions"):
            out["02_Screening/AI_Decisions.xlsx"] = dataframe_to_excel_bytes(A.table(records, ai).drop(columns="_key"))
        if result is not None:
            out["02_Screening/AI_Screening_Ranked.xlsx"] = dataframe_to_excel_bytes(result.predictions)
        return out

    def figures():
        import advanced
        out = {}
        for sec in M.SECTIONS:
            out |= _unzip(M.build_section_zip(meta["results"], sec, meta["settings"], ("png", "pdf"), 600), "05_Meta_analysis/")
        out |= _unzip(advanced.build_regression_zip(meta["results"]), "05_Meta_analysis/09_Meta_Regression/")
        return out

    need = "「메타분석 Figure」 화면을 한 번 열면 포함됩니다" if has_meta else "메타분석 데이터가 없습니다"
    return [
        {"name": "검색식 (6개 DB)", "ready": any(c.terms or c.headings for c in cs), "note": "검색식이 비어 있습니다", "make": queries},
        {"name": "문헌 목록 · 선별 결과", "ready": not records.empty, "note": "가져온 문헌이 없습니다", "make": screening},
        {"name": "PRISMA 흐름도", "ready": not records.empty, "note": "가져온 문헌이 없습니다",
         "make": lambda: {f"03_PRISMA/{k}": v for k, v in P.export(prisma_page.current(active, records)).items()}},
        {"name": "PDF 추출표", "ready": bool(pdf), "note": "PDF 분석 결과가 없습니다",
         "make": lambda: {"04_Extraction/PDF_Extraction.xlsx": dataframe_to_excel_bytes(pd.concat([extraction_to_dataframe(r) for r in pdf], ignore_index=True))}},
        {"name": "메타분석 그림 전체 (PNG 600 dpi + PDF)", "ready": bool(meta), "note": need, "make": figures},
        {"name": "Table S2", "ready": bool(meta and ss.get("_s2_docx")), "note": need,
         "make": lambda: {"05_Meta_analysis/Table_S2.docx": ss["_s2_docx"]}},
        {"name": "Methods 초안", "ready": bool(meta and ss.get("_bundle_methods")), "note": need,
         "make": lambda: {"06_Manuscript/Methods_draft.docx": ss["_bundle_methods"]}},
    ]


def _unzip(data: bytes, prefix: str) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {prefix + n: z.read(n) for n in z.namelist() if not n.endswith("/")}


def build(chosen: list[dict], progress=None) -> tuple[bytes, list[str]]:
    buf, failed = io.BytesIO(), []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, it in enumerate(chosen):
            if progress:
                progress(i / len(chosen), it["name"])
            try:
                for path, data in it["make"]().items():
                    z.writestr(path, data)
            except Exception as exc:  # noqa: BLE001 - 하나가 실패해도 나머지는 내보낸다
                failed.append(f"{it['name']}: {type(exc).__name__}: {exc}")
    return buf.getvalue(), failed


def render(active: str, records) -> None:
    its = items(active, records)
    with st.container(border=True):
        st.markdown("**한 번에 내보내기** — 지금까지의 결과를 zip 하나로 받습니다.")
        chosen = [it for it in its if st.checkbox(it["name"] + ("" if it["ready"] else f" — {it['note']}"),
                                                  value=it["ready"], disabled=not it["ready"],
                                                  key=f"ex_{it['name']}_{it['ready']}")]
        if st.button("zip 만들기", type="primary", width="stretch", disabled=not chosen, key="ex_build"):
            bar = st.progress(0.0, text="만드는 중...")
            st.session_state["_bundle_zip"], failed = build(chosen, lambda f, t: bar.progress(f, text=f"{t} 만드는 중..."))
            bar.empty()
            for f in failed:
                st.error(f"만들지 못했습니다 — {f}")
        if st.session_state.get("_bundle_zip"):
            st.download_button("⬇ SR_Studio_결과.zip", st.session_state["_bundle_zip"], "SR_Studio_results.zip",
                               "application/zip", width="stretch", key="ex_dl")
