"""「검색식 만들기 (PRESS 2015)」 화면 — search_builder.py의 화면.

개념(PICO 블록)마다 주제어·자유어 → 6개 DB 검색식 → PRESS 2015 점검 → 「메타분석 가능성 예측」으로 보내기.
"""
from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

import search_builder as S
from projects import load_project_state, save_project_state
from styles import hero

STATE_KEY = "search_builder"


def _init(active: str | None, pico: dict) -> list[dict]:
    if "sb_concepts" not in st.session_state:
        saved = load_project_state(active, STATE_KEY, None) if active else None
        st.session_state["sb_concepts"] = (saved or {}).get("concepts") or [
            {"name": "Population", "role": "P", "headings": "", "terms": (pico or {}).get("population", ""), "explode": True},
            {"name": "Intervention", "role": "I", "headings": "", "terms": (pico or {}).get("intervention", ""),
             "explode": True}]
        lim = (saved or {}).get("limits") or {}
        for k, v in (("sb_y0", lim.get("year_from") or 0), ("sb_y1", lim.get("year_to") or 0),
                     ("sb_eng", lim.get("english_only", False)), ("sb_hum", lim.get("exclude_human_only", False)),
                     ("sb_not", "\n".join((saved or {}).get("exclude") or []))):
            st.session_state[k] = v
    return st.session_state["sb_concepts"]


def _apply_suggestions(i: int) -> None:
    """철자 변이(영국·미국)와 절단(*) 후보를 자유어 칸에 더한다."""
    terms = S.lines(st.session_state.get(f"sb_t{i}", ""))
    add = []
    for t in terms:
        add += S.spelling_variants(t)
        h = S.truncation_hint(t)
        if h:
            add.append(h)
    st.session_state[f"sb_t{i}"] = "\n".join(S.lines("\n".join(terms + add)))


def _add_mesh(i: int, name: str) -> None:
    st.session_state[f"sb_h{i}"] = "\n".join(S.lines(st.session_state.get(f"sb_h{i}", "") + "\n" + name))


def _send_to_feasibility(active: str, queries: dict) -> None:
    import feasibility_page as FP
    state = FP._state(active)
    if not state.get("inputs"):
        state["inputs"] = FP._default_inputs(active, {})
    new = {"q_pubmed": queries["PubMed"], "q_epmc": queries["Europe PMC"], "q_openalex": queries["OpenAlex"]}
    state["inputs"].update(new)
    for k in new:                                        # 입력칸이 새 값으로 다시 그려지게
        st.session_state.pop(FP._k(active, "in", k), None)
    FP._save(active, state)


def render(active, pico: dict) -> None:
    hero("검색식 만들기 (PRESS 2015)",
         "개념마다 주제어(MeSH·Emtree)와 자유어를 적으면 PubMed·Embase·Scopus·Web of Science·Europe PMC·OpenAlex "
         "검색식을 만들고, PRESS 2015의 6개 요소로 점검합니다.", eyebrow="SEARCH STRATEGY")
    cs = _init(active, pico)

    st.subheader("① 개념 (같은 개념 안은 OR, 개념끼리는 AND)")
    st.caption("한 줄에 하나씩 적습니다. 여러 단어는 자동으로 따옴표로 묶고, 절단은 단어 끝에 \\*를 붙입니다(예: polyphenol\\*). "
               "결과(O) 개념은 보통 넣지 않습니다(초록에 결과가 안 적힌 문헌을 놓칩니다).")
    for i, c in enumerate(cs):
        for k, v in (("n", c["name"]), ("r", c["role"]), ("h", c["headings"]), ("t", c["terms"]), ("e", c["explode"])):
            st.session_state.setdefault(f"sb_{k}{i}", v)
        with st.container(border=True):
            a, b, d = st.columns([3, 1, 1])
            c["name"] = a.text_input("개념 이름", key=f"sb_n{i}")
            c["role"] = b.selectbox("역할", S.ROLES, key=f"sb_r{i}", help="P 대상 · I 중재/노출 · C 대조 · O 결과 · S 연구 설계")
            c["explode"] = d.toggle("하위어 포함", key=f"sb_e{i}", help="MeSH explode / Emtree /exp")
            h, t = st.columns(2)
            c["headings"] = h.text_area("주제어 (MeSH · Emtree)", key=f"sb_h{i}", height=96)
            c["terms"] = t.text_area("자유어 (제목·초록)", key=f"sb_t{i}", height=96)
            b1, b2, b3 = st.columns(3)
            b1.button("철자 변이·절단 제안 넣기", key=f"sb_s{i}", on_click=_apply_suggestions, args=(i,), width="stretch")
            if b2.button("MeSH 찾기 (NCBI, 무료)", key=f"sb_m{i}", width="stretch"):
                first = (S.lines(c["terms"]) or [c["name"]])[0].rstrip("*")
                st.session_state[f"sb_hits{i}"] = S.mesh_lookup(first)
                if not st.session_state[f"sb_hits{i}"]:
                    st.info("MeSH 후보가 없거나 인터넷에 연결되지 않았습니다. 직접 입력하세요.")
            if len(cs) > 1 and b3.button("개념 삭제", key=f"sb_del{i}", width="stretch"):
                cs.pop(i)
                for k in ("n", "r", "h", "t", "e"):
                    for j in range(i, len(cs) + 1):
                        st.session_state.pop(f"sb_{k}{j}", None)
                st.rerun()
            hits = st.session_state.get(f"sb_hits{i}") or []
            if hits:
                st.caption("MeSH 후보 — 눌러서 주제어에 넣기")
                cols = st.columns(min(len(hits), 4))
                for j, name in enumerate(hits[:8]):
                    cols[j % len(cols)].button(name, key=f"sb_hit{i}_{j}", on_click=_add_mesh, args=(i, name),
                                               width="stretch")
    if st.button("＋ 개념 추가", key="sb_add"):
        cs.append({"name": f"Concept {len(cs) + 1}", "role": "S", "headings": "", "terms": "", "explode": True})
        st.rerun()

    with st.expander("제한·필터 (기본: 없음 — 민감도 우선)"):
        c1, c2, c3 = st.columns(3)
        y0 = c1.number_input("시작 연도", 0, 2100, key="sb_y0")
        y1 = c2.number_input("끝 연도", 0, 2100, key="sb_y1")
        eng = c3.toggle("영어만", key="sb_eng")
        hum = st.toggle("사람만 대상인 문헌 제외 (동물실험 SR)", key="sb_hum")
        exclude = S.lines(st.text_area("NOT으로 뺄 자유어 (선택)", key="sb_not", height=68))
    limits = S.Limits(int(y0) or None, int(y1) or None, eng, hum)
    concepts = [S.Concept(c["name"] or "Concept", c["role"], S.lines(c["headings"]), S.lines(c["terms"]), c["explode"])
                for c in cs]
    if active:
        save_project_state(active, STATE_KEY, {"concepts": cs, "limits": asdict(limits), "exclude": exclude})

    st.subheader("② 검색식")
    queries = {db: S.build_query(concepts, db, limits, exclude) for db in S.DBS}
    tabs = st.tabs(list(S.DBS) + ["줄번호 기록"])
    for tab, db in zip(tabs, S.DBS):
        with tab:
            st.code(queries[db] or "(개념에 용어를 넣으세요)", language=None, wrap_lines=True)
            if db == "OpenAlex":
                st.caption("OpenAlex는 키워드 검색이라 개념마다 대표 자유어 하나만 씁니다.")
    with tabs[-1]:
        st.code(S.numbered_lines(concepts, limits, exclude), language=None, wrap_lines=True)
        st.caption("Ovid·Embase식 줄번호 검색 기록입니다. 논문 부록(검색 전략 보고)에 붙여넣기 좋습니다.")
    if active and st.button("PubMed · Europe PMC · OpenAlex 검색식을 「메타분석 가능성 예측」으로 보내기",
                            key="sb_send", width="stretch", type="primary"):
        _send_to_feasibility(active, queries)
        st.success("보냈습니다. 「메타분석 가능성 예측」의 검색식 칸에 들어가 있습니다.")

    st.subheader("③ PRESS 2015 점검")
    db = st.segmented_control("점검할 DB", list(S.DBS)[:4], default="PubMed", key="sb_db") or "PubMed"
    rows = S.press_check(queries[db], db, concepts, limits, exclude)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("PRESS 2015(McGowan et al., J Clin Epidemiol 2016;75:40-46)는 사서 등 다른 사람이 검색식을 동료 검토하는 "
               "지침입니다. 이 점검은 기계적으로 확인할 수 있는 흔한 실수만 거르므로, 최종 검색식은 사람의 검토를 거치세요.")
    with st.expander("이미 만든 검색식 점검하기"):
        pdb = st.selectbox("DB", list(S.DBS)[:5], key="sb_pdb")
        pq = st.text_area("검색식 붙여넣기", key="sb_paste", height=120)
        if pq.strip():
            st.dataframe(pd.DataFrame(S.press_check(pq, pdb)), hide_index=True, width="stretch")
