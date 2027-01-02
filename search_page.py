"""「검색식 만들기 (PRESS 2015)」 화면 — search_builder.py(만들기)·search_live.py(실제 확인)·search_report.py(부록)의 화면.

세 단계: 1 검색어 넣기 → 2 버전 고르기(민감도 5단계) → 3 검색하고 저장하기.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import date

import pandas as pd
import streamlit as st

import search_builder as S
import search_live as L
from projects import load_project_state, save_project_state
from styles import hero

STATE_KEY = "search_builder"
STEPS = ["1. 검색어 넣기", "2. 버전 고르기", "3. 검색하고 저장하기"]
ROLE = {"P": "P 대상", "I": "I 중재·노출", "C": "C 대조", "O": "O 결과", "S": "S 연구 설계"}
FIELDS = (("n", "name"), ("r", "role"), ("h", "headings"), ("x", "emtree"), ("t", "terms"), ("e", "explode"))
NUM = "①②③④⑤"


def _init(active: str | None, pico: dict) -> dict:
    """저장된 상태를 한 번만 읽는다. 반환: 화면이 고쳐 쓰는 상태(개념·기준 논문·확인 결과)."""
    if "sb_state" not in st.session_state:
        saved = (load_project_state(active, STATE_KEY, None) if active else None) or {}
        _c, lim, exclude, version = S.from_state(saved)
        st.session_state["sb_state"] = {
            "concepts": saved.get("concepts") or [
                {"name": "Population", "role": "P", "headings": "", "terms": (pico or {}).get("population", ""), "explode": True},
                {"name": "Intervention", "role": "I", "headings": "", "terms": (pico or {}).get("intervention", ""), "explode": True}],
            "live": saved.get("live") or {}, "history": saved.get("history") or {}}
        for k, v in (("sb_y0", lim.year_from), ("sb_y1", lim.year_to), ("sb_eng", lim.english_only), ("sb_hum", lim.exclude_human_only),
                     ("sb_study", lim.study), ("sb_not", "\n".join(exclude)), ("sb_seeds", saved.get("seeds", "")), ("sb_ver", version),
                     ("sb_dbs", [d for d in S.DBS if d in (saved.get("dbs") or S.MAIN_DBS + ("Cochrane Library",))])):
            st.session_state[k] = v
    return st.session_state["sb_state"]


def _go(step: int) -> None:
    st.session_state["sb_step"] = STEPS[step]


def _merge(key: str, new: list[str]) -> None:
    st.session_state[key] = "\n".join(S.lines(st.session_state.get(key, "") + "\n" + "\n".join(new)))


def _apply_suggestions(i: int) -> None:
    """철자 변이(영국·미국)와 절단(*) 후보를 자유어 칸에 더한다."""
    terms = S.lines(st.session_state.get(f"sb_t{i}", ""))
    _merge(f"sb_t{i}", [x for t in terms for x in S.spelling_variants(t) + ([S.truncation_hint(t)] if S.truncation_hint(t) else [])])


def _add_picked(i: int) -> None:
    for kind, key in (("h", f"sb_h{i}"), ("t", f"sb_t{i}")):
        _merge(key, st.session_state.get(f"sb_pick{kind}{i}") or [])
        st.session_state[f"sb_pick{kind}{i}"] = []


def _lookup(c: dict) -> dict:
    """자유어로 MeSH 표목을 찾고, 찾은 표목의 공식 동의어까지 모은다."""
    heads = []
    for t in (S.lines(c["terms"]) or [c["name"]])[:4]:
        heads += [h for h in S.mesh_lookup(t.rstrip("*"))[:3] if h not in heads]
    terms = []
    for h in (S.lines(c["headings"]) + heads)[:5]:
        try:
            terms += [t for t in L.entry_terms(h) if t not in terms]
        except Exception:  # noqa: BLE001 - 동의어는 보조 정보다
            continue
    return {"h": heads, "t": terms}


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


def _concept_card(i: int, cs: list[dict]) -> None:
    c = cs[i]
    for k, name in FIELDS:
        st.session_state.setdefault(f"sb_{k}{i}", c.get(name, ""))
    with st.container(border=True):
        a, b, d = st.columns([1.3, 3, 1], vertical_alignment="bottom")
        c["role"] = a.selectbox("역할", S.ROLES, format_func=ROLE.get, key=f"sb_r{i}")
        c["name"] = b.text_input("개념 이름 (영어)", key=f"sb_n{i}", help="논문 부록에 그대로 적힙니다.")
        if len(cs) > 1 and d.button("삭제", key=f"sb_del{i}", width="stretch", icon=":material/delete:"):
            cs.pop(i)
            for k, _n in FIELDS:
                for j in range(i, len(cs) + 1):
                    st.session_state.pop(f"sb_{k}{j}", None)
            st.session_state.pop(f"sb_hits{i}", None)
            st.rerun()
        t, h = st.columns(2)
        c["terms"] = t.text_area("자유어 (한 줄에 하나)", key=f"sb_t{i}", height=170, placeholder="hindlimb unloading\nmuscle atroph*",
                                 help="제목·초록에서 찾을 말. 따옴표는 자동으로 붙습니다. 단어 끝 *는 뒤가 달라도 찾으라는 뜻입니다.")
        c["headings"] = h.text_area("MeSH 주제어 (한 줄에 하나)", key=f"sb_h{i}", height=170, placeholder="Hindlimb Suspension",
                                    help="PubMed·Cochrane에서 씁니다. 아래 버튼으로 찾을 수 있습니다.")
        b1, b2, b3 = st.columns([1.2, 1.2, 1], vertical_alignment="center")
        if b1.button("MeSH·동의어 찾기", key=f"sb_m{i}", width="stretch", icon=":material/search:"):
            with st.spinner("NCBI에서 찾는 중…"):
                st.session_state[f"sb_hits{i}"] = _lookup(c)
            if not any(st.session_state[f"sb_hits{i}"].values()):
                st.info("후보가 없거나 인터넷에 연결되지 않았습니다. 영어 용어인지 확인하세요.")
        b2.button("철자·복수형 보강", key=f"sb_s{i}", on_click=_apply_suggestions, args=(i,), width="stretch", icon=":material/spellcheck:")
        with b3.popover("세부 설정", width="stretch"):
            c["explode"] = st.toggle("하위 주제어 포함", key=f"sb_e{i}", help="MeSH explode · Emtree /exp")
            c["emtree"] = st.text_area("Embase 주제어 (Emtree)", key=f"sb_x{i}", height=100,
                                       help="비워 두면 MeSH를 그대로 씁니다. 두 용어집은 이름이 다를 수 있습니다.")
        hits = st.session_state.get(f"sb_hits{i}") or {}
        have_h, have_t = ({x.lower() for x in S.lines(c[k])} for k in ("headings", "terms"))
        new_h, new_t = [x for x in hits.get("h", []) if x.lower() not in have_h], [x for x in hits.get("t", []) if x.lower() not in have_t]
        if new_h or new_t:
            if new_h:
                st.pills("MeSH 후보", new_h, selection_mode="multi", key=f"sb_pickh{i}")
            if new_t:
                st.pills("동의어 후보 (MeSH 공식 동의어)", new_t, selection_mode="multi", key=f"sb_pickt{i}")
            n = len(st.session_state.get(f"sb_pickh{i}") or []) + len(st.session_state.get(f"sb_pickt{i}") or [])
            st.button(f"고른 {n}개 넣기" if n else "넣을 것을 눌러 고르세요", key=f"sb_add{i}", on_click=_add_picked, args=(i,), disabled=not n)


def _step_terms(cs: list[dict]) -> None:
    st.caption("같은 칸의 말은 OR, 칸끼리는 AND로 묶입니다. 보통 대상(P)과 중재(I) 두 개면 충분합니다.")
    for i in range(len(cs)):
        _concept_card(i, cs)
    if st.button("개념 추가", key="sb_add", icon=":material/add:"):
        cs.append({"name": f"Concept {len(cs) + 1}", "role": "O", "headings": "", "terms": "", "explode": True})
        st.rerun()
    with st.expander("제한·필터 (③ 균형 버전부터 적용)"):
        st.segmented_control("연구 종류 필터", list(S.STUDY_TYPES), format_func=S.STUDY_TYPES.get, key="sb_study", required=True)
        if st.session_state.get("sb_study") == "animal":
            st.caption("이 앱의 간이 필터입니다. 투고용으로는 SYRCLE 검증 필터(Hooijmans 2010; van der Mierden 2022)를 찾아 쓰고 인용하세요.")
        c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
        c1.number_input("시작 연도", 1800, 2100, key="sb_y0", placeholder="제한 없음", format="%d")
        c2.number_input("끝 연도", 1800, 2100, key="sb_y1", placeholder="제한 없음", format="%d")
        c3.toggle("영어만", key="sb_eng")
        st.toggle("사람만 대상인 문헌 제외 (동물실험 SR)", key="sb_hum")
        st.text_area("빼고 싶은 말 (NOT)", key="sb_not", height=80)
    st.button("다음: 버전 고르기", key="sb_next1", type="primary", on_click=_go, args=(1,), icon=":material/arrow_forward:", icon_position="right")


def _step_versions(state: dict, concepts, limits, exclude, sig: str) -> None:
    st.text_area("꼭 나와야 하는 논문의 PMID 또는 DOI (권장 10편 이상)", key="sb_seeds", height=100,
                 placeholder="21715682\n10.1096/fj.10-177295",
                 help="이미 아는 핵심 논문이나 기존 리뷰에 포함된 논문입니다. 검색식이 이 논문을 몇 편 찾는지로 민감도를 잽니다.")
    ready = all(c.terms or c.headings for c in concepts[:1]) and bool(S.build_query(concepts, "PubMed"))
    if st.button("실제 건수·민감도 확인", key="sb_check", type="primary", disabled=not ready, icon=":material/query_stats:"):
        bar = st.progress(0.0, "PubMed에서 확인하는 중…")
        try:
            seeds, lost = L.resolve(st.session_state["sb_seeds"])
            res = L.compare(concepts, limits, exclude, seeds, progress=bar.progress)
            res["mesh"] = L.seed_headings([s["pmid"] for s in seeds], [h for c in concepts for h in c.headings])
            state["live"] = {**res, "unresolved": lost, "sig": sig, "date": date.today().isoformat()}
        except Exception as e:  # noqa: BLE001 - 인터넷이 없어도 화면은 계속 쓴다
            st.error(f"PubMed에 연결하지 못했습니다. 인터넷을 확인하고 다시 누르세요. ({type(e).__name__})")
        bar.empty()
    live = state["live"] if state["live"].get("sig") == sig else {}
    if state["live"] and not live:
        st.warning("검색어가 바뀌었습니다. 버튼을 다시 눌러 새 건수를 확인하세요.")
    rows, seeds = live.get("rows") or {}, live.get("seeds") or []
    best = L.recommend(rows, len(seeds)) if rows else S.DEFAULT_VERSION

    def caption(v: int) -> str:
        r, out = rows.get(str(v)), ""
        if r:
            out = f"**PubMed {r['pubmed']:,}편**" + (f" · 핵심 논문 **{len(r['found'])}/{len(seeds)}편** 찾음" if seeds else "") + "  \n"
        same = v == 3 and S.build_query(concepts, "PubMed", limits, exclude, 3) == S.build_query(concepts, "PubMed", limits, exclude, 2)
        return out + S.VERSIONS[v][1] + (" (지금은 넣은 필터·제한이 없어 ②와 같습니다)" if same else "")
    with st.container(border=True):
        st.radio("쓸 버전 (위는 많이 찾고, 아래는 덜 섞입니다)", list(S.VERSIONS), key="sb_ver",
                 format_func=lambda v: f"{NUM[v - 1]} {S.VERSIONS[v][0]}" + (" — 추천" if v == best else ""),
                 captions=[caption(v) for v in S.VERSIONS])
    if rows:
        st.caption(f"{live['date']} PubMed 기준입니다. 핵심 논문이 10편 미만이면 민감도를 믿기 어려워 ②를 추천합니다.")
    if live.get("missing"):
        st.error("PubMed에 없는 말이라 검색에서 무시됩니다: **" + ", ".join(live["missing"]) + "** — 철자를 고치거나 빼세요.")
    if live.get("unresolved"):
        st.warning("PubMed에서 찾지 못한 번호: " + ", ".join(live["unresolved"]))
    if live.get("lost"):
        names = {s["pmid"]: s["title"] for s in seeds}
        st.warning(f"②에서 놓친 핵심 논문이 {len(live['lost'])}편 있습니다. 어느 개념에서 빠졌는지 보고 그 칸에 말을 더하세요.")
        st.dataframe(pd.DataFrame([{"PMID": p, "제목": names.get(p, ""), "빠진 개념": ", ".join(b) or "-"} for p, b in live["lost"].items()]),
                     hide_index=True, width="stretch")
    if live.get("mesh"):
        st.info("핵심 논문에 자주 붙어 있는데 검색식에 없는 MeSH: " + ", ".join(f"{h} ({n}편)" for h, n in live["mesh"]))
    st.button("다음: 검색하고 저장하기", key="sb_next2", type="primary" if rows else "secondary", on_click=_go, args=(2,),
              icon=":material/arrow_forward:", icon_position="right")


def _db_tab(db: str, q: str, version: int) -> None:
    link = S.db_link(db, q)
    a, b = st.columns(2)
    login = db in ("Scopus", "Web of Science")
    if link:
        a.link_button(f"{db}에서 바로 검색", link, type="primary", width="stretch", icon=":material/open_in_new:")
    if login or not link:
        (b if link else a).link_button(f"{db} 고급 검색 화면 열기", S.DB_HOME[db], width="stretch", icon=":material/open_in_new:",
                                       type="secondary" if link else "primary")
    st.code(q, language=None, wrap_lines=True)
    note = {"Scopus": "학교 계정으로 로그인한 브라우저에서 누르세요. 결과가 바로 안 나오면 검색식을 복사해 고급 검색 화면에 붙여넣으세요.",
            "Embase": "바로 검색하는 주소가 없습니다. 오른쪽 위 복사 버튼을 누른 뒤 고급 검색 화면에 붙여넣으세요.",
            "Cochrane Library": "복사해서 Search manager에 붙여넣으세요. 대부분 임상시험이라 동물실험 SR에서는 거의 안 나옵니다."
                                + (" 연도·언어 제한은 그 화면에서 고르세요." if version >= 3 else ""),
            "OpenAlex": "키워드 검색이라 개념마다 대표 자유어 하나만 씁니다."}
    note["Web of Science"] = note["Scopus"]
    if db in note:
        st.caption(note[db])
    if not link and db not in ("Embase", "Cochrane Library"):
        st.caption("검색식이 길어 주소로 열 수 없습니다. 복사해서 붙여넣으세요.")


def _step_search(active, state: dict, saved: dict, concepts, limits, exclude, version: int, queries: dict, sig: str) -> None:
    if not queries["PubMed"]:
        st.info("1단계에서 검색어를 먼저 넣으세요.")
    st.markdown(f"고른 버전: **{NUM[version - 1]} {S.VERSIONS[version][0]}**")
    st.pills("쓸 데이터베이스", S.DBS, selection_mode="multi", key="sb_dbs")
    dbs = [d for d in S.DBS if d in (st.session_state.get("sb_dbs") or [])] or ["PubMed"]
    if queries["PubMed"]:
        for tab, db in zip(st.tabs(dbs), dbs):
            with tab:
                _db_tab(db, queries[db], version)

    live = state["live"] if state["live"].get("sig") == sig else {}
    st.subheader("PRESS 2015 점검")
    checkable = [d for d in dbs if d != "OpenAlex"] or ["PubMed"]
    table = {d: S.press_check(queries[d], d, [c for c, _m in S.plan(concepts, version, limits)], limits if version >= 3 else None,
                              exclude if version >= 3 else None, live.get("missing") if d == "PubMed" else None) for d in checkable}
    bad = [{"DB": d, **r} for d, rs in table.items() for r in rs if r["판정"] in (S.FAIL, S.WARN)]
    if bad:
        merged: dict = {}                                      # 같은 내용이 여러 DB에 나오면 한 줄로
        for r in bad:
            merged.setdefault((r["판정"], r["PRESS 요소"], r["내용"]), []).append(r["DB"])
        st.warning(f"고치거나 확인할 것이 {len(merged)}개 있습니다.")
        st.markdown("\n".join(f"- {mark} **{el[2:]}** ({', '.join(ds)}): {msg}".replace("*:", "\\*:") for (mark, el, msg), ds in merged.items()))
    else:
        st.success("자동으로 찾을 수 있는 문제는 없습니다.")
    with st.expander("전체 점검표 · 다른 검색식 점검"):
        st.dataframe(pd.DataFrame([{"DB": d, **r} for d, rs in table.items() for r in rs]), hide_index=True, width="stretch")
        pdb = st.selectbox("DB", S.DBS[:-1], key="sb_pdb")
        pq = st.text_area("이미 만든 검색식 붙여넣기", key="sb_paste", height=120)
        if pq.strip():
            st.dataframe(pd.DataFrame(S.press_check(pq, pdb)), hide_index=True, width="stretch")
    st.caption("자동 점검은 흔한 실수만 잡습니다. 투고 전에 사서나 동료에게 PRESS 검토를 받고, 그 사실을 부록 14번 항목에 적으세요.")

    st.subheader("논문에 넣기")
    st.caption("부록 Word에는 줄별 건수, DB별 전체 검색식, 버전별 민감도, PRISMA-S 16항목이 들어갑니다. 모르는 값은 노란 빈칸입니다.")
    a, b = st.columns(2)
    if a.button("부록 Word 만들기", key="sb_docx", width="stretch", disabled=not queries["PubMed"], icon=":material/description:",
                type="primary"):
        import search_report
        try:
            with st.spinner("PubMed에서 줄마다 건수를 세는 중…"):
                state["history"] = {"rows": L.history(concepts, limits, exclude, version), "version": version, "sig": sig,
                                    "date": date.today().isoformat()}
        except Exception:  # noqa: BLE001 - 건수를 못 세면 빈칸으로 둔다
            st.warning("PubMed에 연결하지 못해 건수는 빈칸으로 두었습니다.")
        st.session_state["sb_docx_file"] = (sig, version, tuple(dbs), search_report.to_docx({**saved, **state}))
    made = st.session_state.get("sb_docx_file")
    if made and made[:3] == (sig, version, tuple(dbs)):
        b.download_button("내려받기", made[3], "Table_S1_search_strategy.docx", width="stretch", key="sb_dl", icon=":material/download:")
    if active and st.button("이 검색식으로 「메타분석 가능성 예측」 하기", key="sb_send", width="stretch", icon=":material/send:"):
        _send_to_feasibility(active, queries)
        st.success("보냈습니다. 「메타분석 가능성 예측」의 검색식 칸에 들어가 있습니다.")


def render(active, pico: dict) -> None:
    hero("검색식 만들기", "검색어를 넣으면 데이터베이스별 검색식을 민감도 5단계로 만들어 줍니다.", eyebrow="SEARCH STRATEGY · PRESS 2015")
    state = _init(active, pico)
    cs = state["concepts"]
    tabs = st.tabs(STEPS, key="sb_step", on_change="rerun")
    with tabs[0]:
        _step_terms(cs)
    ss = st.session_state
    limits = S.Limits(ss.get("sb_y0") or None, ss.get("sb_y1") or None, bool(ss.get("sb_eng")), bool(ss.get("sb_hum")), ss.get("sb_study") or "")
    exclude = S.lines(ss.get("sb_not") or "")
    saved = {"concepts": cs, "limits": asdict(limits), "exclude": exclude, "version": ss.get("sb_ver") or S.DEFAULT_VERSION,
             "dbs": ss.get("sb_dbs") or list(S.MAIN_DBS), "seeds": ss.get("sb_seeds") or ""}
    concepts = S.from_state(saved)[0]
    sig = L.signature(saved)
    with tabs[1]:
        _step_versions(state, concepts, limits, exclude, sig)
    version = ss["sb_ver"]
    queries = {db: S.build_query(concepts, db, limits, exclude, version) for db in S.DBS}
    saved["version"] = version
    with tabs[2]:
        _step_search(active, state, saved, concepts, limits, exclude, version, queries, sig)
    saved |= {"dbs": ss.get("sb_dbs") or ["PubMed"], "seeds": ss.get("sb_seeds") or "", "live": state["live"], "history": state["history"]}
    if active:
        save_project_state(active, STATE_KEY, saved)
