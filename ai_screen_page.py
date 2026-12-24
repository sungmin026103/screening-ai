"""'AI 판정 (O/X)' 화면. 판정 로직은 ai_screening.py(사람 라벨 없이 로컬 LLM이 초록을 한 편씩 읽는다)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import ai_screening as A
import jobs
from feasibility import llm_local as LL
from projects import load_project_state, save_project_state
from styles import empty_state, hero
from utils import dataframe_to_excel_bytes

JOB, PULL = "ai_screen", "ai_pull"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
DEFAULT_MODEL = "qwen2.5:7b"        # tools/bench_ai_screening.py로 고름, Apache-2.0
MODELS = {"qwen2.5:7b": "권장 · 4.7GB · 메모리 8GB 이상"}


@st.cache_data(ttl=10, show_spinner=False)
def _ollama() -> tuple[bool, list[str]]:
    ok = LL.ollama_available()
    return ok, LL.ollama_models() if ok else []


def _setup(active: str, models: list[str], ok: bool) -> None:
    with st.container(border=True):
        if not ok:
            st.markdown("**처음 한 번만: Ollama 설치**")
            st.markdown("AI 판정은 내 PC에서 도는 무료 AI(Ollama)를 씁니다. 초록이 밖으로 나가지 않습니다.\n\n"
                        "1. [ollama.com/download](https://ollama.com/download)에서 설치하고 실행합니다.\n"
                        "2. 아래 '다시 확인'을 누릅니다.")
            if st.button("다시 확인", key="ais_retry", type="primary"):
                _ollama.clear()
                st.rerun()
            return
        st.markdown("**AI 모델 받기**")
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        pick = c1.selectbox("모델", list(MODELS), format_func=lambda m: f"{m} — {MODELS[m]}", key="ais_pull_model")
        if c2.button("받기", key="ais_pull", type="primary", width="stretch",
                     disabled=pick in models or jobs.is_running(active, PULL)):
            jobs.submit(active, PULL, f"AI 모델 받기 ({pick})", lambda ctx: A.pull_model(pick, ctx),
                        lambda m: (_ollama.clear(), f"{m} 준비 완료")[1], cancellable=True)
            st.rerun()
        jobs.panel(active, PULL)


def render(active: str, records, pico: dict, log_activity) -> None:
    hero("AI 판정 (O/X)", "AI가 초록을 한 편씩 읽고 O · X · ?를 정합니다. 제외(X)에는 항상 기준과 원문 근거 문장이 붙고, "
         "애매하면 ?로 남깁니다.", eyebrow="AI SCREENING")
    if records.empty:
        empty_state("◇", "판정할 문헌이 없습니다", "먼저 「문헌 가져오기」에서 검색 결과를 올리세요.")
        return
    if not (A._s(pico.get("population")) and A._s(pico.get("intervention"))):
        st.warning("「PICO 설정」에서 대상(P)과 중재(I)를 먼저 적어 주세요. AI는 이 두 가지와 배제기준으로 판정합니다.")
        return
    ok, models = _ollama()
    running = jobs.is_running(active, JOB)
    if not running and (not ok or not models):
        _setup(active, models, ok)
    state = st.session_state.get("ai_screen") or load_project_state(active, A.STATE_KEY)

    if models or running:
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        pref = (state or {}).get("model") or DEFAULT_MODEL
        opts = models or [pref]
        model = c1.selectbox("AI 모델 (내 PC의 Ollama)", opts, index=opts.index(pref) if pref in opts else 0,
                             key="ais_model", disabled=running)
        if model != DEFAULT_MODEL and not running:
            st.caption(f"시험해 본 모델 중에는 {DEFAULT_MODEL}가 가장 정확했습니다. 다른 모델은 적격 문헌을 잘못 제외할 수 있습니다.")
            if DEFAULT_MODEL not in models:
                _setup(active, models, ok)
        same = bool(state) and state.get("fingerprint") == A.fingerprint(pico, model)
        left = len(records) - (A.counts(records, state)["judged"] if same else 0)
        if state and not same:
            st.warning("PICO·배제기준이나 모델이 이전 판정 때와 다릅니다. 다시 시작하면 이전 AI 판정과 직접 고친 판정은 지워집니다.")
        label = "모두 판정했습니다" if left == 0 else f"이어서 판정 ({left:,}편)" if same and left < len(records) \
            else f"AI 판정 시작 ({left:,}편)"
        if c2.button(label, type="primary", width="stretch", disabled=running or left == 0, key="ais_run"):
            recs, pc = records.copy(), dict(pico)

            def _done(s):
                st.session_state["ai_screen"] = s
                c = A.counts(st.session_state.records, s)
                log_activity("🤖", "AI 판정 완료", f"O {c['O']:,} · X {c['X']:,} · ? {c['?']:,}")
                return f"AI 판정 완료 — O {c['O']:,} · X {c['X']:,} · ? {c['?']:,}"
            st.session_state.pop("ai_screen", None)
            jobs.submit(active, JOB, "AI 판정", lambda ctx: A.run(
                recs, pc, model, state, ctx, save=lambda s: save_project_state(active, A.STATE_KEY, s)),
                _done, cancellable=True)
            st.rerun()
    jobs.panel(active, JOB)
    if jobs.is_running(active, JOB):
        return
    if models:
        _compare(active, records, pico, model)
    if not state or not state.get("decisions"):
        st.caption("PICO와 가까운 문헌부터 판정하고 10편마다 저장합니다. 중간에 멈춰도 이어서 할 수 있습니다. "
                   "그래픽카드가 없는 PC에서는 한 편에 1분쯤 걸려, 1,000편이면 17시간쯤 됩니다.")
        return
    st.session_state["ai_screen"] = state
    _results(active, records, state)


def _compare(active: str, records, pico: dict, model: str) -> None:
    """이미 사람이 판정한 문헌으로 AI 성능 재기."""
    with st.expander("내 판정과 비교 — 이 주제에서 AI가 얼마나 맞는지 재기"):
        st.caption("이미 O/X를 매긴 엑셀(제목 열과 판정 열)을 올리면, 프로젝트 문헌과 제목으로 맞춰 AI에게 같은 문헌을 판정시키고 비교합니다. "
                   "적격 문헌은 최대 절반까지 넣고 나머지는 부적격에서 무작위로 뽑습니다.")
        up = st.file_uploader("판정한 엑셀", type=["xlsx", "xls", "csv"], key="ais_label_file")
        if not up:
            return
        book = {"csv": pd.read_csv(up)} if up.name.lower().endswith("csv") else pd.read_excel(up, sheet_name=None)
        c = st.columns(4)
        sheet = c[0].selectbox("시트", list(book), key="ais_label_sheet")
        df = book[sheet]
        names = [str(x) for x in df.columns]
        guess = lambda pats, d=0: next((i for i, n in enumerate(names) if any(p in n.lower() for p in pats)), d)  # noqa: E731
        tcol = c[1].selectbox("제목 열", names, guess(("title", "제목")), key=f"ais_label_t_{sheet}")
        lcol = c[2].selectbox("판정 열", names, guess(("human_label", "label", "판정", "o/x")), key=f"ais_label_l_{sheet}")
        n = c[3].selectbox("비교할 편수", [40, 100, 200], key="ais_label_n")
        labels = A.match_labels(records, df.iloc[:, names.index(tcol)], df.iloc[:, names.index(lcol)])
        o = sum(v == "O" for v in labels.values())
        st.caption(f"프로젝트 문헌과 맞은 판정: O {o:,}편 · X {len(labels) - o:,}편")
        if not labels:
            return
        rows = A.pick_for_test(labels, n)
        if st.button(f"AI에게 {len(rows)}편 판정시켜 비교", key="ais_label_run", type="primary", disabled=jobs.is_running(active, JOB)):
            _submit(active, records.iloc[rows].reset_index(drop=True), pico, model, "AI 성능 비교")
        state = load_project_state(active, A.STATE_KEY)
        if state and state.get("fingerprint") == A.fingerprint(pico, model):
            r = A.compare(records, labels, rows, state)
            if r["n_o"] + r["n_x"]:
                m = st.columns(3)
                m[0].metric("적격을 놓치지 않은 비율", "—" if r["recall"] is None else f"{r['recall'] * 100:.0f}%")
                m[1].metric("95% 하한", "—" if r["recall"] is None else f"{r['recall_low'] * 100:.0f}%")
                m[2].metric("부적격을 걸러 낸 비율", "—" if r["saved"] is None else f"{r['saved'] * 100:.0f}%")
                st.dataframe(pd.DataFrame([{"내 판정": h, "AI O": r[h + "O"], "AI ?": r[h + "?"], "AI X": r[h + "X"]} for h in "OX"]),
                             hide_index=True, width="stretch")
                if r["missed"]:
                    st.error(f"내가 O로 판정한 문헌 {len(r['missed'])}편을 AI가 X로 판정했습니다. 이유를 보고 PICO 문구를 고치세요.")
                    t = A.table(records, state)
                    st.dataframe(t[t["_key"].isin(r["missed"])][["제목", "제외 기준", "이유", "근거 문장"]], hide_index=True, width="stretch")


def _submit(active, recs, pico, model, label) -> None:
    pc = dict(pico)
    state = load_project_state(active, A.STATE_KEY)

    def done(s):
        st.session_state["ai_screen"] = s
        return f"{label} 완료"
    st.session_state.pop("ai_screen", None)
    jobs.submit(active, JOB, label, lambda ctx: A.run(recs, pc, model, state, ctx, save=lambda s: save_project_state(active, A.STATE_KEY, s)),
                done, cancellable=True)
    st.rerun()


def _results(active: str, records, state: dict) -> None:
    def save():
        save_project_state(active, A.STATE_KEY, state)

    c = A.counts(records, state)
    m = st.columns(4)
    m[0].metric("O · 포함 후보", f"{c['O']:,}편")
    m[1].metric("? · 사람 확인 필요", f"{c['?']:,}편")
    m[2].metric("X · 제외", f"{c['X']:,}편")
    m[3].metric("아직 판정 전", f"{c['total'] - c['judged']:,}편")

    tab = A.table(records, state)
    view = st.segmented_control("보기", ["?", "O", "X", "X 무작위 확인"],
                                default=next((v for v in "?OX" if c[v]), "?"), key="ais_view") or "?"
    if view == "X 무작위 확인":
        st.caption("AI가 제외한 문헌에 적격 문헌이 섞였는지 확인합니다. 무작위로 뽑은 문헌만 읽으면 놓친 비율의 상한을 "
                   "계산해 줍니다. 논문에서 AI 선별을 방어할 근거가 됩니다.")
        a, b = st.columns([2, 1], vertical_alignment="bottom")
        n = a.selectbox("확인할 편수", [50, 100, 200, 300], index=1, key="ais_check_n")
        if b.button("표본 뽑기", key="ais_check", width="stretch", disabled=c["X_ai"] == 0):
            A.make_check(state, n)
            save()
            st.rerun()
        if not state.get("check"):
            return
        s = A.check_stats(state)
        if s["complete"]:
            (st.success if s["missed"] == 0 else st.error)(
                f"{s['checked']}편을 확인해 놓친 적격 문헌 {s['missed']}편 — AI 제외 {s['pool']:,}편 가운데 적격 문헌은 "
                f"95% 신뢰수준에서 최대 {s['upper'] * 100:.1f}%(약 {s['upper'] * s['pool']:.0f}편)입니다."
                + ("" if s["missed"] == 0 else " PICO 문구를 고쳐 다시 판정하는 것을 권합니다."))
        else:
            st.info(f"{s['checked']}/{s['sample']}편 확인. 모두 확인하면 상한을 계산합니다.")
        show = tab[tab["_key"].isin(state["check"])]
    else:
        show = tab[tab["최종 판정"] == view]
    if show.empty:
        st.caption("해당하는 문헌이 없습니다.")
    else:
        st.caption("'사람 확인' 칸에서 O나 X를 고르면 AI 판정 대신 그것이 최종 판정이 됩니다."
                   + (" 처음 500편만 표시합니다." if len(show) > 500 else ""))
        show = show.head(500).reset_index(drop=True)
        cols = ["사람 확인", "제목", "초록", "AI 판정", "제외 기준", "이유", "근거 문장", "연도"]
        ed = st.data_editor(show[cols], hide_index=True, width="stretch", height=460, disabled=cols[1:],
                            key=f"_ais_ed_{view}_{state.get('rev', 0)}",
                            column_config={"사람 확인": st.column_config.SelectboxColumn(options=["", "O", "X"], width="small"),
                                           "제목": st.column_config.TextColumn(width="large")})
        changed = False
        for k, old, new in zip(show["_key"], show["사람 확인"], ed["사람 확인"].fillna("")):
            if new != old:
                state["decisions"][k].pop("human", None)
                if new:
                    state["decisions"][k]["human"] = new
                changed = True
        if changed:
            state["rev"] = state.get("rev", 0) + 1
            save()
            st.rerun()
    st.download_button("⬇ 판정 결과 엑셀 (전체)", dataframe_to_excel_bytes(tab.drop(columns="_key")), "AI_Decisions.xlsx", XLSX,
                       type="primary", width="stretch", key="ais_dl")
    st.warning("AI 판정만으로는 성능이 검증된 것이 아닙니다. O와 ?는 사람이 읽고, 논문에 쓰려면 'X 무작위 확인'이나 "
               "「AI 선별 검증 (200편)」 결과를 함께 보고하세요.")
