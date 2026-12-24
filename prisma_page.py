"""'PRISMA 흐름도' 화면. 계산·그림은 prisma_flow.py."""
from __future__ import annotations

import streamlit as st

import ai_screening as A
import prisma_flow as P
from projects import load_project_state, save_project_state
from styles import hero


def auto_numbers(records, import_stats: dict | None, ai_state: dict | None) -> dict:
    s = import_stats or {}
    has = not records.empty
    src = {k.rsplit(".", 1)[0]: v for k, v in (s.get("by_source") or {}).items()}
    out = {"identified": s.get("before"), "sources": src if sum(src.values()) == s.get("before") else {}, "duplicates": s.get("removed"),
           "screened": len(records) if has else None, "excluded_ai": None, "excluded_human": 0}
    if has and ai_state and ai_state.get("decisions"):
        c = A.counts(records, ai_state)
        out.update(excluded_ai=c["X_ai"], excluded_human=c["X_human"], pending=c["total"] - c["judged"], unsure=c["?"])
    return out


def _state(active) -> dict:
    return st.session_state.setdefault("prisma", load_project_state(active, P.STATE_KEY, {}) or {})


def current(active, records) -> dict:
    """내보내기 화면도 같은 수를 쓴다."""
    ai = st.session_state.get("ai_screen") or load_project_state(active, A.STATE_KEY)
    return P.compute(auto_numbers(records, st.session_state.get("import_stats"), ai), _state(active))


def render(active: str, records) -> None:
    hero("PRISMA 흐름도", "앱에 기록된 문헌 수로 PRISMA 2020 흐름도를 그립니다. 전문 단계의 수만 적으면 됩니다.",
         eyebrow="PRISMA 2020")
    saved = _state(active)
    ai = st.session_state.get("ai_screen") or load_project_state(active, A.STATE_KEY)
    auto = auto_numbers(records, st.session_state.get("import_stats"), ai)
    if auto["identified"] is None:
        st.info("「문헌 가져오기」를 거치면 찾은 문헌과 중복 수가 자동으로 채워집니다.")
    if auto.get("pending"):
        st.warning(f"AI가 아직 판정하지 않은 문헌이 {auto['pending']:,}편 있습니다. 지금 수는 중간 값입니다.")
    left, right = st.columns([2, 3])
    with left:
        v = {}
        num = lambda label, key, **k: st.number_input(label, min_value=0, value=saved.get(key), step=1,  # noqa: E731
                                                      key=f"pr_{key}", placeholder="모르면 비워 두세요", **k)
        v["sources"] = st.text_area("DB별 찾은 문헌 수 (한 줄에 하나)", saved.get("sources") if saved.get("sources") is not None
                                    else "\n".join(f"{k}: {n:,}" for k, n in auto["sources"].items()), key="pr_sources",
                                    placeholder="PubMed: 3100\nEmbase: 2900", height=96,
                                    help="올린 파일 이름으로 채웠습니다. DB 이름으로 고쳐 적으세요. 한 줄뿐이면 그림에 나누어 적지 않습니다.")
        v["excluded_more"] = num("제목·초록에서 사람이 추가로 제외한 수", "excluded_more",
                                 help="AI 판정 화면에서 X로 고친 문헌은 이미 들어 있으니 빼고 적으세요.")
        v["not_retrieved"] = num("전문을 구하지 못한 수", "not_retrieved")
        v["reasons"] = st.text_area("전문 배제 사유와 수 (한 줄에 하나)", saved.get("reasons", ""), key="pr_reasons",
                                    height=130, placeholder="Wrong population: 12\nNo extractable data: 8")
        v["included_studies"] = num("최종 포함 연구 수", "included_studies",
                                    help="비워 두면 포함 논문 수와 같게 씁니다. 한 연구가 논문 여러 편이면 연구 수를 적으세요.")
    if v != saved:
        st.session_state["prisma"] = v
        save_project_state(active, P.STATE_KEY, v)
    n = P.compute(auto, v)
    with right:
        for p in P.problems(n):
            st.error(p)
        files = P.export(n)
        st.image(files["PRISMA_2020_flow.png"], width="stretch")
        for col, (name, data) in zip(st.columns(3), files.items()):
            col.download_button(f"⬇ {name.rsplit('.', 1)[1].upper()}", data, name, width="stretch", key=f"pr_dl_{name}")
