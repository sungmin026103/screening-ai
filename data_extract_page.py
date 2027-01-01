"""'PDF 지표 추출' 화면: PDF → 표 읽기 → 군 짝짓기 → 원본 대조·확인 → 메타분석.

숫자는 pdf_tables.py(글자 그대로), 계산·검사는 data_extraction.py. 확인하지 않은 행은 내보내지 않는다.
"""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

import data_extraction as D
import figure_auto as FA
import figure_pdf as FP
import jobs
import keepalive
import pdf_analyzer as PA
import pdf_tables as T
from projects import load_project_state, project_path, save_project_state
from styles import empty_state, hero
from upload_safety import IntakeError, extract_pdfs

STATE, JOB = "data_extract", "data_extract"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
STUDY = [("study", "연구 (저자 연도)"), ("species", "동물종"), ("sex", "성별"), ("age_wk", "주령(주)"), ("intervention", "중재물질"),
         ("dose", "용량"), ("days", "투여기간(일)"), ("route", "투여경로")]


def _pdf_file(active: str, sha: str):
    return project_path(active) / "pdfs" / f"{sha}.pdf"


def read_paper(data: bytes, name: str) -> dict:
    """PDF 한 편에서 필요한 것 전부(화면을 다시 그릴 때 PDF를 다시 읽지 않게)."""
    info = PA.analyze_pdf_bytes(data, name)
    f = {k: v.get("value", "") for k, v in info.get("fields", {}).items()}
    ev = {k: v.get("evidence", "") for k, v in info.get("fields", {}).items()}
    tables, warns = T.find_tables(data)
    text, _ = PA.extract_pdf_text(data)
    if glyph := T.broken_pm(text)[0]:
        text = text.replace(glyph, "±")
    body = PA._truncate_before_references(text)
    methods = PA._methods_section(body) or ""
    study = {"study": f.get("study", ""), "species": f.get("species", ""), "sex": f.get("sex", ""), "age_wk": D.age_weeks(f.get("age", "")),
             "intervention": f.get("intervention", ""), "dose": f.get("dose", ""), "days": D.days(f.get("duration", "")),
             "route": f.get("route", "")}
    return {"name": name, "sha": hashlib.sha256(data).hexdigest()[:20], "tables": tables, "warns": warns + ([info["warning"]] if info.get("warning") else []),
            "study": study, "evidence": {**ev, "age_wk": f"{f.get('age', '')} — {ev.get('age', '')}", "days": f"{f.get('duration', '')} — {ev.get('duration', '')}"},
            "body_n": methods, "body_stat": D.stat_sentences(body), "pairs": {}, "kinds": {}, "rows": {}}


def _save(active: str, state: dict) -> None:
    save_project_state(active, STATE, state)


def render(active: str, pico: dict, log_activity) -> None:
    hero("PDF 지표 추출", "논문 표에서 원하는 지표의 n · 평균 · SD를 원문 그대로 가져오고, 그래프로만 보고된 값은 막대 높이를 재서 읽습니다. 원본과 대조해 확인한 값만 메타분석에 들어갑니다.",
         eyebrow="DATA EXTRACTION")
    state = st.session_state.get(STATE) or load_project_state(active, STATE) or {"papers": {}, "outcomes": ""}
    st.session_state[STATE] = state

    st.subheader("① 지표와 PDF")
    outs = st.text_area("추출할 지표 (한 줄에 하나 — 이름: 표에 나올 말, 다른 말)", state["outcomes"], key="dx_outcomes", height=110,
                        placeholder="Soleus weight: soleus weight, soleus muscle, SOL\nBMD: BMD, bone mineral density",
                        help="적은 말의 단어가 표의 행(또는 열) 이름에 모두 있으면 찾습니다. 논문마다 쓰는 말이 다르면 쉼표로 더 적으세요.")
    if outs != state["outcomes"]:
        state["outcomes"] = outs
        _save(active, state)
    ups = st.file_uploader("논문 PDF (여러 개 또는 zip)", type=["pdf", "zip"], accept_multiple_files=True, key="dx_upload")
    if st.button("표 읽기", type="primary", width="stretch", disabled=not ups or jobs.is_running(active, JOB), key="dx_run"):
        try:
            blobs = extract_pdfs(ups)
        except IntakeError as exc:
            st.error(str(exc))
            blobs = []
        blobs = [(n, b) for n, b in blobs if hashlib.sha256(b).hexdigest()[:20] not in state["papers"]]
        if blobs:
            def work(ctx):
                got, bad = {}, []
                for i, (name, data) in enumerate(blobs):
                    ctx.check()
                    ctx.set(i / len(blobs), f"{i + 1}/{len(blobs)}편 · {name[:40]}")
                    try:
                        p = read_paper(data, name)
                        path = _pdf_file(active, p["sha"])
                        path.parent.mkdir(exist_ok=True)
                        path.write_bytes(data)
                        got[p["sha"]] = p
                    except Exception as exc:  # noqa: BLE001 - 한 편이 실패해도 나머지는 계속
                        bad.append(f"{name}: {type(exc).__name__}: {exc}")
                cur = load_project_state(active, STATE) or {"papers": {}, "outcomes": outs}
                cur["papers"].update(got)
                cur["failed"] = bad
                _save(active, cur)
                return cur

            def done(cur):
                st.session_state[STATE] = cur
                log_activity("📄", "PDF 표 읽기", f"{len(blobs)}편")
                return f"표 읽기 완료 — {len(blobs)}편"
            jobs.submit(active, JOB, "PDF 표 읽기", work, done, cancellable=True)
            st.rerun()
        else:
            st.info("이미 읽은 PDF입니다.")
    jobs.panel(active, JOB)
    for f in state.get("failed") or []:
        st.error(f"읽지 못했습니다 — {f}")
    if not state["papers"]:
        empty_state("PDF", "아직 읽은 논문이 없습니다", "지표를 적고 논문 PDF를 올리세요.")
        return
    outcomes = D.parse_outcomes(outs)
    if not outcomes:
        st.info("위에 지표를 한 줄 이상 적으세요. 아래는 읽은 표에 있는 이름들입니다.")
        names = sorted({r.label for p in state["papers"].values() for t in p["tables"] for r in t.rows if r.label})
        st.dataframe(pd.DataFrame({"표에 있는 이름": names}), hide_index=True, width="stretch", height=260)
        return

    st.subheader("② 논문별 확인")
    papers = list(state["papers"].values())
    status = [_status(p, outcomes) for p in papers]
    st.dataframe(pd.DataFrame([{"논문": p["study"]["study"] or p["name"], "파일": p["name"], **s} for p, s in zip(papers, status)]),
                 hide_index=True, width="stretch")
    pick = st.selectbox("확인할 논문", range(len(papers)), key="dx_pick",
                        format_func=lambda i: f"{'✓ ' if status[i]['남은 행'] == 0 and status[i]['확인'] else ''}{papers[i]['study']['study'] or papers[i]['name']}")
    _paper(active, state, papers[min(pick, len(papers) - 1)], outcomes, pico)
    _export(active, state, log_activity)


def _status(p: dict, outcomes) -> dict:
    hit = sum(any(D.orientation(t, terms) for _, terms in outcomes) for t in p["tables"])
    rows = p["rows"].values()
    ok = sum(bool(r.get("ok")) for r in rows)
    return {"지표가 있는 표": hit, "확인": ok, "남은 행": len(p["rows"]) - ok, "연구 정보": "확인함" if p.get("study_ok") else "확인 전"}


def _paper(active, state, p, outcomes, pico) -> None:
    sha = p["sha"]
    for w in p["warns"]:
        st.warning(w)
    _study(active, state, p)
    path = _pdf_file(active, sha)
    data = path.read_bytes() if path.exists() else None
    tabs = [(i, t) for i, t in enumerate(p["tables"]) if any(D.orientation(t, terms) for _, terms in outcomes)]
    for i, t in tabs:
        with st.container(border=True):
            _table(active, state, p, i, t, outcomes, data, pico)
    missing = [n for n, terms in outcomes if not any(D.orientation(t, terms) for _, t in tabs)]
    if missing:
        st.info("표에서 찾지 못한 지표: " + ", ".join(missing) + ". 그래프로만 보고했을 수 있습니다. 아래 '그래프에서 읽기'를 쓰세요.")
    if data:
        _figures(active, state, p, outcomes, missing, data)
    if st.button("이 논문 지우기", key=f"dx_del_{sha}"):
        state["papers"].pop(sha)
        path.unlink(missing_ok=True)
        _save(active, state)
        st.rerun()


def _study(active, state, p) -> None:
    sha, s = p["sha"], p["study"]
    with st.expander("연구 정보" + (" ✓ 확인함" if p.get("study_ok") else " — 원문 근거와 비교하고 확인하세요"), expanded=not p.get("study_ok")):
        new = {}
        cols = st.columns(4)
        for k, (key, label) in enumerate(STUDY):
            v = cols[k % 4].text_input(label, "" if s.get(key) is None else str(s[key]), key=f"dx_s_{sha}_{key}")
            ev = str(p["evidence"].get(key, "")).strip(" —")
            if ev:
                cols[k % 4].caption(ev[:160])
            if key in ("age_wk", "days"):
                v = pd.to_numeric(v, errors="coerce")
                v = None if pd.isna(v) else float(v)
            new[key] = v
        ok = st.checkbox("연구 정보를 원문과 비교해 확인했습니다", bool(p.get("study_ok")), key=f"dx_sok_{sha}")
        if new != s or ok != bool(p.get("study_ok")):
            p["study"], p["study_ok"] = new, ok
            _save(active, state)
            st.rerun()


@st.cache_data(show_spinner=False, max_entries=60)
def _image(sha: str, page: int, bbox: tuple, marks: tuple, rotate: int, _data: bytes):
    return T.render(_data, page, bbox, list(marks), rotate=rotate)


@st.cache_data(show_spinner=False, max_entries=400)
def _ocr(sha: str, page: int, boxes: tuple, rotate: int, _data: bytes, _cells) -> list[str]:
    return T.ocr_check(_data, page, _cells, rotate)


def _table(active, state, p, ti, t, outcomes, data, pico) -> None:
    sha, key = p["sha"], f"{p['sha']}_{ti}"
    st.markdown(f"**Table {t.name}** (p.{t.page}) — {t.caption[:200]}")
    hows = {D.orientation(t, terms) for _, terms in outcomes} - {""}
    if len(hows) > 1:
        st.warning("찾는 말이 행과 열 양쪽에 있습니다. 지표의 '표에 나올 말'을 더 자세히 적으세요.")
    how = "row" if "row" in hows else "col"
    groups = D.groups_of(t, how)
    names = [f"{i + 1}. {g or '(이름 없음)'}" for i, g in enumerate(groups)]
    saved = p["pairs"].get(ti)
    if saved is None:
        saved = D.suggest_pairs(groups, f"{p['study'].get('intervention', '')} {pico.get('intervention', '')}")
    c2, c3 = st.columns([4, 1])
    treat = c2.multiselect("중재군", list(range(len(groups))), [a for a, _ in saved], key=f"dx_t_{key}", format_func=lambda i: names[i])
    kind = c3.selectbox("± 뒤의 값", ["자동", "SD", "SEM"], index=["", "SD", "SEM"].index(p["kinds"].get(ti, "")), key=f"dx_k_{key}")
    pairs, was = [], dict(saved)
    for a in treat:
        opts = [None] + [i for i in range(len(groups)) if i != a]
        b = st.selectbox(f"{names[a]} 의 대조군", opts, opts.index(was[a]) if was.get(a) in opts else 0, key=f"dx_c_{key}_{a}",
                         format_func=lambda i: "고르세요" if i is None else names[i],
                         help="질환 모델 연구라면 정상군이 아니라 '질환 유발 + 무처치' 군이 보통 맞습니다.")
        if b is not None:
            pairs.append((a, b))
    if len({b for _, b in pairs}) < len(pairs):
        st.caption("여러 중재군이 같은 대조군을 씁니다. 메타분석에서 대조군이 겹쳐 세어지는 점을 Methods에 적으세요.")
    kind = "" if kind == "자동" else kind
    if pairs != p["pairs"].get(ti) or kind != p["kinds"].get(ti, ""):
        p["pairs"][ti], p["kinds"][ti] = pairs, kind
    rows, skips = [], []
    for name, terms in outcomes:
        for r in D.build(t, name, terms, pairs, p["body_n"], p["body_stat"], kind):
            (skips if "skip" in r else rows).append(r)
    for r in skips:
        st.warning(r["skip"])
    marks = tuple((c.bbox, col) for r in rows for c, col in zip(r["cells"], ("#d9480f", "#2f6aa8")) if c)
    if data:
        st.image(_image(sha, t.page, t.bbox, marks, t.rotate, data))
        if marks:
            st.caption("주황 = 중재군, 파랑 = 대조군")
    for f in t.flags:
        st.warning(f)
    if t.notes:
        st.caption("표 아래 설명: " + t.notes[:500])
    live = {_rid(p, ti, r) for r in rows}
    for old in [k for k, v in p["rows"].items() if v.get("table") == ti and k not in live]:
        p["rows"].pop(old)                                       # 더는 고르지 않은 군·지표의 '확인'이 남아 나가지 않게
        _save(active, state)
    if not rows:
        st.info("중재군과 그 대조군을 고르면 값을 가져옵니다.")
        return
    cells = [c for r in rows for c in r["cells"] if c]
    check = dict(zip(map(id, cells), _ocr(sha, t.page, tuple(c.bbox for c in cells), t.rotate, data, cells))) if data else {}
    for k, r in enumerate(rows):
        _row(active, state, p, ti, r, check)


@st.cache_data(show_spinner="PDF에서 그림을 찾는 중...", max_entries=60)
def _find_figs(sha: str, _data: bytes):
    return FP.find_figures(_data)


@st.cache_data(show_spinner="그래프를 자르는 중...", max_entries=60)
def _panels(sha: str, k: int, _data: bytes, _fig):
    png = FP.image(_data, _fig)
    boxes = FA.find_panels(png)
    return (FA.panels_overlay(png, boxes) if boxes else png), [FA.crop_bytes(png, b) for b in boxes]


@st.cache_data(show_spinner="그래프를 읽는 중...", max_entries=200)
def _read_graph(png: bytes, manual: tuple | None):
    try:
        r = FA.analyze(png, manual)
    except Exception as exc:  # noqa: BLE001 - 읽지 못하는 그림 하나가 화면 전체를 멈추지 않게
        return {"items": [], "overlay": None, "ok": False, "messages": [f"이 그래프는 읽지 못했습니다({type(exc).__name__}). 「Figure 값 추출」의 직접 찍기를 쓰세요."]}
    return {"items": [{"label": i.label, "mean": i.mean, "error": i.error, "sure": i.sure} for i in r.items], "overlay": r.overlay,
            "messages": r.messages, "ok": r.ok}


def _figures(active, state, p, outcomes, missing, data) -> None:
    """그래프에서 읽기: 지표마다 그림 → 그래프 칸 → 막대 두 개. 고른 것은 p["reads"]에 남는다."""
    sha, figs = p["sha"], _find_figs(p["sha"], data)
    reads = p.setdefault("reads", [])
    with st.container(border=True):
        st.markdown("**그래프에서 읽기** — 막대그래프의 높이와 오차 막대를 재서 근삿값을 구합니다")
        if not figs:
            st.caption("이 PDF에서 그림을 찾지 못했습니다. 캡처해서 「Figure 값 추출」에 올리세요.")
            return
        names = [n for n, _ in outcomes]
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        name = c1.selectbox("지표", names, names.index(missing[0]) if missing else 0, key=f"dx_gn_{sha}")
        if c2.button("그래프 추가", key=f"dx_ga_{sha}", width="stretch"):
            terms = dict(outcomes)[name]
            hit = [i for i, f in enumerate(figs) if D.matches(f.caption, terms)]
            reads.append({"id": hashlib.sha1(f"{name}{len(reads)}{pd.Timestamp.now().value}".encode()).hexdigest()[:10], "outcome": name,
                          "fig": hit[0] if hit else 0, "hit": bool(hit)})
            _save(active, state)
            st.rerun()
    live = set()
    for rd in list(reads):
        if rd["outcome"] in names:
            with st.container(border=True):
                live |= _graph(active, state, p, rd, figs, data)
    for old in [k for k, v in p["rows"].items() if str(v.get("table")).startswith("fig") and k not in live]:
        p["rows"].pop(old)                                       # 지표·막대를 바꾸면 예전 '확인'은 버린다
        _save(active, state)


def _graph(active, state, p, rd, figs, data) -> set:
    """그래프 하나. 돌려주는 것: 지금 화면에 있는 행 번호."""
    sha, key, was = p["sha"], rd["id"], dict(rd)
    h1, h2 = st.columns([4, 1], vertical_alignment="center")
    h1.markdown(f"**{rd['outcome']}** — 그래프에서 읽기")
    if h2.button("빼기", key=f"dx_gx_{key}", width="stretch"):
        p["reads"].remove(rd)
        _save(active, state)
        st.rerun()
    if not rd["hit"]:
        st.caption("그림 제목에서 이 지표를 찾지 못해 첫 그림을 열었습니다. 맞는 그림을 고르세요.")
    k = st.selectbox("그림", range(len(figs)), min(rd["fig"], len(figs) - 1), key=f"dx_gf_{key}",
                     format_func=lambda i: f"Fig. {figs[i].name} (p.{figs[i].page}) {figs[i].caption[:90]}")
    fig = figs[k]
    whole, parts = _panels(sha, k, data, fig)
    st.image(whole)
    st.caption(fig.caption[:900])
    if not parts:
        st.warning("이 그림에서 축이 있는 그래프를 찾지 못했습니다. 캡처해서 「Figure 값 추출」에 올리세요.")
        return set()
    old = rd.get("panel", 0) if k == rd["fig"] else 0
    pi = st.selectbox("그래프 번호 (위 그림의 파란 네모)", range(len(parts)), min(old, len(parts) - 1), key=f"dx_gp_{key}_{k}",
                      format_func=lambda i: str(i + 1))
    spot = f"{key}_{k}_{pi}"
    manual = tuple(rd["axis"][spot]) if spot in rd.get("axis", {}) else None
    got = _read_graph(parts[pi], manual)
    if got["overlay"]:
        st.image(got["overlay"], width=620)
        st.caption("초록 = 읽은 눈금, 파랑 = 평균, 빨강 = 오차 막대 끝. 세 가지가 모두 그림과 맞아야 합니다.")
    for m in got["messages"]:
        st.warning(m)
    with st.popover("축 눈금 값 고치기"):
        a1, a2 = st.columns(2)
        lo = a1.text_input("가장 아래 눈금", key=f"dx_lo_{spot}")
        hi = a2.text_input("가장 위 눈금", key=f"dx_hi_{spot}")
        if st.button("이 값으로 다시 계산", key=f"dx_ax_{spot}"):
            v = pd.to_numeric(pd.Series([lo, hi]), errors="coerce")
            if v.isna().any() or v[0] >= v[1]:
                st.error("숫자 두 개를 넣으세요. 위 눈금이 더 커야 합니다.")
            else:
                rd.setdefault("axis", {})[spot] = [float(v[0]), float(v[1]), False]
                _save(active, state)
                st.rerun()
    items, rows = got["items"], set()
    if got["ok"] and len(items) >= 2:
        opts = [None, *range(len(items))]
        lab = lambda i: "고르세요" if i is None else f"{i + 1}번 {items[i]['label']}".strip()  # noqa: E731
        same = rd.get("spot") == spot
        c = st.columns([2, 2, 1])
        a = c[0].selectbox("중재군 막대", opts, opts.index(rd.get("a")) if same and rd.get("a") in opts else 0, key=f"dx_g1_{spot}", format_func=lab)
        b = c[1].selectbox("대조군 막대", opts, opts.index(rd.get("b")) if same and rd.get("b") in opts else 0, key=f"dx_g2_{spot}", format_func=lab)
        kinds = ["자동", "SD", "SEM"]
        kind = c[2].selectbox("오차 막대", kinds, kinds.index(rd.get("kind") or "자동"), key=f"dx_gk_{key}")
        rd.update(spot=spot, a=a, b=b, kind="" if kind == "자동" else kind)
        if a is not None and a == b:
            st.error("중재군과 대조군이 같은 막대입니다.")
        elif a is not None and b is not None:
            n1 = c[0].text_input("중재군 이름", items[a]["label"], key=f"dx_n1_{spot}_{a}")
            n2 = c[1].text_input("대조군 이름", items[b]["label"], key=f"dx_n2_{spot}_{b}")
            r = D.from_figure(rd["outcome"], fig, pi, items, (a, b), (n1, n2), p["body_n"], p["body_stat"], rd["kind"])
            ti = f"fig{spot}{'m' if manual else ''}"
            _row(active, state, p, ti, r, {})
            rows.add(_rid(p, ti, r))
    rd.update(fig=k, panel=pi)
    if rd != was:
        _save(active, state)
    return rows


def _rid(p, ti, r) -> str:
    return hashlib.sha1(repr((p["sha"], ti, r["outcome"], r["label"], r["treat"], r["control"], r["kind"])).encode()).hexdigest()[:14]


def _row(active, state, p, ti, r, check) -> None:
    rid = _rid(p, ti, r)
    auto = {**D.record(r, p["study"]), "Note_source": f"{p['name']} · {D.source_text(r)}"}
    cur = p["rows"].setdefault(rid, {"ok": False, "edit": {}, "table": ti})
    rec = {**auto, **cur["edit"]}
    ocr = {check.get(id(c), "unread") for c in r["cells"] if c}
    issues = list(r["issues"]) + (["그림으로 다시 읽은 숫자와 다릅니다. 원본과 꼭 대조하세요"] if "diff" in ocr else [])
    fixed = {k for k in cur["edit"]}
    with st.container(border=True):
        st.markdown(f"**{r['outcome']}** · {r['label']}  \n{r['treat'] or '(이름 없음)'} **vs** {r['control'] or '(이름 없음)'}")
        cols = [c for _ in range(2) for c in st.columns(4)]
        edit = {}
        for col, (key, label) in zip(cols, (("Mean_treat", "중재 평균"), ("SD_treat", "중재 SD"), ("N_treat", "중재 n"), ("Unit", "단위"),
                                            ("Mean_control", "대조 평균"), ("SD_control", "대조 SD"), ("N_control", "대조 n"),
                                            ("dose", "용량"))):
            v = col.text_input(label + (" ✎" if key in fixed else ""), "" if rec.get(key) is None else f"{rec[key]:g}" if isinstance(rec[key], float)
                               else str(rec[key]), key=f"dx_r_{rid}_{key}")
            if key in D.NUMERIC:
                num = pd.to_numeric(v.replace(",", ""), errors="coerce") if v.strip() else None
                v = None if num is None or pd.isna(num) else float(num)
                same = (v is None and auto[key] is None) or (v is not None and auto[key] is not None and abs(v - auto[key]) <= 1e-4 * max(1, abs(v)))
            else:
                same = v == str(auto[key] or "")
            if not same:
                edit[key] = v
        st.caption(D.source_text(r) + (" · 그림 대조 일치" if ocr == {"same"} else " · 그림 대조 못 함" if "unread" in ocr else ""))
        for x in issues:
            st.markdown(f":orange[⚠ {x}]")
        rec = {**auto, **edit}
        gaps = [g for g in D.ready(rec) if not g.startswith("Study")]             # 연구 이름은 위 "연구 정보"에서 확인한다
        if gaps:
            st.markdown(":red[채워야 확인할 수 있습니다: " + ", ".join(gaps) + "]")
        ok = st.checkbox("원본 그래프와 맞습니다 (확인)" if r.get("where") else "원본 표와 같습니다 (확인)", bool(cur["ok"]) and not gaps, disabled=bool(gaps), key=f"dx_ok_{rid}_{bool(gaps)}")
    new = {"ok": ok and not gaps, "edit": edit, "table": ti, "rec": {**rec, "Note_source": auto["Note_source"] + (
        " · 직접 고침: " + ", ".join(sorted(edit)) if edit else "")}}
    if new != cur:
        if cur.get("ok") and new["ok"] and any(new["rec"].get(k) != cur.get("rec", {}).get(k) for k in D.NUMERIC):
            new["ok"] = False                                    # 확인한 뒤 숫자가 바뀌면 다시 확인받는다
            keepalive.forget(f"dx_ok_{rid}")
        p["rows"][rid] = new
        _save(active, state)


def confirmed(state: dict) -> tuple[list[dict], int]:
    """(내보낼 행, 연구 정보를 확인하지 않아 빠진 행 수)."""
    out, held = [], 0
    names = {n for n, _ in D.parse_outcomes(state["outcomes"])}
    for p in state["papers"].values():
        for r in p["rows"].values():
            if not r.get("ok") or r["rec"].get("Outcome") not in names:
                continue
            if not p.get("study_ok") or not str(p["study"].get("study") or "").strip():
                held += 1
                continue
            s = p["study"]
            out.append({**r["rec"], "Study": s["study"], "Intervention": s["intervention"], "Intervention_day": s["days"],
                        "Species": s["species"], "Gender": s["sex"], "Species_age_wk": s["age_wk"], "Route": s["route"]})
    return out, held


def _export(active, state, log_activity) -> None:
    st.subheader("③ 메타분석으로")
    recs, held = confirmed(state)
    if held:
        st.warning(f"연구 정보를 확인하지 않은(또는 연구 이름이 빈) 논문의 행 {held}개는 빠집니다.")
    if not recs:
        st.caption("확인한 행이 없습니다. 위에서 값을 원본과 비교하고 확인하세요.")
        return
    dup = pd.DataFrame(recs).duplicated(["Study", "Outcome", *D.NUMERIC]).sum()
    if dup:
        st.warning(f"숫자가 똑같은 행이 {dup}개 있습니다. 같은 값을 두 번 확인하지 않았는지 보세요.")
    data = D.workbook(recs)
    c1, c2 = st.columns(2)
    c1.download_button(f"⬇ 추출 엑셀 (확인한 {len(recs)}행)", data, "Extracted_Data.xlsx", XLSX, width="stretch", key="dx_xlsx")
    if c2.button("메타분석 Figure로 보내기", type="primary", width="stretch", key="dx_send",
                 help="메타분석 화면에 올려 둔 파일이 있으면 이 자료로 바뀝니다."):
        files = [("Extracted_Data.xlsx", XLSX, data)]
        save_project_state(active, "meta_files", files)
        keepalive.forget("meta_upload")
        st.session_state.setdefault(keepalive.FILES, {})["meta_upload_v37"] = (files, 0, True)
        log_activity("📊", "추출 자료를 메타분석으로", f"{len(recs)}행")
        st.session_state.nav = "meta"
        st.rerun()
