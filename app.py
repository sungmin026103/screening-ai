from __future__ import annotations

from pathlib import Path
import html
import io
import json
import os
import zipfile

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dedup import deduplicate_records, screening_export
from importers import combine_uploads
from projects import (
    backup_project, can_restore_backup, create_project, delete_project, list_projects, list_trash, load_pico, load_records,
    rename_project, save_pico, save_records, project_progress, purge_project, restore_backup, restore_project,
    load_project_state, save_project_state, touch_project,
)
from screening import (
    train_and_predict,
    build_grouped_excel_bytes,
    DEFAULT_RECALL_TARGET,
    detect_label_count,
    build_training_sample,
    merge_training_labels,
    build_validation_report_excel_bytes,
    validation_methods_text,
    TRAINING_SAMPLE_SIZE,
    MIN_INCLUDE_FOR_SUPERVISED,
    MANUAL_REVIEW_TIER,
    LEGACY_NITROSAMINE_CVD_GATE_RULES,
    parse_gate_rules_text,
    derive_auto_gate,
    gate_rules_to_text,
    build_run_manifest,
    plan_validation_extension,
    build_validation_extension,
    merge_validation_extension,
    audit_risk_strata,
    audit_size_options,
    recommend_audit_sizes,
    build_risk_audit_sample,
    summarize_audit,
    known_item_recovery,
    label_consistency_check,
    bootstrap_extension_probabilities,
    rule_only_screen,
    build_rule_performance_figure,
    build_original_order_excel_bytes,
    RETENTION_KIND_DEV,
    RETENTION_KIND_IND,
)
from styles import (apply_styles, empty_state, hero, kpi, stepper, activity_feed, topbar,
                    landing_nav, landing_hero, summary_strip)
from utils import dataframe_to_excel_bytes
from pdf_analyzer import FIELD_LABELS, analyze_pdf_bytes, extraction_to_dataframe
from figure_digitizer import render_figure_digitizer

st.set_page_config(page_title="SR Studio · 문헌 스크리닝 워크스페이스", page_icon="◈", layout="wide")

import jobs
import ai_screening
import keepalive
keepalive.install()      # 메뉴를 옮겨도 입력값·업로드 파일 유지
keepalive.begin_run()
apply_styles()

if "active_project" not in st.session_state:
    st.session_state.active_project = None
if "records" not in st.session_state:
    st.session_state.records = pd.DataFrame()
if "pico" not in st.session_state:
    st.session_state.pico = {}
if "activity_log" not in st.session_state:
    st.session_state.activity_log = []



def _screening_performance_figure_bytes(result, total_n: int, safe_n: int) -> dict[str, bytes]:
    """현재 프로젝트의 CV 성능을 4개의 독립 PNG figure로 만든다."""
    outputs = {}
    m = result.metrics
    conf = result.confusion

    def _save(fig, name):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        outputs[name] = buf.getvalue()

    # 1) ROC
    roc = result.roc_curve or {}
    fpr, tpr = roc.get("fpr", []), roc.get("tpr", [])
    if len(fpr) and len(tpr):
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ax.plot(fpr, tpr, linewidth=2.2, label=f"AI model (AUC = {m.get('roc_auc', 0):.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, label="Random classifier")
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate (Recall)", title="ROC Curve", xlim=(0,1), ylim=(0,1))
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout(); _save(fig, "01_ROC_Curve.png")

    # 2) Precision-Recall
    pr = result.pr_curve or {}
    precision, recall = pr.get("precision", []), pr.get("recall", [])
    if len(precision) and len(recall):
        prevalence = m.get("include_n", 0) / m.get("labeled_n", 1) if m.get("labeled_n", 0) else 0
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ax.plot(recall, precision, linewidth=2.2, label=f"AI model (AP = {m.get('average_precision', 0):.3f})")
        ax.axhline(prevalence, linestyle="--", linewidth=1.2, label=f"Include prevalence = {prevalence:.3f}")
        ax.set(xlabel="Recall", ylabel="Precision", title="Precision–Recall Curve", xlim=(0,1), ylim=(0,1))
        ax.legend(frameon=False, loc="best")
        fig.tight_layout(); _save(fig, "02_Precision_Recall_Curve.png")

    # 3) Confusion matrix
    tn, fp, fn, tp = [int(conf.get(k, 0)) for k in ("tn", "fp", "fn", "tp")]
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm)
    txt = [[f"TN\n{tn}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]]
    cutoff = (cm.max() + cm.min()) / 2 if cm.size else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i,j] > cutoff else "black")
    ax.set_xticks([0,1], ["Predicted Exclude", "Predicted Include"])
    ax.set_yticks([0,1], ["Actual Exclude", "Actual Include"])
    ax.set(title="Confusion Matrix", xlabel="AI prediction", ylabel="Human label")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); _save(fig, "03_Confusion_Matrix.png")

    # 4) Screening efficiency
    review_n = total_n - safe_n
    safe_pct = 100 * safe_n / total_n if total_n else 0
    review_pct = 100 * review_n / total_n if total_n else 0
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    bars = ax.bar(["Human review", "AI safe-exclude"], [review_pct, safe_pct])
    for bar, n, pct in zip(bars, [review_n, safe_n], [review_pct, safe_pct]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f"{n:,}\n({pct:.1f}%)", ha="center", va="bottom")
    ax.set(ylabel="Proportion of total records (%)", title="Screening Efficiency")
    ax.set_ylim(0, max(100, max(review_pct, safe_pct) + 12))
    fig.tight_layout(); _save(fig, "04_Screening_Efficiency.png")
    return outputs


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()

PROJECT_SCOPED_STATE_KEYS = [
    "screening_result", "zero_shot_result", "training_sample", "import_stats", "pdf_extractions", "meta_raw", "meta_result", "meta_r_result",
    "ai_screen", "prisma", "methods_inputs", "data_extract",
]
# 프로젝트마다 따로 저장하는 화면의 입력칸: 프로젝트를 바꾸면 비워야 다른 프로젝트에 섞여 저장되지 않는다
PROJECT_WIDGET_PREFIXES = ("sb_", "mw_", "ais_", "pr_", "ex_", "dx_", "meta_upload")


def version_note() -> None:
    """PC 설치판의 버전과, 스스로 받을 수 없는 새 버전 안내(windows/launcher.py가 update.json을 남긴다)."""
    vf = Path(__file__).parent / "VERSION.txt"                  # 설치판에만 있다(windows/build.ps1)
    if not vf.exists():
        return
    st.caption(f"버전 {vf.read_text(encoding='utf-8-sig').strip()}")
    try:
        new = json.loads((Path(os.environ["SRSTUDIO_PROJECTS_DIR"]).parent / "update.json").read_text(encoding="utf-8")).get("new")
    except (OSError, ValueError, KeyError):
        return
    if new:
        st.info(f"새 버전 {new}은 설치 파일로 받아야 합니다. [받기](https://github.com/sungmin026103/screening-ai/releases/download/windows/SR-Studio-Setup.exe)")


def reset_project_session() -> None:
    """프로젝트 간 결과가 섞이지 않도록 프로젝트 종속 세션 상태를 초기화한다."""
    for key in PROJECT_SCOPED_STATE_KEYS:
        st.session_state.pop(key, None)
    for key in ("gate_rules_edit", "gate_mode_sel", "gate_preset", "_auto_gate_cache", "fig_settings", "_v36_figcache", "_v36_adv", "supp_tables", "supp_xlsx",
                "supp_docx", "wb_zip", "wb_adv", "_meta_logged", "_bundle_meta", "_bundle_methods", "_bundle_zip",
                "_s2_docx", "_s2_key", "_meta_files_sig", "_backup", "_var_cache", "var_zip"):
        st.session_state.pop(key, None)
    for prefix in PROJECT_WIDGET_PREFIXES:
        keepalive.forget(prefix)
    st.session_state.records = pd.DataFrame()
    st.session_state.pico = {}
    st.session_state.activity_log = []


GATE_MODES = ["자동 (PICO + Include 라벨)", "직접 입력·수정", "사용 안 함"]


def concept_gate_panel(merged_df: pd.DataFrame, pico_sectioned: str, set_id: str) -> list[tuple[str, str]]:
    """AI 스크리닝 ④ 단계의 개념 게이트 설정. 반환값이 train_and_predict / rule_only_screen의 gate_rules다.

    기본은 '자동': PICO의 영어 핵심어 + 라벨된 Include에서 개념 블록을 만들고 jackknife로 검증한다.
    주제별 정규식을 코드나 사람이 미리 쓸 필요가 없다. 설정은 프로젝트에 저장된다."""
    pico_now = st.session_state.get("pico", {}) or {}
    st.markdown('<div class="section-title" style="margin-top:14px;">개념 게이트 · 자동 제외 사전 필터</div>',
                unsafe_allow_html=True)
    st.caption(
        "적격 문헌이라면 제목·초록에 P · I(E) · O를 가리키는 말이 하나 이상 나옵니다. 그 '말 묶음'을 PICO와 "
        "Include 라벨에서 자동으로 만들고, Include를 한 편씩 빼고 다시 만들어도(jackknife) 빠진 Include가 "
        "통과하는 블록만 씁니다. 블록이 없거나 검증을 못 넘으면 규칙 없이 모델 순위만 사용합니다."
    )
    saved = pico_now.get("gate_mode", GATE_MODES[0])
    st.session_state.setdefault("gate_mode_sel", saved if saved in GATE_MODES else GATE_MODES[0])
    mode = st.segmented_control("개념 게이트 방식", GATE_MODES, key="gate_mode_sel") or GATE_MODES[0]
    cache = st.session_state.setdefault("_auto_gate_cache", {})
    ckey = (set_id, len(merged_df), int(pd.to_numeric(merged_df.get("Human_Label"), errors="coerce").eq(1).sum()),
            hash(pico_sectioned))
    if ckey not in cache:
        with st.spinner("PICO와 Include 라벨로 개념 블록을 만드는 중..."):
            cache.clear()
            cache[ckey] = derive_auto_gate(merged_df, pico_sectioned)
    auto = cache[ckey]
    rules: list[tuple[str, str]] = []
    text_now = pico_now.get("gate_rules_text", "")
    if mode == GATE_MODES[0]:
        if not auto["blocks"].empty:
            st.dataframe(auto["blocks"], width="stretch", hide_index=True)
        for r_ in auto["reasons"]:
            st.info(r_)
        rules = auto["rules"]
        if auto["rules_text"]:
            st.code(auto["rules_text"], language="text")

            def _to_manual():
                st.session_state.update({"gate_rules_edit": auto["rules_text"], "gate_mode_sel": GATE_MODES[1]})
            st.button("이 블록을 복사해 직접 수정", on_click=_to_manual, key="gate_copy_auto")
    elif mode == GATE_MODES[1]:
        st.session_state.setdefault("gate_rules_edit", text_now or auto["rules_text"])
        presets = {"자동 제안 블록": auto["rules_text"],
                   "니트로사민/HCA–심혈관 SR 규칙 (V35)": gate_rules_to_text(LEGACY_NITROSAMINE_CVD_GATE_RULES)}
        for pr in list_projects():
            if pr["slug"] == st.session_state.get("active_project"):
                continue
            try:
                txt = load_pico(pr["slug"]).get("gate_rules_text", "")
            except Exception:
                txt = ""
            if txt.strip():
                presets[f"프로젝트: {pr['name']}"] = txt

        def _load_preset():
            choice = st.session_state.get("gate_preset")
            if choice in presets:
                st.session_state.update({"gate_rules_edit": presets[choice]})
        c1, c2 = st.columns([2, 1])
        c1.selectbox("불러오기", list(presets), key="gate_preset")
        c2.markdown("<div style='height:1.85rem'></div>", unsafe_allow_html=True)
        c2.button("불러오기", on_click=_load_preset, key="gate_preset_btn", width="stretch")
        text_now = st.text_area(
            "개념 블록 (한 줄 = 블록, '이름: 용어1, 용어2' · 같은 줄 OR · 줄끼리 AND · '*' 절단 · 're:' 정규식)",
            key="gate_rules_edit", height=140)
        try:
            rules = parse_gate_rules_text(text_now)
            st.caption(f"인식된 블록 {len(rules)}개: " + (", ".join(n for n, _ in rules) or "없음"))
        except ValueError as exc:
            st.error(str(exc))
            rules = []
    if (pico_now.get("gate_mode") != mode or (mode == GATE_MODES[1] and pico_now.get("gate_rules_text") != text_now)) \
            and st.session_state.get("active_project"):
        new_p = {**pico_now, "gate_mode": mode}
        if mode == GATE_MODES[1]:
            new_p["gate_rules_text"] = text_now
        save_pico(st.session_state.active_project, new_p)
        st.session_state.pico = new_p
    if rules:
        st.caption("적용할 블록: " + " AND ".join(n.replace(" 없음", "") for n, _ in rules)
                   + " — 라벨 위에서 다시 검증되어(FN = 0, Include ≥ 4편) 통과할 때만 자동 제외에 쓰입니다.")
    else:
        st.caption("적용할 블록이 없습니다. 자동 제외는 모델의 안전 컷오프로만 정해집니다.")
    return rules


def activate_project(slug: str | None) -> None:
    reset_project_session()
    st.session_state.active_project = slug
    st.session_state.nav = "dashboard" if slug else "projects"
    if slug:
        st.session_state.records = load_records(slug)
        st.session_state.pico = load_pico(slug)
        st.session_state.activity_log = load_project_state(slug, "activity_log", [])
        for key in PROJECT_SCOPED_STATE_KEYS:
            value = load_project_state(slug, key)
            if value is not None:
                st.session_state[key] = value
        files = load_project_state(slug, "meta_files")
        if files:                                                 # 지난번에 올린 메타분석 파일
            st.session_state.setdefault(keepalive.FILES, {})["meta_upload_v37"] = (files, 0, True)
        touch_project(slug)


def log_activity(icon: str, title: str, detail: str = "") -> None:
    import datetime
    st.session_state.activity_log.insert(0, {
        "icon": icon, "title": title, "detail": detail,
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    st.session_state.activity_log = st.session_state.activity_log[:20]
    if st.session_state.get("active_project"):
        save_project_state(st.session_state.active_project, "activity_log", st.session_state.activity_log)


# ---------------------------------------------------------------------------
# 프로젝트 허브 / 프로젝트 내부 내비게이션
# ---------------------------------------------------------------------------
NAV_GROUPS = [
    ("준비", [("pico", "PICO 설정"), ("search", "검색식 만들기 (PRESS)"), ("feasibility", "메타분석 가능성 예측"),
            ("import", "문헌 가져오기 · 중복 제거")]),
    ("선별", [("ai_screen", "AI 판정 (O/X)"), ("screen", "AI 선별 검증 (200편)"), ("analytics", "문헌 분석")]),
    ("추출", [("data_extract", "PDF 지표 추출"), ("pdf_analysis", "PDF 기본정보"), ("figure_digitizer", "Figure 값 추출")]),
    ("분석 · 보고", [("meta", "메타분석 Figure"), ("prisma", "PRISMA 흐름도"), ("export", "내보내기")]),
]
NAV_KEYS = {"dashboard"} | {k for _, items in NAV_GROUPS for k, _ in items}
if "nav" not in st.session_state:
    st.session_state.nav = "projects"


def _sync_url() -> None:
    """주소(?p=프로젝트&v=화면)와 화면을 맞춘다. 새로고침·뒤로 가기·즐겨찾기로 같은 화면이 열린다.
    주소가 마지막으로 우리가 쓴 것과 다르면 사용자가 주소를 바꾼 것이므로 주소를 따르고, 아니면 화면을 주소에 적는다."""
    ss, url = st.session_state, (st.query_params.get("p", ""), st.query_params.get("v", ""))
    if url != ss.get("_url", ("", "")):
        slug, view = url
        if slug and slug not in {p["slug"] for p in list_projects()}:
            slug = ""
        if (slug or None) != ss.active_project:
            activate_project(slug or None)
        if slug:
            ss.nav = view if view in NAV_KEYS else "dashboard"
    now = (ss.active_project or "", ss.nav if ss.active_project else "")
    if now != url:
        st.query_params.from_dict({"p": now[0], "v": now[1]} if now[0] else {})
    ss["_url"] = now


_sync_url()


def _nav_done(slug: str) -> set[str]:
    """끝난 단계(사이드바 ✓)."""
    ss = st.session_state
    search = load_project_state(slug, "search_builder", {}) or {}
    ai = ss.get("ai_screen") or {}
    return {k for k, ok in {
        "import": not ss.records.empty,
        "pico": any(str(v).strip() for v in (ss.pico or {}).values()),
        "search": any(str(c.get("terms", "")).strip() for c in search.get("concepts") or []),
        "ai_screen": bool(ai.get("decisions")) and not ss.records.empty
        and ai_screening.counts(ss.records, ai)["judged"] == len(ss.records),
        "screen": ss.get("screening_result") is not None,
        "pdf_analysis": bool(ss.get("pdf_extractions")),
        "data_extract": any(r.get("ok") for p in (ss.get("data_extract") or {}).get("papers", {}).values() for r in p["rows"].values()),
        "meta": bool(ss.get("meta_raw")),
        "prisma": bool((ss.get("prisma") or {}).get("reasons")),
    }.items() if ok}


# 프로젝트를 열기 전에는 간결한 랜딩 화면과 최근 프로젝트만 표시

if not st.session_state.active_project:
    landing_nav()
    landing_hero()

    projects = list_projects()
    total_projects = len(projects)
    total_records = 0
    total_labeled = 0
    for p in projects:
        try:
            rec = load_records(p["slug"])
            total_records += len(rec)
        except Exception:
            pass
        try:
            saved_result = load_project_state(p["slug"], "screening_result")
            if saved_result is not None:
                total_labeled += int(saved_result.metrics.get("labeled_n", 0))
        except Exception:
            pass

    # 버튼은 Hero와 요약 카드 사이의 독립 행에 배치해 화면 폭과 관계없이 겹치지 않게 합니다.
    st.markdown('<div class="landing-actions-anchor"></div>', unsafe_allow_html=True)
    b1, b2, spacer = st.columns([1.5, 1.6, 3.9], gap="small")
    with b1:
        create_clicked = st.button("＋ 새 프로젝트", type="primary", width="stretch", key="landing_new")
    with b2:
        open_clicked = st.button("▣ 프로젝트 열기", width="stretch", key="landing_open")

    if create_clicked:
        st.session_state["show_new_project"] = True
    if open_clicked:
        st.session_state["show_open_project"] = True

    summary_strip([
        ("전체 문헌", f"{total_records:,}", "저장된 프로젝트 합계"),
        ("라벨링 완료", f"{total_labeled:,}", "AI 학습에 사용된 문헌"),
        ("현재 프로젝트", f"{total_projects:,}", "저장된 프로젝트 수"),
        ("자동 저장", "ON", "프로젝트별 상태 복원"),
    ])

    if st.session_state.get("show_new_project"):
        with st.container(border=True):
            st.markdown("#### 새 프로젝트")
            n1, n2 = st.columns([4, 1])
            with n1:
                new_name = st.text_input("프로젝트 이름", placeholder="예: Space Nutrition Review", key="hub_new_name", label_visibility="collapsed")
            with n2:
                if st.button("만들기", type="primary", width="stretch", key="hub_create"):
                    try:
                        created = create_project(new_name)
                        activate_project(created["slug"])
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    if st.session_state.get("show_open_project"):
        with st.container(border=True):
            st.markdown("#### 프로젝트 열기")
            if projects:
                o1, o2 = st.columns([4, 1])
                with o1:
                    choice = st.selectbox("저장된 프로젝트", projects, format_func=lambda x: x["name"], key="hub_open_select", label_visibility="collapsed")
                with o2:
                    if st.button("열기", width="stretch", key="hub_open"):
                        activate_project(choice["slug"])
                        st.rerun()
            else:
                st.info("저장된 프로젝트가 없습니다.")

    if projects:
        st.markdown('<div class="recent-head"><h2>최근 프로젝트</h2><span>최근 수정된 순서</span></div>', unsafe_allow_html=True)
        recent = projects[:4]
        cols = st.columns(len(recent))
        for col, project in zip(cols, recent):
            prog = project_progress(project["slug"])
            updated = str(project.get("updated_at", "")).replace("T", " ")[:10] or "기록 없음"
            try:
                rec_n = len(load_records(project["slug"]))
            except Exception:
                rec_n = 0
            with col:
                st.markdown(
                    f'<div class="project-card"><div class="name">{project["name"]}</div>'
                    f'<div class="meta">수정일 {updated}</div>'
                    f'<div class="stats"><span>{rec_n:,} 문헌</span><span class="pct">{prog["percent"]}%</span></div>'
                    f'<div class="progress-shell"><div class="progress-fill" style="width:{prog["percent"]}%"></div></div></div>',
                    unsafe_allow_html=True,
                )
                if st.button("열기", key=f"recent_{project['slug']}", width="stretch"):
                    activate_project(project["slug"])
                    st.rerun()
    else:
        st.markdown('<div class="recent-head"><h2>최근 프로젝트</h2></div>', unsafe_allow_html=True)
        empty_state("◇", "아직 프로젝트가 없습니다", "새 프로젝트를 만들어 시작하세요.")

    trash = list_trash()
    if trash or can_restore_backup():
        with st.expander(f"휴지통 {len(trash)}개" + (" · 백업에서 되돌리기" if can_restore_backup() else "")):
            for t in trash:
                c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="center")
                d = t["deleted_at"]
                c1.markdown(f"{html.escape(t['name'])}  \n삭제 {d[:4]}-{d[4:6]}-{d[6:8]} {d[8:10]}:{d[10:12]}")
                if c2.button("되돌리기", key=f"trash_back_{t['id']}", width="stretch"):
                    restore_project(t["id"])
                    st.rerun()
                sure = st.session_state.get("_purge") == t["id"]
                if c3.button("정말 삭제" if sure else "영구 삭제", key=f"trash_del_{t['id']}", width="stretch",
                             type="primary" if sure else "secondary"):
                    if sure:
                        purge_project(t["id"])
                    st.session_state["_purge"] = None if sure else t["id"]
                    st.rerun()
            if can_restore_backup():
                up = st.file_uploader("백업 파일(zip) — 내가 만든 백업만 여세요. 남이 만든 파일은 위험할 수 있습니다.",
                                      type=["zip"], key="_restore_zip")
                if up and st.button("백업 되돌리기", key="restore_btn"):
                    try:
                        activate_project(restore_backup(up.getvalue()))
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    st.markdown('<div class="hub-note">SR Studio · 프로젝트 작업 내용은 자동 저장됩니다.</div>', unsafe_allow_html=True)
    version_note()
    st.stop()

if st.session_state.active_project:
    jobs.collect(st.session_state.active_project)   # 백그라운드 작업이 끝났으면 결과를 화면 상태에 반영 (사이드바보다 먼저)

with st.sidebar:
    st.markdown('<div class="brandbar"><span class="mark">SR Studio</span></div>', unsafe_allow_html=True)
    projects = list_projects()
    active_meta = next((p for p in projects if p["slug"] == st.session_state.active_project), None)
    st.caption(active_meta["name"] if active_meta else "프로젝트")
    if st.button("← 프로젝트 목록", width="stretch", key="back_projects"):
        activate_project(None)
        st.rerun()
    st.divider()
    _done = _nav_done(st.session_state.active_project)
    for group, items in [("", [("dashboard", "프로젝트 개요")])] + NAV_GROUPS:
        if group:
            st.markdown(f'<div class="nav-group">{group}</div>', unsafe_allow_html=True)
        for key, label in items:
            if st.button(label + ("  ✓" if key in _done else ""), key=f"nav_{key}", width="stretch",
                         type="primary" if st.session_state.nav == key else "secondary"):
                st.session_state.nav = key
                st.rerun()
    if st.session_state.active_project:
        jobs.sidebar_status(st.session_state.active_project)      # 실행 중인 백그라운드 작업

    st.divider()
    if active_meta:
        with st.expander("프로젝트 관리"):
            renamed = st.text_input("프로젝트 이름", value=active_meta["name"], key=f"rename_{active_meta['slug']}")
            if st.button("이름 변경", width="stretch", key=f"rename_btn_{active_meta['slug']}"):
                try:
                    updated = rename_project(active_meta["slug"], renamed)
                    activate_project(updated["slug"])
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
            if st.button("백업 파일 만들기", width="stretch", key=f"backup_btn_{active_meta['slug']}"):
                st.session_state["_backup"] = (active_meta["slug"], backup_project(active_meta["slug"]))
            if (st.session_state.get("_backup") or ("",))[0] == active_meta["slug"]:
                st.download_button("⬇ 백업 받기 (zip)", st.session_state["_backup"][1], f"{active_meta['slug']}_backup.zip",
                                   "application/zip", width="stretch", key=f"backup_dl_{active_meta['slug']}")
            confirm_delete = st.checkbox("프로젝트를 휴지통으로 옮깁니다.", key=f"delete_confirm_{active_meta['slug']}")
            if st.button("프로젝트 삭제", width="stretch", disabled=not confirm_delete,
                         key=f"delete_btn_{active_meta['slug']}"):
                try:
                    delete_project(active_meta["slug"])
                    activate_project(None)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    if not can_restore_backup():                    # PC 설치판이 아니면(웹 배포) 서버 저장 파일이 사라질 수 있다
        st.caption("웹에서 쓰는 경우 재배포하면 저장 내용이 초기화될 수 있습니다. 프로젝트 관리에서 백업하세요.")

    version_note()

active = st.session_state.active_project
if st.session_state.get("_seen_view") != (active, st.session_state.nav):      # 화면을 바꾸면 맨 위에서 시작
    st.session_state["_seen_view"] = (active, st.session_state.nav)
    st.html(f"<script>/*{st.session_state.nav}*/document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0,0)</script>",
            unsafe_allow_javascript=True)
if active and st.session_state.records.empty:
    st.session_state.records = load_records(active)
if active and not st.session_state.pico:
    st.session_state.pico = load_pico(active)
records = st.session_state.records
pico = st.session_state.pico
nav = st.session_state.nav

active_meta = next((p for p in list_projects() if p["slug"] == active), None)
topbar(active_meta["name"] if active_meta else active)


# ===========================================================================
# 1. 대시보드
# ===========================================================================
def _include_too_few(msg: str) -> bool:
    return "Include" in str(msg) and "교차검증" in str(msg)


def _read_screening_upload(uploaded):
    """초보자도 시트/열을 직접 맞출 필요 없이 Title+Abstract가 있는 시트를 자동 선택한다."""
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in {".xlsx", ".xls"}:
        return pd.read_csv(uploaded), None
    book = pd.ExcelFile(uploaded)
    candidates = []
    for sheet in book.sheet_names:
        try:
            tmp = pd.read_excel(book, sheet_name=sheet)
        except Exception:
            continue
        cols = {str(c).strip().lower() for c in tmp.columns}
        has_title = bool(cols & {"title", "제목"})
        has_abs = bool(cols & {"abstract", "초록"})
        if has_title:
            candidates.append((1 if has_abs else 0, len(tmp), sheet, tmp))
    if not candidates:
        raise ValueError("Excel에서 Title/제목 열이 있는 시트를 찾지 못했습니다.")
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, sheet, frame = candidates[0]
    return frame, sheet



if nav == "dashboard":
    result = st.session_state.get("screening_result")
    stats = st.session_state.get("import_stats", {})
    collected = stats.get("before", len(records)) if not records.empty else 0
    labeled_n = int(result.metrics.get("labeled_n", 0)) if result else 0
    priority_n = int((result.predictions["AI_Recommendation"] == "우선 검토").sum()) if result else 0

    hero(
        active_meta["name"] if active_meta else "프로젝트 개요",
        "현재 문헌과 스크리닝 상태를 확인하고 다음 작업을 이어갑니다.",
        eyebrow="PROJECT OVERVIEW", visual=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("전체 문헌", f"{collected:,}", "가져온 검색 결과")
    with c2:
        kpi("중복 제거 후", f"{len(records):,}", "현재 저장 문헌")
    with c3:
        kpi("라벨링 완료", f"{labeled_n:,}", "AI 학습 데이터")
    with c4:
        kpi("우선 검토", f"{priority_n:,}" if result else "—", "AI 선별 검증 결과")

    st.markdown('<div class="section-title" style="margin-top:22px;">진행 단계</div>', unsafe_allow_html=True)
    meta_done = any(st.session_state.get(k) for k in ["meta_r_result", "meta_raw", "meta_result"])
    pico_done = bool(pico and any(v for v in pico.values()))
    ai_n = ai_screening.counts(records, st.session_state.get("ai_screen"))["judged"]
    flags = [not records.empty, pico_done, result is not None or ai_n > 0, meta_done]
    statuses, current_found = [], False
    for flag in flags:
        if flag:
            statuses.append("done")
        elif not current_found:
            statuses.append("current"); current_found = True
        else:
            statuses.append("pending")
    statuses.append("current" if statuses[-1] == "done" else "pending")
    stepper([
        {"label":"문헌 가져오기", "value":f"{len(records):,}" if not records.empty else "", "status":statuses[0]},
        {"label":"PICO 설정", "value":"완료" if pico_done else "", "status":statuses[1]},
        {"label":"AI 스크리닝", "value":f"{priority_n:,}" if result else (f"{ai_n:,}" if ai_n else ""), "status":statuses[2]},
        {"label":"메타분석", "value":"완료" if meta_done else "", "status":statuses[3]},
        {"label":"내보내기", "value":"", "status":statuses[4]},
    ])

    lower_left, lower_right = st.columns([1.15, .85])
    with lower_left:
        st.markdown('<div class="section-title" style="margin-top:20px;">최근 활동</div>', unsafe_allow_html=True)
        activity_feed(st.session_state.activity_log[:5])
    with lower_right:
        st.markdown('<div class="section-title" style="margin-top:20px;">다음 작업</div>', unsafe_allow_html=True)
        actions = [("import", "문헌 가져오기"), ("pico", "PICO 설정"), ("ai_screen", "AI 판정"), ("meta", "메타분석 Figure")]
        for target, label in actions:
            if st.button(label, key=f"dash_action_{target}", width="stretch"):
                st.session_state.nav = target
                st.rerun()

# ===========================================================================
# 2. 가져오기 · 중복 제거 (하나의 탭 — 업로드하면 바로 중복 제거된 3개 파일 제공)
# ===========================================================================
elif nav == "import":
    hero(
        "가져오기 · 중복 제거",
        "검색 결과 파일을 올리면 자동으로 병합·중복 제거하고, 다음 단계에 바로 쓸 수 있는 3가지 파일을 만들어 드립니다.",
        eyebrow="가져오기 · 중복 제거",
    )
    uploaded = st.file_uploader(
        "검색 결과 파일 업로드", type=["nbib", "ris", "ciw", "csv", "tsv", "txt", "xlsx", "xls"], accept_multiple_files=True,
        key="import_upload",
    )
    st.markdown(
        '<div class="small-note">지원 형식: PubMed NBIB, RIS, Web of Science CIW, CSV/TSV, Excel. PMID·DOI·정규화된 제목·유사 제목 순으로 '
        '중복을 판정하며, DOI나 PMID가 서로 다른 문헌은 합치지 않습니다. 같은 문헌이 여럿이면 초록이 더 풍부한 쪽을 남기고 '
        '빈 DOI·PMID 등은 중복 레코드에서 채운 뒤, 연도 오름차순(오래된 → 최신)으로 정렬합니다.</div>',
        unsafe_allow_html=True,
    )
    if uploaded and st.button("업로드 및 중복 제거 실행", type="primary", width="stretch"):
        # 처리 중 화면이 멈춘 것처럼 보이지 않도록 단계별 상태와 진행률을 표시한다.
        status_box = st.status("문헌 파일을 읽는 중입니다...", expanded=True)
        progress = st.progress(0, text="업로드 파일 확인 중")

        try:
            def _import_progress(filename, current, total):
                pct = int((current / max(total, 1)) * 25)
                progress.progress(min(pct, 25), text=f"파일 읽는 중 · {current}/{total} · {filename}")

            combined, errors = combine_uploads(uploaded, progress_callback=_import_progress)
            for error in errors:
                st.warning(error)

            if combined.empty:
                progress.empty()
                status_box.update(label="처리 가능한 문헌을 찾지 못했습니다.", state="error", expanded=True)
                st.error("처리 가능한 레코드를 찾지 못했습니다. 파일 형식과 열 이름을 확인해주세요.")
            else:
                status_box.write(f"파일 병합 완료: **{len(combined):,}건**")
                progress.progress(28, text=f"{len(combined):,}건 병합 완료 · DOI/제목 중복 확인 준비 중")

                def _dedup_progress(stage, current, total):
                    if stage == "준비":
                        pct = 30
                        text = "PMID·DOI·정확 제목 중복 확인 중"
                    elif stage == "유사 제목 확인":
                        pct = 35 + int((current / max(total, 1)) * 50)
                        text = f"유사 제목 중복 확인 중 · {current}/{total} 연도 그룹"
                    elif stage == "중복 그룹 정리":
                        pct = 90
                        text = "중복 그룹 정리 및 대표 문헌 선택 중"
                    else:
                        pct = 95
                        text = "중복 제거 완료 · 프로젝트에 저장 중"
                    progress.progress(min(pct, 95), text=text)

                deduped, removed = deduplicate_records(combined, progress_callback=_dedup_progress)
                st.session_state.records = deduped
                st.session_state["import_stats"] = {
                    "before": len(combined),
                    "after": len(deduped),
                    "removed": len(removed),
                    "by_source": {str(k): int(v) for k, v in combined["source"].value_counts().items()},
                }
                st.session_state["import_notice"] = (
                    f"{len(combined):,}건을 통합하고, 중복 {len(removed):,}건을 제거했습니다. "
                    f"최종 {len(deduped):,}건입니다."
                )
                if active:
                    save_records(active, deduped)
                    save_project_state(active, "import_stats", st.session_state["import_stats"])
                log_activity("📥", "문헌 가져오기 · 중복 제거 완료", f"{len(combined):,}건 → {len(deduped):,}건")
                progress.progress(100, text="완료")
                status_box.update(label="문헌 가져오기 · 중복 제거 완료", state="complete", expanded=False)
                st.rerun()

        except Exception as exc:
            progress.empty()
            status_box.update(label="중복 제거 중 오류가 발생했습니다.", state="error", expanded=True)
            st.error(f"오류: {type(exc).__name__}: {exc}")
            st.exception(exc)

    if st.session_state.get("import_notice"):
        st.success(st.session_state["import_notice"])

    stats = st.session_state.get("import_stats", {})
    if not records.empty:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("통합된 문헌", f"{stats.get('before', len(records)):,}")
        with c2:
            st.metric("제거된 중복", f"{stats.get('removed', 0):,}")
        with c3:
            st.metric("최종 문헌 수", f"{len(records):,}")

        row1, row2 = st.columns(2)
        with row1:
            if stats.get("before") and stats.get("removed") is not None:
                donut_df = pd.DataFrame({"구분": ["최종 유지", "중복 제거"], "건수": [len(records), stats.get("removed", 0)]})
                fig = px.pie(donut_df, names="구분", values="건수", hole=0.62, color="구분",
                            color_discrete_map={"최종 유지": "#2F8F6E", "중복 제거": "#D95F4B"})
                fig.update_layout(title=dict(text="중복 제거 구성", y=0.97), margin=dict(l=10, r=10, t=55, b=60), height=320,
                                   legend=dict(orientation="h", yanchor="bottom", y=-0.2))
                fig.update_traces(textinfo="value+percent")
                st.plotly_chart(fig, width="stretch")
        with row2:
            years = records[records["year"].astype(str).str.match(r"^\d{4}$")].groupby("year").size().reset_index(name="문헌 수")
            if not years.empty:
                fig_y = px.bar(years, x="year", y="문헌 수", color_discrete_sequence=["#3A4E86"])
                fig_y.update_layout(title=dict(text="최종 문헌 연도 분포", y=0.97), margin=dict(l=10, r=10, t=55, b=45), height=320,
                                    xaxis_title="연도")
                st.plotly_chart(fig_y, width="stretch")

        st.markdown('<div class="section-title">중복 제거된 문헌 다운로드 (연도 오름차순)</div>'
                    '<div class="section-sub">용도에 맞는 파일을 바로 받아 다음 단계에 쓰세요.</div>', unsafe_allow_html=True)
        base = screening_export(records)  # 순번 · 연도 · 제목 · 초록
        title_only = base[["순번", "연도", "제목"]]
        with_abstract = base[["순번", "연도", "제목", "초록"]]
        ai_template = with_abstract.copy()
        ai_template["Human_Label"] = ""

        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**① 제목만**")
            st.caption("순번, 연도, 제목")
            st.download_button("다운로드 (Title_Only.xlsx)", dataframe_to_excel_bytes(title_only),
                               "Title_Only.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               width="stretch")
        with d2:
            st.markdown("**② 제목 + 초록**")
            st.caption("순번, 연도, 제목, 초록")
            st.download_button("다운로드 (Title_Abstract.xlsx)", dataframe_to_excel_bytes(with_abstract),
                               "Title_Abstract.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               width="stretch")
        with d3:
            st.markdown("**③ AI 스크리닝용**")
            st.caption("+ Human_Label 열 (일부만 1/0 또는 O/X로 채워서 「AI 선별 검증 (200편)」에 그대로 업로드)")
            st.download_button("다운로드 (AI_Screening_Template.xlsx)", dataframe_to_excel_bytes(ai_template),
                               "AI_Screening_Template.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               type="primary", width="stretch")

        st.markdown('<div class="section-title" style="margin-top:18px;">문헌 목록 미리보기</div>', unsafe_allow_html=True)
        st.dataframe(with_abstract.head(100), width="stretch", height=380)

# ===========================================================================
# 3. PICO 설정
# ===========================================================================
elif nav == "pico":
    hero("PICO 설정", "연구 질문(PICO)과 배제기준을 정리하세요. AI 스크리닝 시 문헌과의 유사도를 계산하는 보조 신호로 사용됩니다.", eyebrow="PICO 설정")
    if not active:
        empty_state("◈", "선택된 프로젝트가 없습니다", "왼쪽 사이드바에서 프로젝트를 먼저 만들거나 선택하세요.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            population = st.text_area("P · 대상 (Population)", value=pico.get("population", ""), height=90, placeholder="예: 미세중력 노출 인간 또는 동물 모델")
            intervention = st.text_area("I · 중재 (Intervention)", value=pico.get("intervention", ""), height=90, placeholder="예: 영양 보충제, 기능성 식품 중재")
        with c2:
            comparator = st.text_area("C · 대조군 (Comparator)", value=pico.get("comparator", ""), height=90, placeholder="예: 위약, 무처치, 지상 대조군")
            outcome = st.text_area("O · 결과지표 (Outcome)", value=pico.get("outcome", ""), height=90, placeholder="예: 골격근 위축, 뼈 미네랄 밀도, 미토콘드리아 역학")
        exclusion_criteria = st.text_area(
            "배제기준 (한 줄에 하나씩)", value=pico.get("exclusion_criteria", ""), height=110,
            placeholder="세포 단독 연구\n동물 실험 없음\n리뷰·프로토콜\n원저가 아님",
        )
        st.caption(
            "AI 스크리닝의 자동 제외 필터(개념 블록)는 P·I(E)·O에 적힌 **영어 핵심어**로 자동으로 만들어집니다. "
            "한국어와 함께 영어 용어도 적어 주세요(예: 'P: 비만 동물 모델 (obese rats, mice)'). "
            "만들어진 블록은 「AI 선별 검증 (200편)」 ④ 단계에서 확인·수정할 수 있습니다."
        )
        if st.button("PICO 저장", type="primary", width="stretch"):
            new_pico = {
                **pico,
                "population": population, "intervention": intervention,
                "comparator": comparator, "outcome": outcome, "exclusion_criteria": exclusion_criteria,
            }
            save_pico(active, new_pico)
            st.session_state.pico = new_pico
            st.success("PICO를 저장했습니다. AI 판정과 선별 검증에 자동으로 반영됩니다.")

        if any(pico.get(k) for k in ["population", "intervention", "comparator", "outcome", "exclusion_criteria"]):
            st.markdown('<div class="section-title" style="margin-top:10px;">현재 저장된 PICO</div>', unsafe_allow_html=True)
            summary = pd.DataFrame({
                "항목": ["Population", "Intervention", "Comparator", "Outcome", "배제기준"],
                "내용": [pico.get("population", ""), pico.get("intervention", ""), pico.get("comparator", ""),
                         pico.get("outcome", ""), pico.get("exclusion_criteria", "")],
            })
            st.dataframe(summary, width="stretch", hide_index=True)

# ===========================================================================
# 4. AI 스크리닝
# ===========================================================================
elif nav == "screen":
    hero(
        "AI 문헌 선별",
        "전체 문헌에서 Human validation 200편만 사람이 판정하고, 그 결과로 AI 선별의 안전성과 효율성을 검증한 뒤 전체 문헌을 우선순위화합니다.",
        eyebrow="AI SCREENING",
    )
    for _jn in ("screen_sample", "screen_rule", "screen_train"):
        _jb0 = jobs.get(active, _jn)
        if _jb0 is not None and _jb0.status == "error" and _include_too_few(_jb0.error):
            continue                 # 오류 안내와 추가 표본 뽑기는 ④ 단계에서 보여 줍니다
        jobs.panel(active, _jn)      # 다른 메뉴에 갔다 와도 진행 상황이 여기에 보입니다

    criteria_text = " ".join(
        v for v in [
            pico.get("population", ""), pico.get("intervention", ""),
            pico.get("comparator", ""), pico.get("outcome", ""),
            pico.get("exclusion_criteria", ""),
        ] if v
    ).strip()
    pico_sectioned_text = "\n".join(
        f"{prefix} {pico.get(key, '')}" for prefix, key in
        [("P:", "population"), ("I:", "intervention"), ("C:", "comparator"), ("O:", "outcome")]
        if pico.get(key, "").strip()
    )

    st.info(
        "고정 흐름입니다: ① 전체 문헌 업로드 → ② AI가 Human validation 200편 선정 → "
        "③ 그 200편만 O/X 판정 → ④ 라벨 파일 업로드 → ⑤ 전체 문헌을 한 번에 AI 선별. "
        "이후 추가 라벨링은 요구하지 않습니다."
    )

    if criteria_text:
        with st.expander("현재 적용 중인 PICO / 배제기준", expanded=False):
            summary = pd.DataFrame({
                "항목": ["Population", "Intervention", "Comparator", "Outcome", "배제기준"],
                "내용": [
                    pico.get("population", ""), pico.get("intervention", ""),
                    pico.get("comparator", ""), pico.get("outcome", ""),
                    pico.get("exclusion_criteria", ""),
                ],
            })
            st.dataframe(summary, width="stretch", hide_index=True)
    else:
        st.warning("PICO가 비어 있습니다. 먼저 「PICO 설정」에서 연구 기준을 입력해 주세요.")

    file = st.file_uploader(
        "① 전체 문헌 파일 업로드",
        type=["xlsx", "xls", "csv"],
        key="screen_full_corpus",
        help="Title/제목은 필수이며 Abstract/초록을 함께 권장합니다. 기존 라벨이 있어도 새 200편 workflow를 사용할 수 있습니다.",
    )

    if file:
        df, selected_sheet = _read_screening_upload(file)
        # 결과 화면(아래 if result 블록)은 업로드 없이도 그려지므로 코퍼스를 세션에 보관한다.
        st.session_state["screen_corpus_df"] = df
        labeled_n = detect_label_count(df)
        if selected_sheet:
            st.caption(f"Excel 시트 자동 선택: {selected_sheet}")

        a1, a2, a3 = st.columns(3)
        a1.metric("전체 문헌", f"{len(df):,}편")
        a2.metric("기존 유효 라벨", f"{labeled_n:,}편")
        a3.metric("Validation 목표", f"{min(TRAINING_SAMPLE_SIZE, len(df)):,}편")

        with st.expander("업로드 파일 미리보기", expanded=False):
            st.dataframe(df.head(20), width="stretch")

        if not criteria_text:
            st.warning("Human validation 200편을 선정하려면 PICO/PECO를 먼저 저장해 주세요.")
        else:
            seed_text = st.text_area(
                "이미 적격임을 아는 문헌 제목 (선택, 한 줄에 하나)",
                height=110, key="sample_seed_titles",
                help="연구계획서 인용문헌, 선행 리뷰의 포함문헌 등. 넣으면 적격 문헌이 표본 상단으로 올라옵니다.",
            )
            st.caption(
                "유병률이 1% 미만인 주제에서는 200편을 무작정 층화 추출해도 Include가 2~3편밖에 안 잡혀 "
                "교차검증 자체가 불가능합니다. 이미 아는 적격 문헌을 넣으면 그 문헌과 비슷한 문헌이 "
                "표본 상단에 모여 같은 노동으로 Include를 더 확보합니다. "
                "적격 기준(PECO)을 바꾸는 것이 아니라 '먼저 읽을 순서'만 바꾸며, 층별 가중치는 그대로 적용됩니다."
            )
            if st.button("② AI가 Human validation 200편 선정", type="primary", width="stretch",
                         disabled=jobs.is_running(active, "screen_sample")):
                _seeds = [t.strip() for t in str(st.session_state.get("sample_seed_titles", "")).splitlines()
                          if t.strip()] or None
                _crit, _excl, _slug = pico_sectioned_text, pico.get("exclusion_criteria", ""), active

                def _work_sample(ctx, df=df):
                    ts = build_training_sample(df, _crit, _excl, sample_size=TRAINING_SAMPLE_SIZE, seed_texts=_seeds)
                    save_project_state(_slug, "training_sample", ts)
                    return ts

                def _apply_sample(ts):
                    st.session_state["training_sample"] = ts
                    return (f"Human validation 문헌 {len(ts):,}편을 만들었습니다. "
                            "Human_Label 열에 O(포함 가능) 또는 X(확실히 제외)를 모두 입력하세요.")

                jobs.submit(active, "screen_sample", "Human validation 표본 선정", _work_sample, _apply_sample)
                st.rerun()

            training_sample = st.session_state.get("training_sample")
            if isinstance(training_sample, pd.DataFrame) and not training_sample.empty:
                tcounts = training_sample.get("Training_Stratum", pd.Series(dtype=str)).value_counts()
                s1, s2, s3 = st.columns(3)
                s1.metric("High PICO", f"{int(tcounts.get('High PICO relevance', 0)):,}편")
                s2.metric("Mid PICO", f"{int(tcounts.get('Mid PICO relevance', 0)):,}편")
                s3.metric("Low PICO", f"{int(tcounts.get('Low PICO relevance', 0)):,}편")
                st.caption(
                    "기본 200편은 High 100편(상위 적합도 전수) + Mid 70편 + Low 30편(층화 무작위)입니다. "
                    "Sampling_Weight와 Validation_Record_ID는 앱이 검증에 사용하므로 수정하지 마세요."
                )
                st.download_button(
                    f"Human validation {len(training_sample)}편 다운로드",
                    dataframe_to_excel_bytes(training_sample),
                    "AI_Human_Validation_200.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    width="stretch",
                )

                labeled_file = st.file_uploader(
                    "③ O/X 판정을 완료한 AI_Human_Validation_200.xlsx 업로드",
                    type=["xlsx", "xls", "csv"],
                    key="screen_labeled_training_200",
                    help="Human_Label만 입력하세요. O=포함 가능, X=확실히 제외. 200편 모두 판정되어야 다음 단계로 진행됩니다.",
                )

                if labeled_file:
                    try:
                        label_df, label_sheet = _read_screening_upload(labeled_file)
                        merged_df, label_stats = merge_training_labels(
                            df, label_df, expected_sample_df=training_sample
                        )
                        l1, l2, l3 = st.columns(3)
                        l1.metric("Human validation", f"{label_stats['labeled_n']:,}/{label_stats['expected_n']:,}편")
                        l2.metric("O · 포함 가능", f"{label_stats['include_n']:,}편")
                        l3.metric("X · 제외", f"{label_stats['exclude_n']:,}편")
                        st.success("표본 무결성과 O/X 완전 라벨링을 확인했습니다.")
                        # validation 표본 확장 단계에서 쓰기 위해 라벨된 validation을 보관한다.
                        _lv = label_df.copy()
                        if "_Source_Index" not in _lv.columns and "_Source_Index" in training_sample.columns:
                            _lv = _lv.merge(
                                training_sample[["Validation_Record_ID", "_Source_Index"]],
                                on="Validation_Record_ID", how="left")
                        st.session_state.setdefault("screen_labeled_validation", _lv)
                        st.session_state["screen_labeled_validation_initial"] = _lv

                        enough_classes = label_stats["include_n"] >= 4 and label_stats["exclude_n"] >= 4
                        if label_stats["include_n"] < MIN_INCLUDE_FOR_SUPERVISED:
                            st.warning(
                                f"O가 {label_stats['include_n']}편입니다. 모델 계산은 가능할 수 있지만, "
                                f"품질 PASS에는 최소 {MIN_INCLUDE_FOR_SUPERVISED}편의 O를 권장 기준으로 사용합니다."
                            )
                        if not enough_classes:
                            st.error("O와 X가 각각 최소 4편 이상 필요합니다. 현재 표본만으로는 교차검증 모델을 만들 수 없습니다.")

                        _gate_rules = concept_gate_panel(
                            merged_df, pico_sectioned_text, str(label_stats.get("validation_set_id", "")))
                        st.caption(
                            "적격 문헌이 10편 미만이면 지도학습 모델이 불안정합니다. 그럴 때는 ④-B 규칙 기반 선별을 쓰세요 — "
                            "위 개념 블록만으로 제외하므로 실행마다 결과가 같고, 200편 라벨은 블록이 적격 문헌을 "
                            "떨어뜨리지 않는지 확인하는 데 쓰입니다."
                        )
                        if st.button(
                            "④-B 규칙 기반으로 바로 선별 (모델 없음 · 결과 고정)",
                            width="stretch",
                            disabled=jobs.is_running(active, "screen_rule"),
                        ):
                            _excl, _slug, _crit, _rules = pico.get("exclusion_criteria", ""), active, criteria_text, _gate_rules

                            def _work_rule(ctx, merged_df=merged_df):
                                rres = rule_only_screen(merged_df, _crit, _excl, gate_rules=_rules)
                                save_project_state(_slug, "screening_result", rres)
                                return rres

                            def _apply_rule(rres):
                                st.session_state["screening_result"] = rres
                                st.session_state.pop("zero_shot_result", None)
                                detail = (f"자동 제외 {rres.metrics['auto_excluded_n']:,}편 / "
                                          f"사람 검토 {rres.metrics['human_review_n']:,}편 · "
                                          f"Include 탈락 {rres.metrics['gate_fn_on_labels']}편")
                                log_activity("📏", "규칙 기반 선별 완료", detail)
                                return "규칙 기반 선별 완료 — " + detail

                            jobs.submit(active, "screen_rule", "규칙 기반 선별", _work_rule, _apply_rule)
                            st.rerun()

                        if st.button(
                            "④ 200편으로 AI 학습·교차검증·전체 선별",
                            type="primary",
                            width="stretch",
                            disabled=not enough_classes or jobs.is_running(active, "screen_train"),
                        ):
                            _slug, _crit, _rules = active, criteria_text, _gate_rules
                            _n_sample, _n_lab, _vsid = len(training_sample), int(label_stats["labeled_n"]), \
                                label_stats.get("validation_set_id", "")

                            def _work_train(ctx, merged_df=merged_df):
                                result = train_and_predict(
                                    merged_df,
                                    recall_target=DEFAULT_RECALL_TARGET,
                                    criteria_text=_crit,
                                    gate_rules=_rules,  # V36: 개념 게이트(자동/직접/없음)
                                    validation_expected_n=_n_sample,
                                )
                                result.metrics["training_design"] = "fixed_200_pico_enriched_stratified_validation"
                                result.metrics["training_sample_requested"] = _n_sample
                                result.metrics["training_sample_labeled"] = _n_lab
                                result.metrics["validation_set_id"] = _vsid
                                save_project_state(_slug, "screening_result", result)
                                return result

                            def _apply_train(result):
                                st.session_state["screening_result"] = result
                                st.session_state.pop("zero_shot_result", None)
                                safe_n0 = int((result.predictions["AI_Recommendation"] == "안전 제외 후보").sum())
                                status0 = result.metrics.get("quality_gate_status", "REVIEW")
                                detail = (f"Human validation {_n_sample}편 · {status0} → "
                                          f"전체 {len(result.predictions):,}편 / 안전 제외 후보 {safe_n0:,}편")
                                log_activity("🤖", "AI 문헌 선별 완료", detail)
                                return "AI 문헌 선별 완료 — " + detail

                            jobs.submit(active, "screen_train", "AI 학습·교차검증·전체 선별", _work_train, _apply_train)
                            st.rerun()
                        _jb = jobs.get(active, "screen_train")
                        if _jb is not None and _jb.status == "error" and _include_too_few(_jb.error):
                            raise ValueError(_jb.error)      # 아래 처리(오류 안내 + 추가 표본 뽑기)를 그대로 쓴다
                    except Exception as exc:
                        st.error(str(exc))
                        # Include가 너무 적어 교차검증 자체가 불가능한 경우: 모델이 없으니
                        # validation 표본을 늘릴 방법도 막히는 교착이 생긴다. 이때는 라벨이
                        # 필요 없는 PICO 유사도(zero-shot) 점수로 사후층화해 추가 표본을 뽑는다.
                        if "Include" in str(exc) and "교차검증" in str(exc):
                            st.info(
                                "적격 문헌이 너무 적어 모델을 만들 수 없습니다. 이 상태에서는 성능 지표도, "
                                "자동 제외도 의미가 없습니다. 아래에서 validation 표본을 추가로 뽑아 "
                                "적격 문헌을 10편 이상 확보한 뒤 다시 학습하세요."
                            )
                            bn = st.selectbox("추가로 라벨링할 편수", [200, 300, 400, 600],
                                              index=1, key="boot_ext_n")
                            if st.button("추가 validation 표본 뽑기 (PICO 유사도 기준)",
                                         width="stretch", key="btn_boot_ext"):
                                try:
                                    bp = bootstrap_extension_probabilities(
                                        df, criteria_text, pico.get("exclusion_criteria", ""))
                                    bext = build_validation_extension(
                                        df, label_df, bp, criteria_text,
                                        pico.get("exclusion_criteria", ""), n_add=int(bn))
                                    st.session_state["ext_sample_df"] = bext
                                    save_project_state(active, "ext_sample_df", bext)
                                    st.success(f"{len(bext)}편을 뽑았습니다. 아래에서 받아 O/X를 입력하세요.")
                                except Exception as exc2:
                                    st.error(str(exc2))
                            bext = st.session_state.get("ext_sample_df")
                            if isinstance(bext, pd.DataFrame) and not bext.empty:
                                st.download_button(
                                    f"추가 validation {len(bext)}편 다운로드",
                                    dataframe_to_excel_bytes(bext),
                                    "AI_Human_Validation_Extension.xlsx",
                                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                    type="primary", width="stretch",
                                )
                                st.caption(
                                    "판정을 끝낸 뒤, 기존 200편 라벨 파일과 이 파일을 합쳐 "
                                    "③ 라벨 업로드 단계에 올리면 됩니다."
                                )

    result = st.session_state.get("screening_result")
    if result:
        total_n = len(result.predictions)
        gm = result.metrics
        # 규칙 기반 단독 모드: 모델이 없으므로 ROC/F1/혼동행렬 같은 모델 지표는 존재하지 않는다.
        is_rule_only = str(gm.get("mode", "")) == "rule_only"
        quality_status = str(gm.get("quality_gate_status", "REVIEW"))
        auto_enabled = bool(gm.get("auto_exclusion_enabled", False))
        safe_candidate_n = int((result.predictions["AI_Recommendation"] == "안전 제외 후보").sum())
        operational_safe_n = safe_candidate_n if auto_enabled else 0
        review_n = total_n - operational_safe_n
        reduction_rate = (operational_safe_n / total_n * 100) if total_n else 0.0

        st.markdown('<div class="section-title" style="margin-top:18px;">최종 선별 결과</div>', unsafe_allow_html=True)
        if quality_status == "PASS":
            st.success(
                "Human validation 품질 게이트: PASS · 자동 제외가 활성화되었습니다. "
                "200편의 사람 판정과 out-of-fold 검증에서 정한 운영 기준을 충족했습니다."
            )
        else:
            reasons = gm.get("quality_gate_reasons", [])
            detail = " · ".join(map(str, reasons)) if reasons else "운영 기준을 충족하지 못했습니다."
            st.warning(
                "Human validation 품질 게이트: REVIEW · 자동 제외는 잠금 상태입니다. "
                f"AI 순위는 참고할 수 있지만 전체 문헌을 사람이 확인해야 합니다. {detail}"
            )

        st.download_button(
            "재현성 기록 다운로드 (run manifest · JSON)",
            build_run_manifest(result, criteria_text, pico.get("exclusion_criteria", ""),
                               gm.get("gate_rules_input"), st.session_state.get("screen_corpus_df")),
            f"SR_Studio_run_manifest_{str(gm.get('run_fingerprint', ''))[:8]}.json", "application/json",
            width="stretch", key="dl_manifest",
        )
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("사람이 확인할 문헌", f"{review_n:,}편")
        r2.metric("자동 제외 적용", f"{operational_safe_n:,}편")
        r3.metric("자동 제외 후보", f"{safe_candidate_n:,}편")
        r4.metric("실제 검토 부담 감소", f"{reduction_rate:.1f}%")
        st.caption(
            "필수 human screening은 처음 선정된 validation 표본 200편입니다. 그 200편으로 학습·OOF 검증·품질판정을 수행하며, "
            "PASS이면 안전 제외 후보를 자동 제외에 사용합니다. 단, 이 200편은 컷오프·규칙을 정한 개발 집합이므로 "
            "논문에는 아래 「자동 제외 검증」의 독립 무작위 감사 상한을 함께 보고하세요."
        )
        st.caption(
            "주의: PASS는 해당 200편 내부 human-validation과 OOF 예측에 근거한 운영상 품질 기준이며, "
            "라벨되지 않은 전체 코퍼스에서 관련 문헌이 절대 누락되지 않는다는 통계적 보장은 아닙니다."
        )

        # ------------------------------------------------------------------
        # Include가 부족해 자동 제외가 잠긴 경우: validation 표본을 '추가로' 뽑는다.
        # 학습에 쓴 라벨을 validation에 합치면 독립성이 깨져 추정이 낙관적으로 편향된다.
        # ------------------------------------------------------------------
        include_n_now = int(gm.get("include_n", 0))
        if not auto_enabled and include_n_now > 0:
            st.markdown('<div class="section-title" style="margin-top:18px;">Validation 표본 확장</div>', unsafe_allow_html=True)
            st.caption(
                f"현재 validation Include {include_n_now}편입니다. Include가 적으면 safe-exclude Recall의 "
                "신뢰구간이 넓어 자동 제외를 열 수 없습니다. 학습에 쓴 라벨을 합치면 독립성이 깨지므로, "
                "같은 코퍼스에서 validation 표본을 추가로 뽑아 라벨링합니다. "
                "추가 표본은 PICO 층 × AI 확률구간으로 사후층화해 Include가 실제로 있는 셀에 집중 배분하며, "
                "가중치는 셀별 N/n으로 다시 계산되므로 추정의 불편성이 유지됩니다."
            )
            ext_n = st.selectbox("추가로 라벨링할 편수", [100, 200, 300, 400], index=1, key="ext_n")
            labeled_val = st.session_state.get("screen_labeled_validation")
            corpus_df = st.session_state.get("screen_corpus_df")
            preds = result.predictions
            ext_ready = (
                corpus_df is not None
                and labeled_val is not None
                and "_Corpus_Row" in preds.columns
                and len(preds) == len(corpus_df)
            )
            probs_corpus = (
                preds.sort_values("_Corpus_Row")["AI_Probability"].to_numpy() if ext_ready else None
            )
            if not ext_ready:
                st.info(
                    "추가 표본을 뽑으려면 위에서 전체 문헌 파일과 라벨 파일을 다시 업로드해 주세요. "
                    "세션이 새로 시작되면 코퍼스가 메모리에 없습니다."
                )

            if ext_ready and st.button("① 추가 표본 배분 계획 보기", width="stretch", key="btn_ext_plan"):
                try:
                    plan = plan_validation_extension(
                        corpus_df, labeled_val, probs_corpus, pico_sectioned_text,
                        pico.get("exclusion_criteria", ""), n_add=int(ext_n))
                    st.session_state["ext_plan_df"] = plan
                except Exception as exc:
                    st.error(str(exc))

            plan = st.session_state.get("ext_plan_df") if ext_ready else None
            if isinstance(plan, pd.DataFrame) and not plan.empty:
                show = plan[plan["allocate"] > 0][
                    ["Cell", "N_corpus", "n_labeled", "include_labeled", "prevalence_est", "allocate", "expected_new_includes"]]
                st.dataframe(show, width="stretch", hide_index=True)
                exp_inc = float(plan["expected_new_includes"].sum())
                st.caption(
                    f"{int(ext_n)}편을 추가로 읽으면 Include가 약 {exp_inc:.1f}편 늘어날 것으로 추정됩니다 "
                    f"(현재 {include_n_now}편 → 약 {include_n_now + exp_inc:.0f}편). "
                    "자동 제외를 열려면 Include 10편 이상이 필요합니다."
                )
                if st.button("② 추가 표본 뽑기", width="stretch", key="btn_ext_build"):
                    try:
                        ext = build_validation_extension(
                            corpus_df, labeled_val, probs_corpus, pico_sectioned_text,
                            pico.get("exclusion_criteria", ""), n_add=int(ext_n))
                        st.session_state["ext_sample_df"] = ext
                        save_project_state(active, "ext_sample_df", ext)
                        st.success(f"{len(ext)}편을 뽑았습니다. Human_Label 열에 O 또는 X를 입력하세요.")
                    except Exception as exc:
                        st.error(str(exc))

            ext_sample = st.session_state.get("ext_sample_df") if ext_ready else None
            if isinstance(ext_sample, pd.DataFrame) and not ext_sample.empty:
                st.download_button(
                    f"③ 추가 validation {len(ext_sample)}편 다운로드",
                    dataframe_to_excel_bytes(ext_sample),
                    "AI_Human_Validation_Extension.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary", width="stretch",
                )
                ext_file = st.file_uploader(
                    "④ 판정을 완료한 AI_Human_Validation_Extension.xlsx 업로드",
                    type=["xlsx", "xls", "csv"], key="ext_upload")
                if ext_file:
                    try:
                        ext_df, _sheet = _read_screening_upload(ext_file)
                        merged_val, mstats = merge_validation_extension(
                            corpus_df, labeled_val, ext_df, probs_corpus,
                            pico_sectioned_text, pico.get("exclusion_criteria", ""))
                        st.session_state["screen_labeled_validation"] = merged_val
                        save_project_state(active, "screen_labeled_validation", merged_val)
                        m1, m2, m3 = st.columns(3)
                        m1.metric("합산 validation", f"{mstats['n_total']:,}편")
                        m2.metric("Include", f"{mstats['include_n']:,}편")
                        m3.metric("최대 가중치", f"{mstats['max_weight']:.1f}")
                        st.success(
                            "표본을 합치고 셀별 N/n으로 가중치를 다시 계산했습니다. "
                            "위의 학습 단계를 다시 실행하면 확장된 validation으로 품질 판정이 이루어집니다."
                        )
                    except Exception as exc:
                        st.error(str(exc))

        # ------------------------------------------------------------------
        # 동료심사 대응: 자동 제외 집합의 위험층화 감사 + known-item 복구 검사
        # ------------------------------------------------------------------
        if auto_enabled and safe_candidate_n > 0:
            st.markdown('<div class="section-title" style="margin-top:18px;">자동 제외 검증 (동료심사 대응)</div>', unsafe_allow_html=True)
            try:
                _rules_a = gm.get("gate_rules_input") or []
                _expo_r = [r_ for r_ in _rules_a if "I/E" in r_[0] or "노출" in r_[0]] or _rules_a
                _expo = _expo_r[0][1] if _expo_r else ""
                strata = audit_risk_strata(result.predictions, exposure_pattern=_expo)
                opts = audit_size_options(strata)
                cur = float(strata["최대_누락_추정"].sum())
                inc_est = float(pd.to_numeric(
                    result.predictions.get("Sampling_Weight", pd.Series([1.0] * len(result.predictions))),
                    errors="coerce").fillna(1.0)[
                    pd.to_numeric(result.predictions.get("Human_Label_Normalized",
                                                         pd.Series([np.nan] * len(result.predictions))),
                                  errors="coerce") == 1].sum())
                a1, a2 = st.columns(2)
                a1.metric("현재 누락 상한 (95%)", f"{cur:.0f}편")
                a2.metric("추정 전체 적격 문헌", f"{inc_est:.0f}편")
                st.caption(
                    "Recall 100%는 '라벨한 표본 안에서' 참일 뿐입니다. 심사자가 묻는 것은 읽지 않은 자동 제외 문헌이며, "
                    "그 답은 위 상한입니다. 상한이 추정 전체 적격 문헌 수에 비해 크면 아직 근거가 부족합니다."
                )
                st.dataframe(strata, width="stretch", hide_index=True)
                st.caption(
                    "V36: 읽은_편수에는 독립 감사 라벨만 들어갑니다(규칙·컷오프를 고르는 데 쓴 validation 라벨은 '개발라벨' 열에 참고로만). "
                    "감사 전에는 상한이 셀 크기와 같게 나오는 것이 정상입니다. "
                    "노출어가 **없어서** 제외된 셀은 논리적 근거가 있습니다 — PECO상 노출이 필수이므로 제목·초록에 "
                    "노출어가 없으면 적격 판정 자체가 불가능합니다. 근거가 필요한 쪽은 **노출어는 있는데 결과어가 없어 "
                    "제외된 셀**이고, 여기가 감사 대상입니다."
                )
                st.markdown("**목표 상한별 추가 감사 분량**")
                st.dataframe(opts, width="stretch", hide_index=True)

                tgt = st.selectbox("목표 누락 상한(편)", [100, 50, 25, 10], index=2, key="audit_target")
                if st.button("① 감사 표본 뽑기", width="stretch", key="btn_audit_build"):
                    try:
                        sizes = recommend_audit_sizes(strata, target_max_missed=float(tgt))
                        sample = build_risk_audit_sample(result.predictions, sizes, exposure_pattern=_expo)
                        st.session_state["audit_sample_df"] = sample
                        save_project_state(active, "audit_sample_df", sample)
                        st.success(f"{len(sample)}편을 뽑았습니다. Audit_Label 열에 O 또는 X를 입력하세요.")
                    except Exception as exc:
                        st.error(str(exc))

                a_sample = st.session_state.get("audit_sample_df")
                if isinstance(a_sample, pd.DataFrame) and not a_sample.empty:
                    st.download_button(
                        f"② 감사용 {len(a_sample)}편 다운로드",
                        dataframe_to_excel_bytes(a_sample),
                        "AI_AutoExclude_Audit.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary", width="stretch",
                    )
                    st.caption("적격 **가능성이 있으면 O**, 확실히 제외면 X. 애매하면 O로 두세요 — 누락을 찾는 것이 목적입니다.")
                    a_file = st.file_uploader("③ 판정 완료한 AI_AutoExclude_Audit.xlsx 업로드",
                                              type=["xlsx", "xls", "csv"], key="audit_upload")
                    if a_file:
                        try:
                            a_df, _sh = _read_screening_upload(a_file)
                            after = audit_risk_strata(result.predictions, exposure_pattern=_expo, audit_labels=a_df)
                            summ = summarize_audit(after, total_include_est=inc_est)
                            st.dataframe(after, width="stretch", hide_index=True)
                            if summ["found_include"] == 0:
                                st.success(
                                    f"감사 {summ['audited_n']:,}편에서 적격 후보가 나오지 않았습니다. "
                                    f"자동 제외 {summ['pool_n']:,}편에서 놓친 적격 문헌은 95% 신뢰수준에서 "
                                    f"최대 {summ['max_missed_upper']:.0f}편입니다. 이 수치를 Methods와 Limitations에 그대로 쓰세요."
                                )
                            else:
                                st.error(
                                    f"감사에서 적격 후보가 {summ['found_include']}편 나왔습니다. 자동 제외를 그대로 쓰면 안 됩니다. "
                                    "해당 문헌의 Gate_Fail_Reason을 확인해 결과어/노출어 사전을 보강한 뒤 다시 선별하세요."
                                )
                        except Exception as exc:
                            st.error(str(exc))
            except Exception as exc:
                st.caption(f"감사 설계를 만들 수 없습니다: {exc}")

            with st.expander("Known-item 복구 검사 (이미 적격임을 아는 문헌이 제외되지 않았는지)", expanded=False):
                st.caption(
                    "연구계획서 인용문헌, 선행 리뷰의 포함문헌, 다른 경로로 이미 찾은 적격 문헌의 제목을 "
                    "한 줄에 하나씩 넣으세요. 통계적 상한보다 심사자 설득력이 큰 증거입니다."
                )
                known_text = st.text_area("알려진 적격 문헌 제목", height=140, key="known_items")
                if st.button("복구 검사 실행", width="stretch", key="btn_known"):
                    titles = [t.strip() for t in str(known_text).splitlines() if t.strip()]
                    if not titles:
                        st.warning("제목을 한 줄에 하나씩 입력해 주세요.")
                    else:
                        tbl, ks = known_item_recovery(result.predictions, titles)
                        st.dataframe(tbl, width="stretch", hide_index=True)
                        if ks["passed"]:
                            st.success(
                                f"{ks['n_known']}편 중 {ks['n_found_in_corpus']}편을 코퍼스에서 찾았고, "
                                "자동 제외된 문헌은 없습니다."
                            )
                        else:
                            st.error(
                                f"알려진 적격 문헌 {ks['n_auto_excluded']}편이 자동 제외되었습니다. "
                                "자동 제외를 적용하면 안 됩니다."
                            )

        if is_rule_only:
            st.info(
                "규칙 기반 단독 모드입니다. 확률 모델을 쓰지 않으므로 ROC-AUC·F1·혼동행렬은 "
                "존재하지 않습니다. 제외는 전부 규칙으로 이루어지고 결과는 실행마다 완전히 동일합니다. "
                f"규칙 적용: {', '.join(gm.get('gate_kept_rules', []))} · "
                f"human Include 탈락 {int(gm.get('gate_fn_on_labels', 0))}편 · "
                f"입력 지문 {str(gm.get('run_fingerprint',''))[:8]}"
            )
            st.caption(
                "읽는 순서는 PICO 유사도로만 정합니다. 순위의 정밀도는 지도학습 모드보다 낮으므로 "
                "'사람 검토'로 분류된 문헌은 순서와 무관하게 전부 읽으셔야 합니다."
            )

        if is_rule_only:
            st.markdown('<div class="section-title" style="margin-top:18px;">논문용 성능 Figure</div>',
                        unsafe_allow_html=True)
            st.caption(
                "규칙 기반 선별에는 ROC/PR/AUC/F1이 정의되지 않습니다. 대신 "
                "A 선별 효율 · B 적격 문헌 보존율(95% CI) · C 작업량 감소 3패널을 만듭니다. "
                "B의 internal QC는 규칙 개발에 쓰인 집합이므로 흰 점으로 구분 표시되며, "
                "독립 집합(known-item, 무작위 감사)을 입력하면 파란 점으로 함께 그려집니다."
            )
            fc1, fc2 = st.columns(2)
            with fc1:
                ki_tot = st.number_input("Known-item: PECO 적격 문헌 수", min_value=0, value=0, step=1,
                                         key="fig_ki_total")
                ki_keep = st.number_input("그중 자동 제외되지 않은 수", min_value=0, value=0, step=1,
                                          key="fig_ki_keep")
            with fc2:
                au_tot = st.number_input("독립 감사: 읽은 편수", min_value=0, value=0, step=1,
                                         key="fig_au_total")
                au_found = st.number_input("그중 적격으로 판정된 수", min_value=0, value=0, step=1,
                                           key="fig_au_found")
            rsets = [{
                "label": "Internal QC (rule development)",
                "retained": int(gm.get("labeled_include_retained", gm.get("include_n", 0))),
                "total": int(gm.get("include_n", 0)),
                "kind": RETENTION_KIND_DEV,
            }]
            if int(ki_tot) > 0:
                rsets.append({"label": "Known-item recovery (eligible only)",
                              "retained": int(ki_keep), "total": int(ki_tot),
                              "kind": RETENTION_KIND_IND})
            if int(au_found) > 0:
                # 감사에서 적격으로 판정된 문헌은 전부 자동 제외된 것이므로 보존 0편이다.
                rsets.append({"label": "Independent random audit",
                              "retained": 0, "total": int(au_found),
                              "kind": RETENTION_KIND_IND})
            audit_arg = None
            if int(au_tot) > 0:
                # 적격을 한 편도 못 찾았으면 '보존율'이 아니라 '누락 상한'으로 적어야 한다.
                audit_arg = {"n_read": int(au_tot), "n_found": int(au_found),
                             "pool_n": int(gm.get("auto_excluded_n", 0))}
            if st.button("Figure 생성", width="stretch", key="btn_rule_fig"):
                try:
                    st.session_state["rule_fig"] = build_rule_performance_figure(
                        result, rsets, audit=audit_arg)
                except Exception as exc:
                    st.error(str(exc))
            figs = st.session_state.get("rule_fig")
            if figs:
                mimes = {"pdf": "application/pdf", "svg": "image/svg+xml",
                         "png": "image/png", "tiff": "image/tiff"}
                tabs = st.tabs(["3패널 합본", "A 선별 효율", "B 안전성", "C 작업량"])
                for tab, prefix, fname in zip(
                        tabs, ["", "A_", "B_", "C_"],
                        ["Figure_Screening_Performance",
                         "Figure_A_Screening_Efficiency",
                         "Figure_B_Safety",
                         "Figure_C_Workload"]):
                    with tab:
                        st.image(figs[prefix + "png"], width="stretch")
                        cols = st.columns(4)
                        for col, fmt in zip(cols, ["pdf", "svg", "png", "tiff"]):
                            col.download_button(fmt.upper(), figs[prefix + fmt],
                                                f"{fname}.{fmt}", mimes[fmt],
                                                width="stretch",
                                                key=f"dl_{prefix}{fmt}")
                st.caption("PDF/SVG는 벡터, PNG/TIFF는 600 dpi(TIFF는 LZW 압축)입니다. "
                           "주석은 모두 축 바깥에 배치되어 데이터와 겹치지 않습니다.")

        st.download_button(
            "Human validation 품질관리 보고서 다운로드",
            build_validation_report_excel_bytes(result),
            "AI_Human_Validation_QC_Report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            width="stretch",
        )

        if gm.get("gate_active"):
            gs = gm.get("gate_stats", {})
            st.info(
                "규칙 게이트가 적용되었습니다(human Include를 떨어뜨리는 규칙은 자동 비활성화됩니다). "
                f"게이트 제외 {int(gs.get('corpus_removed_n', 0)):,}편 · human Include 탈락 {int(gs.get('labeled_include_removed_n', 0))}편"
            )
        else:
            st.caption(
                "규칙 게이트가 적용되지 않았습니다. 기본 규칙이 human Include를 한 편이라도 떨어뜨렸거나, "
                "게이트 통과 라벨이 부족한 경우입니다. 위 품질관리 보고서에서 사유를 확인하세요."
            )

        if not is_rule_only:
          with st.expander("검증 성능 자세히 보기", expanded=False):
            m = result.metrics
            conf = result.confusion
            st.markdown("**A. 실제 자동 제외 정책 안전성**")
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Safe-exclude Recall (가중)", f"{m.get('policy_safe_recall_weighted', 0.0)*100:.1f}%")
            a2.metric("Safe-exclude FN", f"{int(m.get('policy_safe_fn', 0))}편")
            a3.metric("95% 단측 Recall 하한", f"{m.get('policy_safe_recall_lower_ci', 0.0)*100:.1f}%")
            a4.metric("Final WSS (가중)", f"{m.get('policy_safe_wss_weighted', 0.0)*100:.1f}%")
            st.caption(
                "Safe-exclude Recall은 '우선 검토 + 경계 문헌'을 모두 사람이 읽는 것으로 두고, "
                "자동 제외 영역 때문에 human Include가 사라지는지를 직접 계산한 핵심 안전성 지표입니다."
            )

            try:
                lc_tbl, lc_stats = label_consistency_check(result.predictions)
                if len(lc_tbl):
                    flagged = int(lc_stats.get("flagged", 0))
                    st.markdown("**A-2. 라벨 일관성**")
                    l1, l2 = st.columns(2)
                    l1.metric("Include 간 유사도(중앙값)", f"{lc_stats.get('median_inc_similarity', 0.0):.3f}")
                    l2.metric("재확인 권고", f"{flagged}편")
                    if lc_stats.get("median_inc_similarity", 1.0) < 0.10:
                        st.error(
                            "Include끼리 어휘가 거의 겹치지 않습니다. 같은 적격 기준으로 판정했다면 나타나기 어려운 "
                            "패턴이며, 서로 성격이 다른 문헌이 Include로 섞였을 가능성이 큽니다. "
                            "아래 표의 '재확인_권고' 문헌부터 기준을 다시 적용해 보세요. "
                            "모델 성능(ROC-AUC, F1)은 이 문제가 해결되기 전에는 의미가 없습니다."
                        )
                    st.dataframe(lc_tbl, width="stretch", hide_index=True)
            except Exception:
                pass

            st.markdown("**B. AI 우선순위 모델 성능**")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("OOF Recall (가중)", f"{m.get('policy_priority_recall_weighted', 0.0)*100:.1f}%")
            b2.metric("OOF Recall (비가중)", f"{m.get('policy_priority_recall_unweighted', 0.0)*100:.1f}%")
            b3.metric("Min-fold Recall", f"{m.get('policy_min_fold_priority_recall', 0.0)*100:.1f}%")
            b4.metric("Priority FN", f"{int(m.get('policy_priority_fn', 0))}편")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("ROC-AUC", f"{m.get('roc_auc', 0.0):.3f}")
            c2.metric("Average Precision", f"{m.get('average_precision', 0.0):.3f}")
            c3.metric("F1 (OOF)", f"{m.get('f1', 0.0):.3f}")
            c4.metric("Precision (OOF)", f"{m.get('precision', 0.0)*100:.1f}%")
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("WSS@95 (가중)", f"{m.get('wss_weighted', 0.0)*100:.1f}%")
            d2.metric("Threshold", f"{m.get('threshold', result.threshold):.3f}")
            d3.metric("Random seed", f"{int(m.get('random_seed', 42))}")
            d4.metric("입력 지문", f"{str(m.get('run_fingerprint',''))[:8]}")
            st.caption(
                "F1은 희귀 사건 선별에서 단독 판단 기준이 되기 어렵습니다(Include 비율이 낮으면 "
                "Recall을 올릴수록 Precision이 급격히 떨어져 F1이 낮게 나옵니다). "
                "Recall과 WSS를 주 지표로 보고 F1·Precision은 함께 보고하는 보조 지표로 쓰세요. "
                "입력 지문은 코퍼스·라벨·버전·seed의 해시입니다. 지문이 같으면 결과도 항상 같습니다."
            )
            st.caption(
                "OOF(out-of-fold) 예측은 각 validation 문헌을 그 문헌을 학습에 사용하지 않은 fold 모델로 예측합니다. "
                "Threshold는 sampling-weighted Recall ≥95%를 만족하는 후보 중 WSS가 최대가 되도록 고정됩니다."
            )

            st.markdown("**C. Human validation 구성**")
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Validation", f"{int(m.get('labeled_n', 0)):,}/{int(m.get('validation_expected_n', 0)):,}편")
            d2.metric("Include", f"{int(m.get('include_n', 0)):,}편")
            d3.metric("목표 Recall", f"{m.get('recall_target', 0.95)*100:.0f}%")
            d4.metric("Algorithm", str(m.get("algorithm_version", "V30")))

            _policy_safe_series = result.predictions.get(
                "Policy_Safe_Excluded", pd.Series(0, index=result.predictions.index)
            )
            safe_err_df = result.predictions[
                (result.predictions.get("Human_Label_Normalized", pd.Series(np.nan, index=result.predictions.index)) == 1)
                & (pd.to_numeric(_policy_safe_series, errors="coerce").fillna(0).astype(int) == 1)
            ].copy()
            if len(safe_err_df):
                st.markdown("**자동 제외 영역에서 발견된 human Include**")
                cols = [c for c in ["Title", "Abstract", "Training_Stratum", "Sampling_Weight", "CV_Probability", "AI_Probability", "Gate_Fail_Reason"] if c in safe_err_df.columns]
                st.dataframe(safe_err_df[cols], width="stretch", hide_index=True)
                st.error("이 문헌이 존재하므로 자동 제외 품질 게이트는 PASS가 될 수 없습니다.")

            st.markdown("**논문 Methods용 자동 생성 문구**")
            st.code(validation_methods_text(result), language="text")

            st.markdown("**성능 Figure**")
            perf_figs = _screening_performance_figure_bytes(result, total_n, operational_safe_n)
            figure_order = [
                ("01_ROC_Curve.png", "ROC Curve"),
                ("02_Precision_Recall_Curve.png", "Precision–Recall Curve"),
                ("03_Confusion_Matrix.png", "Confusion Matrix"),
                ("04_Screening_Efficiency.png", "Screening Efficiency"),
            ]
            for fname, title in figure_order:
                if fname in perf_figs:
                    st.markdown(f"**{title}**")
                    st.image(perf_figs[fname], width=620)
                    st.download_button(
                        f"{title} PNG 다운로드",
                        perf_figs[fname], fname, "image/png",
                        key=f"download_{fname}", width="stretch",
                    )
            if perf_figs:
                st.download_button(
                    "성능 Figure 4개 ZIP 다운로드",
                    _zip_bytes(perf_figs),
                    "AI_Screening_Performance_Figures.zip", "application/zip",
                    width="stretch",
                )

        counts = result.predictions["AI_Recommendation"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("우선 검토", f"{int(counts.get('우선 검토', 0)):,}편")
        c2.metric("경계 문헌", f"{int(counts.get('경계 문헌', 0)):,}편")
        c3.metric("초록 없음", f"{int(counts.get(MANUAL_REVIEW_TIER, 0)):,}편")
        c4.metric("안전 제외 후보", f"{int(counts.get('안전 제외 후보', 0)):,}편")
        if int(counts.get(MANUAL_REVIEW_TIER, 0)) > 0:
            st.caption(
                "초록이 없는 레코드는 제목만으로 PECO 판정이 불가능하므로 자동 제외하지 않고, "
                "임계값·안전 컷오프 추정에서도 제외한 뒤 별도로 분리했습니다. 이 묶음은 사람이 직접 확인하세요."
            )

        _BAND_CSS = {"상": "#D3E8D3", "중": "#FBF0C4", "하": "#EEF0F3", "초록없음": "#FFF2CC"}

        def _shade_priority(row):
            status = row.get("AI_Recommendation", "")
            if status == "안전 제외 후보":
                return ["background-color: #B8BDC6; color: #111827"] * len(row)
            band = str(row.get("검토_우선도", "") or "")
            if band in _BAND_CSS:
                return [f"background-color: {_BAND_CSS[band]}; color: #111827"] * len(row)
            if status == "경계 문헌":
                return ["background-color: #EEF0F3; color: #111827"] * len(row)
            return ["background-color: #FFFFFF; color: #111827"] * len(row)

        st.markdown('<div class="section-title">AI 순위 결과</div>', unsafe_allow_html=True)
        if "검토_우선도" in result.predictions.columns:
            st.caption(
                "색은 읽는 순서를 돕는 표시일 뿐이며 제외 결정과 무관합니다. "
                "초록 = PICO와 가장 가까움, 노랑 = 중간, 회색 = 먼 쪽, 연노랑 = 초록 없음. "
                "**'사람 검토'로 분류된 문헌은 색과 상관없이 전부 읽으셔야 합니다** — "
                "실제로 적격 문헌이 '하' 밴드에서도 나옵니다."
            )
        st.dataframe(
            result.predictions.head(1000).style.apply(_shade_priority, axis=1),
            width="stretch",
            height=540,
        )
        st.download_button(
            "AI 선별 결과 전체 다운로드",
            build_grouped_excel_bytes(result.predictions),
            "AI_Screening_Ranked.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            width="stretch",
        )

        if auto_enabled:
            review_df = result.predictions[result.predictions["AI_Recommendation"] != "안전 제외 후보"].copy()
            safe_df = result.predictions[result.predictions["AI_Recommendation"] == "안전 제외 후보"].copy()
        else:
            review_df = result.predictions.copy()
            safe_df = result.predictions[result.predictions["AI_Recommendation"] == "안전 제외 후보"].copy()

        st.download_button(
            "원본 순서 그대로 (행 색 표시)",
            build_original_order_excel_bytes(
                result.predictions, st.session_state.get("screen_corpus_df")),
            "AI_Screening_OriginalOrder.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        st.caption(
            "업로드한 파일의 행 순서를 그대로 두고 판정 열과 행 색만 입힌 버전입니다. "
            "회색 = 자동 제외, 초록/노랑/연회색 = 사람 검토(상/중/하), 노랑 = 초록 없음. "
            "두 번째 시트에 색 범례가 있습니다."
        )

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "사람이 확인할 문헌 다운로드",
                dataframe_to_excel_bytes(review_df),
                "AI_Human_Review_Required.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                width="stretch",
            )
        with d2:
            safe_label = "자동 제외 문헌 다운로드" if auto_enabled else "안전 제외 후보(참고용) 다운로드"
            safe_name = "AI_Auto_Exclude_PASS.xlsx" if auto_enabled else "AI_Safe_Exclude_Candidates_REVIEW_ONLY.xlsx"
            st.download_button(
                safe_label,
                dataframe_to_excel_bytes(safe_df),
                safe_name,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                disabled=(len(safe_df) == 0),
                width="stretch",
            )

        if auto_enabled:
            st.info(
                "자동 제외를 논문에 쓰려면 「자동 제외 검증」에서 자동 제외 문헌 중 무작위 감사 표본을 읽고 "
                "누락 상한(95%)을 보고하세요. 내부 validation만으로는 독립 성능을 주장할 수 없습니다."
            )
        else:
            st.warning(
                "현재는 자동 제외를 사용하지 마세요. 품질관리 보고서의 원인과 safe-exclude error를 확인한 뒤 PICO/PECO 또는 모델 설정을 수정해 새 200편 validation으로 재평가하는 것이 안전합니다."
            )

elif nav == "ai_screen":
    import ai_screen_page
    ai_screen_page.render(active, records, pico, log_activity)

elif nav == "data_extract":
    import data_extract_page
    data_extract_page.render(active, pico, log_activity)

elif nav == "prisma":
    import prisma_page
    prisma_page.render(active, records)

elif nav == "pdf_analysis":
    hero(
        "PDF 분석",
        "논문 PDF에서 연구 기본정보를 자동으로 찾아 구조화합니다. 자동 추출 결과는 반드시 원문 근거와 함께 확인하세요.",
        eyebrow="PDF STUDY PARSER",
    )
    st.info("연구 정보(동물종·주령·용량 등)만 찾습니다. 표의 n·평균·SD는 「PDF 지표 추출」, 그래프 값은 「Figure 값 추출」을 쓰세요.")
    pdf_files = st.file_uploader(
        "PDF 업로드", type=["pdf"], accept_multiple_files=True, key="pdf_stage1_upload"
    )
    jobs.panel(active, "pdf_extract")
    run_pdf = st.button(
        "PDF 기본정보 추출", type="primary", width="stretch",
        disabled=not pdf_files or jobs.is_running(active, "pdf_extract"), key="run_pdf_stage1"
    )
    if run_pdf and pdf_files:
        blobs = [(pdf.name, pdf.getvalue()) for pdf in pdf_files]      # 화면의 업로더에 의존하지 않도록 바이트로 복사
        _slug = active

        def _work_pdf(ctx):
            results = []
            for idx, (name, data) in enumerate(blobs, start=1):
                ctx.check()
                ctx.set((idx - 1) / len(blobs), f"{idx}/{len(blobs)}개 · {name}")
                try:
                    results.append(analyze_pdf_bytes(data, name))
                except Exception as exc:
                    results.append({"filename": name, "warning": str(exc), "fields": {}, "pages": 0, "text_length": 0})
            if _slug:
                save_project_state(_slug, "pdf_extractions", results)
            return results

        def _apply_pdf(results):
            st.session_state["pdf_extractions"] = results
            keepalive.forget("pdf_edit_")        # 새 추출값이 이전 편집값에 가려지지 않게
            log_activity("📄", "PDF 기본정보 추출", f"{len(results)}개 PDF")
            return f"PDF 기본정보 추출 완료 — {len(results)}개"

        jobs.submit(active, "pdf_extract", "PDF 기본정보 추출", _work_pdf, _apply_pdf, cancellable=True)
        st.rerun()

    pdf_results = st.session_state.get("pdf_extractions", [])
    if not pdf_results:
        empty_state("PDF", "분석된 PDF가 없습니다", "논문 PDF를 업로드하고 기본정보 추출을 실행하세요.")
    else:
        all_rows = []
        for doc_idx, result_doc in enumerate(pdf_results):
            all_rows.append(extraction_to_dataframe(result_doc))
            with st.expander(f"{doc_idx + 1}. {result_doc.get('filename', 'PDF')}", expanded=(doc_idx == 0)):
                if result_doc.get("warning"):
                    st.warning(result_doc["warning"])
                st.caption(f"{result_doc.get('pages', 0)}페이지 · 추출 텍스트 {result_doc.get('text_length', 0):,}자")
                fields = result_doc.get("fields", {})
                edited_values = {}
                groups = [
                    ("논문 정보", ["study"]),
                    ("실험동물", ["species", "sex", "age", "model"]),
                    ("중재 정보", ["intervention", "dose", "duration", "route"]),
                    ("군 및 통계", ["control_groups", "treat_groups", "sample_size", "dispersion"]),
                ]
                for section, keys in groups:
                    st.markdown(f'<div class="section-title" style="margin-top:16px;">{section}</div>', unsafe_allow_html=True)
                    for row_start in range(0, len(keys), 2):
                        cols = st.columns(2)
                        for col, key in zip(cols, keys[row_start:row_start + 2]):
                            item = fields.get(key, {})
                            conf = float(item.get("confidence", 0.0) or 0.0)
                            conf_color = "#24a36a" if conf >= 0.85 else ("#f59e0b" if conf >= 0.5 else "#dc5a5a")
                            conf_label = "높음" if conf >= 0.85 else ("보통" if conf >= 0.5 else "낮음")
                            with col:
                                edited_values[key] = st.text_input(
                                    FIELD_LABELS[key], value=str(item.get("value", "")),
                                    key=f"pdf_edit_{doc_idx}_{key}"
                                )
                                st.markdown(
                                    f'<span style="display:inline-block;padding:3px 11px;border-radius:999px;'
                                    f'background:{conf_color}1a;color:{conf_color};font-size:.88rem;font-weight:700;">'
                                    f'신뢰도 {conf * 100:.0f}% · {conf_label}</span>',
                                    unsafe_allow_html=True,
                                )
                                evidence = str(item.get("evidence", "")).strip()
                                if evidence:
                                    with st.popover("원문 근거"):
                                        st.write(evidence)
                    st.markdown('<hr style="margin:10px 0;border-color:#eef0f6;">', unsafe_allow_html=True)
                if st.button("수정 내용 저장", key=f"save_pdf_edit_{doc_idx}", width="stretch"):
                    for key, value in edited_values.items():
                        result_doc.setdefault("fields", {}).setdefault(key, {})["value"] = value
                    st.session_state["pdf_extractions"] = pdf_results
                    if active:
                        save_project_state(active, "pdf_extractions", pdf_results)
                    st.success("수정 내용을 저장했습니다.")

        if all_rows:
            combined_extract = pd.concat(all_rows, ignore_index=True)
            st.download_button(
                "PDF 기본정보 추출표 다운로드",
                dataframe_to_excel_bytes(combined_extract),
                "PDF_Study_Characteristics.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary", width="stretch",
            )
        if st.button("PDF 분석 결과 초기화", width="stretch"):
            st.session_state.pop("pdf_extractions", None)
            keepalive.forget("pdf_edit_")
            if active:
                save_project_state(active, "pdf_extractions", [])
            st.rerun()

# ===========================================================================
# Figure Data Extractor — 2D plot 수치 추출
# ===========================================================================
elif nav == "figure_digitizer":
    hero(
        "Figure 값 추출",
        "그래프 이미지를 올리면 축을 자동으로 맞추고 막대·점의 Mean과 오차를 읽어 SD로 돌려줍니다.",
        eyebrow="FIGURE DATA EXTRACTOR",
    )
    render_figure_digitizer()


# ===========================================================================
# 6. 문헌 분석
# ===========================================================================
elif nav == "analytics":
    hero("문헌 분석", "현재 프로젝트에 담긴 문헌의 구성과 완성도를 살펴봅니다.", eyebrow="문헌 분석")
    if records.empty:
        empty_state("◈", "분석할 문헌이 없습니다", "먼저 「📥 가져오기 · 중복 제거」 탭을 진행하세요.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("문헌 수", f"{len(records):,}")
        with c2:
            st.metric("발행 연도 종류", f"{records['year'].replace('', pd.NA).nunique():,}")
        with c3:
            st.metric("출처 수", f"{records['source'].nunique():,}")

        years = records[records["year"].astype(str).str.match(r"^\d{4}$")].groupby("year").size().reset_index(name="문헌 수")
        if not years.empty:
            fig = px.bar(years, x="year", y="문헌 수", color_discrete_sequence=["#3A4E86"])
            fig.update_layout(title=dict(text="발행 연도별 분포 (오래된 순)", y=0.96), height=380, margin=dict(l=10, r=10, t=55, b=45), xaxis_title="연도")
            st.plotly_chart(fig, width="stretch")

        sources = records.groupby("source").size().sort_values(ascending=False).head(20).reset_index(name="문헌 수")
        fig2 = px.bar(sources, x="문헌 수", y="source", orientation="h", color_discrete_sequence=["#FFCE45"])
        fig2.update_layout(title=dict(text="출처별 상위 20건", y=0.97), height=440, margin=dict(l=10, r=10, t=55, b=45),
                           yaxis={"categoryorder": "total ascending"}, yaxis_title="")
        st.plotly_chart(fig2, width="stretch")

# ===========================================================================
# 6. 메타분석 Figure (V36: meta_page.py — Forest / Sensitivity / Trim-and-fill / Table S2)
# ===========================================================================
elif nav == "meta":
    import meta_page
    meta_page.render(active, log_activity)


# ===========================================================================
# 메타분석 가능성 예측 (feasibility_page.py — 검색·표본 판정·전문 확인 → outcome별 k 예측)
# ===========================================================================
elif nav == "search":
    import search_page
    search_page.render(active, pico)


elif nav == "feasibility":
    import feasibility_page
    feasibility_page.render(active, log_activity)


# ===========================================================================
# 7. 내보내기
# ===========================================================================
elif nav == "export":
    hero("내보내기", "그림·표·Methods·검색식·PRISMA를 한 번에 받거나, 문헌 목록만 받습니다.", eyebrow="내보내기")
    import export_bundle
    export_bundle.render(active, records)
    if records.empty:
        empty_state("◈", "내보낼 문헌이 없습니다", "먼저 「📥 가져오기 · 중복 제거」 탭을 진행하세요.")
    else:
        final = screening_export(records)
        st.dataframe(final.head(100), width="stretch", height=440)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Excel (.xlsx) 다운로드", dataframe_to_excel_bytes(final), "Final_Screening.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary", width="stretch",
            )
        with c2:
            st.download_button(
                "CSV (.csv) 다운로드", final.to_csv(index=False).encode("utf-8-sig"), "Final_Screening.csv",
                "text/csv", width="stretch",
            )
