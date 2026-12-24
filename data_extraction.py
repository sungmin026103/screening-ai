"""PDF 표의 값 → 메타분석용 행(실험군·대조군 n/Mean/SD). 화면은 data_extract_page.py.

원칙: 숫자는 PDF 글자에서만 온다. 계산은 SEM → SD(× √n) 하나뿐이고 식을 남긴다.
모르거나 후보가 둘 이상이면 채우지 않고 이유를 적는다. 사람이 '확인'한 행만 내보낸다(ready()가 막는다).
"""
from __future__ import annotations

import io
import math
import re

import pandas as pd

import pdf_tables as T

N_PAT = re.compile(r"\bn\s*(?:=|¼|:)\s*(\d{1,3})(?!\d|\.\d)(?:\s*(?:[-–−]|to|or|,|/)\s*(\d{1,3})(?!\d|\.\d))?", re.I)
N_WORD = re.compile(r"\b(\d{1,3})\s*(?:[-–]\s*(\d{1,3})\s*)?(?:rats|mice|animals|rabbits|hamsters)\s*(?:per|/|in each|for each)\s*(?:group|experimental group)", re.I)
SEM_PAT = re.compile(r"\bS\.?\s?E\.?\s?M\.?\b|\bstandard errors?\b|(?:±|\+/-|\(|means?\s6)\s*S\.?E\.?\b|\bSEs?\b", re.I)
SD_PAT = re.compile(r"\bS\.?\s?D\.?(?:s)?\b(?!\s*(?:rats?|rat\b))|\bstandard deviations?\b", re.I)
SD_RAT = re.compile(r"Sprague|\(SD\)\s*rats?|\bSD\s+(?:rats?|male|female)", re.I)
COLUMNS = ["Study", "Outcome", "Unit", "dose", "Mean_treat", "SD_treat", "N_treat", "Mean_control", "SD_control", "N_control",
           "Intervention", "Intervention_day", "Species", "Gender", "Species_age_wk", "Route"]
NUMERIC = ["Mean_treat", "SD_treat", "N_treat", "Mean_control", "SD_control", "N_control"]


# ---------------------------------------------------------------------------
# n · 오차 종류
# ---------------------------------------------------------------------------
def n_values(text: str) -> list[tuple[int, int]]:
    """글에 나온 n을 (최소, 최대)로. 'n = 6–8'은 (6, 8)."""
    out = []
    for pat in (N_PAT, N_WORD):
        for m in pat.finditer(text or ""):
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) else a
            if 2 <= a <= 300 and 2 <= b <= 300:
                out.append((min(a, b), max(a, b)))
    return list(dict.fromkeys(out))


def pick_n(sources: list[tuple[str, str]]) -> tuple[int | None, str, list[str]]:
    """[(이름, 글)]을 가까운 곳부터 본다 → (n, 출처, 문제). 범위거나 여러 값이면 고르지 않는다."""
    for name, text in sources:
        vals = n_values(text)
        if not vals:
            continue
        if len(vals) == 1 and vals[0][0] == vals[0][1]:
            return vals[0][0], name, ([] if name != "본문" else ["n을 표가 아니라 본문에서 가져왔습니다"])
        shown = ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in vals)
        return None, name, [f"n이 하나로 정해지지 않습니다({name}: {shown})"]
    return None, "", ["n을 찾지 못했습니다"]


def dispersion(sources: list[tuple[str, str]]) -> tuple[str, str, list[str]]:
    """'SD' | 'SEM' | ''. 표 설명을 먼저, 없으면 본문. 한곳에 둘 다 나오면 정하지 않는다."""
    for name, text in sources:
        t = SD_RAT.sub(" ", text or "")
        sem, sd = bool(SEM_PAT.search(t)), bool(SD_PAT.search(t))
        if sem and sd:
            return "", name, [f"SD와 SEM이 함께 나옵니다({name}). 어느 쪽인지 고르세요"]
        if sem or sd:
            return ("SEM" if sem else "SD"), name, ([] if name != "본문" else ["SD/SEM 표시를 표가 아니라 본문에서 가져왔습니다"])
    return "", "", ["SD인지 SEM인지 찾지 못했습니다"]


def stat_sentences(text: str) -> str:
    """본문에서 '평균 ± …으로 표시' 문장만(다른 곳의 SD·SEM과 섞지 않게)."""
    return " ".join(s for s in re.split(r"(?<=[.;])\s+", re.sub(r"\s+", " ", text or ""))
                    if re.search(r"\b(means?|averages?)\b", s, re.I) and re.search(r"±|\+/-|\bSEM?\b|\bSD\b|S\.E|S\.D|standard", s))[:2000]


# ---------------------------------------------------------------------------
# 지표 찾기 · 군 짝짓기
# ---------------------------------------------------------------------------
def _tok(s: str) -> list[str]:
    s = str(s).lower().replace("β", "beta").replace("α", "alpha").replace("γ", "gamma")
    return re.findall(r"[a-z0-9가-힣]+", s)


def parse_outcomes(text: str) -> list[tuple[str, list[str]]]:
    """한 줄에 하나: '이름: 표에 나올 말, 다른 말'. 콜론이 없으면 이름으로 찾는다."""
    out = []
    for ln in str(text or "").splitlines():
        name, _, syn = ln.partition(":")
        if name.strip():
            out.append((name.strip(), [x.strip() for x in re.split(r"[,;]", syn) if x.strip()] or [name.strip()]))
    return out


def matches(label: str, terms: list[str]) -> bool:
    """찾을 말의 단어가 행 이름에 모두 있을 때(순서 무관, 부분 단어는 인정하지 않음)."""
    have = set(_tok(label))
    return any(t and set(_tok(t)) <= have for t in terms)


def unit_of(label: str) -> str:
    m = re.findall(r"[(\[]([^()\[\]]*(?:\([^()]*\))?[^()\[\]]*)[)\]]\s*$", label.strip()) or re.findall(r",\s*([^,\s]+)\s*$", label)
    u = m[-1].strip() if m else ""
    return u if u and len(u) <= 25 and not re.fullmatch(r"n\s*=.*", u) else ""


def suggest_pairs(groups: list[str], intervention: str = "") -> list[tuple[int, int]]:
    """(중재군, 대조군) 제안. 중재군 이름에서 중재물질·용량을 뺀 것과 이름이 가장 비슷한 군을 대조군으로.
    예: 'HU+AX' → 'HU'. 하나로 정해지지 않으면 제안하지 않는다."""
    iv = {t for t in _tok(intervention) if len(t) > 1}
    if not iv:
        return []
    clean = [re.sub(r"\(?\bn\s*=\s*\d+\)?", " ", g) for g in groups]
    toks = [set(_tok(g)) for g in clean]
    treated = [i for i, t in enumerate(toks) if t & iv or any(x.startswith(tuple(iv)) for x in t if len(x) > 2)]
    out = []
    for i in treated:
        base = {t for t in toks[i] if t not in iv and not re.fullmatch(r"\d+(mg|g|kg|ug|μg|day|d|w)?|mg|kg|g|day|low|high|medium|dose", t)}
        cand = [j for j in range(len(groups)) if j not in treated]
        if not base:                                             # 'Curcumin'처럼 중재 이름만 있으면 대조군이 하나일 때만
            if len(cand) == 1:
                out.append((i, cand[0]))
            continue
        exact = [j for j in cand if toks[j] == base]
        if len(exact) == 1:
            out.append((i, exact[0]))
    return out


# ---------------------------------------------------------------------------
# 행 만들기 · 검사
# ---------------------------------------------------------------------------
def to_sd(disp: float, kind: str, n) -> tuple[float | None, str]:
    if kind == "SD":
        return disp, ""
    if kind == "SEM" and n:
        return disp * math.sqrt(n), f"SD = {disp:g} × √{int(n)}"
    return None, ""


def orientation(t: T.Table, terms: list[str]) -> str:
    """지표가 행 이름에 있으면 'row', 열 머리글에 있으면 'col'(군이 행)."""
    if any(matches(f"{r.section} {r.label}", terms) for r in t.rows):
        return "row"
    return "col" if any(matches(h, terms) for r in t.rows[:1] for h in (r.headers or t.headers)) else ""


def groups_of(t: T.Table, how: str) -> list[str]:
    if how == "row":
        return list(t.headers)
    return [" › ".join(x for x in (r.section, r.label) if x) for r in t.rows]


def _side(t: T.Table, cell: T.Cell | None, group: str, texts: dict, body: str, kind: str) -> dict:
    """한 군의 mean·SD·n."""
    if cell is None:
        return {"mean": None, "sd": None, "n": None, "n_from": "", "raw": "", "formula": "", "issues": ["이 군의 값이 표에 없습니다"]}
    own = " ".join(f"n={v}" for v in texts.values() if re.fullmatch(r"\s*\d{1,3}\s*", v)) if re.search(
        r"(?:^|\s)n(?:\s|$|\))", getattr(t, "stub", ""), re.I) else ""
    n, src, issues = pick_n([("군 이름", group), ("n 열", own), ("표 설명", f"{t.caption} {t.notes}"), ("본문", body)])
    sd, formula = to_sd(cell.disp, kind, n)
    return {"mean": cell.mean, "sd": sd, "n": n, "n_from": src, "raw": cell.raw, "formula": formula, "issues": issues}


def build(t: T.Table, outcome: str, terms: list[str], pairs: list[tuple[int, int]], body_n: str, body_stat: str,
          kind_override: str = "") -> list[dict]:
    """표 하나에서 지표 하나 × 군 짝마다 한 행."""
    how = orientation(t, terms)
    if not how or not pairs:
        return []
    kind, kfrom, kissue = dispersion([("표 설명", f"{t.caption} {t.notes} {' '.join(t.headers)}"), ("본문", body_stat)])
    if kind_override:
        kind, kfrom, kissue = kind_override, "직접 고름", []
    out = []
    groups = groups_of(t, how)
    if how == "row":
        hits = [(f"{r.section} › {r.label}" if r.section else r.label, r) for r in t.rows if matches(f"{r.section} {r.label}", terms)]
    else:
        hits = [(h, i) for i, h in enumerate(t.headers) if matches(h, terms)]
    for label, h in hits:
        for a, b in pairs:
            if how == "row":
                if h.headers and h.headers != t.headers:         # 이 행은 다른 머리글을 쓴다 → 군 번호가 다를 수 있다
                    out.append({"skip": f"표 {t.name} '{label}': 표 중간에서 머리글이 바뀝니다. 직접 입력하세요"})
                    break
                ca, cb = h.cells.get(a), h.cells.get(b)
                ta, tb = h.texts, h.texts
            else:
                ra, rb = t.rows[a], t.rows[b]
                ca, cb, ta, tb = ra.cells.get(h), rb.cells.get(h), ra.texts, rb.texts
            sa = _side(t, ca, groups[a], ta, body_n, kind)
            sb = _side(t, cb, groups[b], tb, body_n, kind)
            row = {"outcome": outcome, "label": label, "unit": unit_of(label if how == "row" else label), "treat": groups[a],
                   "control": groups[b], "kind": kind, "kind_from": kfrom, "page": t.page, "table": t.name,
                   "cells": [ca, cb], "a": sa, "b": sb}
            row["issues"] = list(dict.fromkeys(kissue + sa["issues"] + sb["issues"] + t.flags + sanity(row)))
            out.append(row)
    return out


def from_figure(outcome: str, fig, panel: int, items: list[dict], pair: tuple[int, int], names: tuple[str, str], body_n: str,
                body_stat: str, kind_override: str = "") -> dict:
    """그래프에서 읽은 막대 두 개 → build()와 같은 모양의 행. items: figure_auto의 mean·error·sure."""
    kind, kfrom, kissue = dispersion([("그림 설명", fig.caption), ("본문", body_stat)])
    if kind_override:
        kind, kfrom, kissue = kind_override, "직접 고름", []
    sides = []
    for i, name in zip(pair, names):
        it = items[i]
        n, src, issues = pick_n([("군 이름", name), ("그림 설명", fig.caption), ("본문", body_n)])
        err = _r4(it["error"])
        sd, formula = to_sd(err, kind, n) if err is not None else (None, "")
        issues = list(issues)
        if err is None:
            issues.append(f"{i + 1}번 막대의 오차 막대를 찾지 못했습니다")
        elif not it["sure"]:
            issues.append(f"{i + 1}번 막대: 자동으로 읽은 값이 확실하지 않습니다. 파란 선(평균)과 빨간 선(오차 끝)이 맞는지 보세요")
        sides.append({"mean": _r4(it["mean"]), "sd": sd, "n": n, "n_from": src, "raw": f"{_r4(it['mean'])} ± {err}", "formula": formula,
                      "issues": issues})
    row = {"outcome": outcome, "label": f"막대 {pair[0] + 1} vs {pair[1] + 1}", "unit": "", "treat": names[0], "control": names[1], "kind": kind,
           "kind_from": kfrom, "page": fig.page, "table": "", "where": f"Fig. {fig.name} 그래프 {panel + 1}(그래프에서 읽은 근삿값)",
           "cells": [], "a": sides[0], "b": sides[1]}
    row["issues"] = list(dict.fromkeys(kissue + sides[0]["issues"] + sides[1]["issues"] + sanity(row)))
    return row


def _r4(v):
    """그래프에서 읽은 값은 유효숫자 4자리까지만(그 아래는 그림에서 알 수 없다)."""
    return None if v is None else float(f"{v:.4g}")


def sanity(row: dict) -> list[str]:
    """숫자만 보고 알 수 있는 이상."""
    out = []
    a, b, kind = row["a"], row["b"], row["kind"]
    for side, name in ((a, "실험군"), (b, "대조군")):
        if side["sd"] is not None and side["mean"]:
            cv = side["sd"] / abs(side["mean"])
            if side["sd"] == 0:
                out.append(f"{name} SD가 0입니다")
            elif cv > 1:
                out.append(f"{name} SD가 평균보다 큽니다")
            elif kind == "SD" and cv < 0.015:
                out.append(f"{name} SD가 평균의 {cv:.1%}로 아주 작습니다. SEM이 아닌지 확인하세요")
    if a["sd"] and b["sd"] and a["mean"] is not None and b["mean"] is not None:
        s = math.sqrt((a["sd"] ** 2 + b["sd"] ** 2) / 2)
        if abs(a["mean"] - b["mean"]) / s > 8:
            out.append("두 군 차이가 SD의 8배가 넘습니다. SD/SEM이나 숫자를 확인하세요")
    if a["mean"] and b["mean"] and (a["mean"] * b["mean"] > 0) and not 0.02 < a["mean"] / b["mean"] < 50:
        out.append("두 군 평균이 50배 넘게 다릅니다")
    return out


# ---------------------------------------------------------------------------
# 연구 정보(주령·투여기간 숫자로)
# ---------------------------------------------------------------------------
_W = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
      "eleven": 11, "twelve": 12}


def _num_unit(text: str, per: dict) -> float | None:
    """'8 weeks old' → 단위 환산. 범위(6–8)나 값이 여럿이면 None(사람이 정한다)."""
    t = re.sub(r"\(약[^)]*\)", "", str(text or "").lower())
    if re.search(r"\d\s*(?:-|–|to|~)\s*\d", t) or ";" in t:
        return None
    m = re.findall(r"(\d+(?:\.\d+)?|" + "|".join(_W) + r")[\s-]*(" + "|".join(per) + r")", t)
    if len(m) != 1:
        return None
    v = _W.get(m[0][0]) or float(m[0][0])
    return round(v * per[m[0][1]], 2)


def age_weeks(text: str) -> float | None:
    return _num_unit(text, {"week": 1, "wk": 1, "month": 52 / 12, "day": 1 / 7})


def days(text: str) -> float | None:
    return _num_unit(text, {"week": 7, "wk": 7, "month": 30, "day": 1, "d\\b": 1})


def dose_of(group: str, study_dose: str) -> str:
    """군 이름에 용량이 있으면 그것, 논문 전체에 용량이 하나면 그것, 아니면 빈칸."""
    m = re.search(r"\d+(?:\.\d+)?\s*(?:mg|g|μg|ug|µg|mL|%)(?:\s*/\s*kg)?(?:\s*(?:bw)?\s*/\s*(?:day|d)\b)?", group, re.I)
    if m:
        return m.group(0).strip()
    return study_dose if study_dose and ";" not in study_dose and "," not in study_dose else ""


# ---------------------------------------------------------------------------
# 표(화면) · 내보내기
# ---------------------------------------------------------------------------
def ready(rec: dict) -> list[str]:
    """이 행을 분석에 쓰기에 빠진 것. 비어 있어야 '확인'할 수 있다."""
    out = []
    for c in NUMERIC:
        v = pd.to_numeric(rec.get(c), errors="coerce")
        if pd.isna(v):
            out.append(f"{c} 없음")
        elif c.startswith("SD") and v <= 0:
            out.append(f"{c} ≤ 0")
        elif c.startswith("N_") and (v < 2 or v != int(v)):
            out.append(f"{c}는 2 이상의 정수")
    for c in ("Study", "Outcome"):
        if not str(rec.get(c) or "").strip():
            out.append(f"{c} 없음")
    return out


def record(row: dict, study: dict) -> dict:
    a, b = row["a"], row["b"]
    return {"Study": study.get("study", ""), "Outcome": row["outcome"], "Unit": row["unit"],
            "dose": dose_of(row["treat"], study.get("dose", "")),
            "Mean_treat": a["mean"], "SD_treat": _r(a["sd"]), "N_treat": a["n"],
            "Mean_control": b["mean"], "SD_control": _r(b["sd"]), "N_control": b["n"],
            "Intervention": study.get("intervention", ""), "Intervention_day": study.get("days"),
            "Species": study.get("species", ""), "Gender": study.get("sex", ""), "Species_age_wk": study.get("age_wk"),
            "Route": study.get("route", "")}


def _r(v):
    return None if v is None else float(f"{v:.6g}")


def source_text(row: dict) -> str:
    a, b = row["a"], row["b"]
    f = "; ".join(x for x in (a["formula"], b["formula"]) if x)
    where = row.get("where") or f"Table {row['table']}"
    return (f"p.{row['page']} {where} · {row['label']} · {row['treat']} {a['raw']} vs {row['control']} {b['raw']}"
            f" · {row['kind'] or 'SD/SEM ?'}({row['kind_from'] or '-'}) · n({a['n_from'] or '-'})" + (f" · {f}" if f else ""))


def workbook(records: list[dict]) -> bytes:
    """확인한 행 → 지표마다 시트(extraction.py가 바로 읽는 형식). 근거는 Note_source 열."""
    bad = [r for r in records if ready(r)]
    if bad:
        raise ValueError(f"빠진 값이 있는 행 {len(bad)}개는 내보낼 수 없습니다.")
    df = pd.DataFrame(records)
    buf, used = io.BytesIO(), set()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, d in df.groupby("Outcome", sort=False):
            base = re.sub(r"[\[\]:*?/\\()_]", " ", str(name)).strip()[:22] or "outcome"
            sheet, i = f"데이터추출({base})", 2
            while sheet in used:
                sheet, i = f"데이터추출({base[:19]} {i})", i + 1
            used.add(sheet)
            d[COLUMNS + ["Note_source"]].to_excel(xw, sheet_name=sheet, index=False)
    return buf.getvalue()
