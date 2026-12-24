"""AI O/X 판정 (로컬 Ollama LLM, 무료). 화면은 ai_screen_page.py.

LLM에게 "포함이냐 제외냐"를 바로 묻지 않는다. 기준(대상·중재·배제기준)별로 답과 원문 인용을 받고, 판정은 코드가 정한다.
- X: 대상이나 중재가 맞지 않거나 배제기준에 해당하고, 그 근거 문장이 제목·초록에 글자 그대로 있을 때만
- O: 대상과 중재가 모두 맞고 배제기준에 걸리지 않을 때
- ?: 나머지 전부(초록 없음·애매함·인용이 원문에 없음) → 사람이 확인
대조군·결과지표가 초록에 안 보이는 것은 제외 사유로 쓰지 않는다(초록에 안 적는 논문이 많아 적격 문헌을 놓친다).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.request

import pandas as pd

from feasibility import llm_local as LL
from ma_core import normalize

PROMPT_VERSION = "2026-12-a"
STATE_KEY = "ai_screen"
SAVE_EVERY = 10
MAX_FAILS = 5
SYSTEM = "You are a careful systematic-review screener. Judge only from the given title and abstract."
CRITERIA = {"population": "대상(P) 불일치", "intervention": "중재(I) 불일치"}


def exclusion_items(text: str) -> list[str]:
    return [x for x in (ln.strip(" -•\t") for ln in str(text or "").splitlines()) if x]


def build_prompt(title: str, abstract: str, pico: dict, exclusions: list[str]) -> str:
    ex = "\n".join(f"{i}. {e}" for i, e in enumerate(exclusions, 1)) or "(none)"
    return (
        "Check this record against each criterion of a systematic review.\n"
        f"POPULATION wanted: {pico.get('population', '')}\n"
        f"INTERVENTION wanted: {pico.get('intervention', '')}\n"
        f"EXCLUSION criteria:\n{ex}\n\n"
        f"TITLE: {title}\nABSTRACT: {abstract}\n\n"
        "Reply with this JSON only:\n"
        '{"population": {"studied": "what was studied", "answer": "yes|no|unclear", "quote": ""}, '
        '"intervention": {"studied": "what was given", "answer": "yes|no|unclear", "quote": ""}, '
        '"exclusion": {"number": 0, "quote": ""}}\n'
        "Rules: answer 'yes' if it matches or is a specific example of what is wanted; 'no' only if the record clearly "
        "studies something else; otherwise 'unclear'. 'quote' is a short exact copy of words from the title or abstract "
        "that shows it. exclusion.number is the number of the exclusion criterion that clearly applies, or 0."
    )


def decide(raw: dict, source: str, exclusions: list[str]) -> dict:
    """LLM 답 → 판정. 근거 인용이 원문에 없으면 제외하지 않는다."""
    src = normalize(source)

    def part(name):
        v = raw.get(name)
        return v if isinstance(v, dict) else {}

    def quoted(v):
        q = str(v.get("quote") or "").strip()
        return q if len(q) >= 4 and normalize(q) in src else ""

    ans = {n: str(part(n).get("answer", "")).strip().lower() for n in CRITERIA}
    unproven = ""
    for name, label in CRITERIA.items():
        if ans[name] == "no":
            if quoted(part(name)):
                return {"decision": "X", "criterion": label, "reason": str(part(name).get("studied") or "")[:200],
                        "evidence": quoted(part(name))}
            unproven = f"{label} 가능성(근거 문장을 확인하지 못함)"
    try:
        num = int(part("exclusion").get("number") or 0)
    except (TypeError, ValueError):
        num = 0
    if 1 <= num <= len(exclusions):
        if quoted(part("exclusion")):
            return {"decision": "X", "criterion": f"배제기준 {num}", "reason": exclusions[num - 1][:200],
                    "evidence": quoted(part("exclusion"))}
        unproven = unproven or f"배제기준 {num} 가능성(근거 문장을 확인하지 못함)"
    if not unproven and all(a == "yes" for a in ans.values()):
        return {"decision": "O", "criterion": "", "reason": str(part("intervention").get("studied") or "")[:200],
                "evidence": quoted(part("intervention")) or quoted(part("population"))}
    return {"decision": "?", "criterion": "", "reason": unproven or "제목·초록만으로 판단하기 어려움", "evidence": ""}


def judge(title, abstract, pico: dict, exclusions: list[str], model: str, ask=None) -> dict | None:
    """한 편 판정. LLM이 응답하지 않으면 None(저장하지 않고 다음에 다시)."""
    title, abstract = _s(title), _s(abstract)
    if len(abstract) < 40:
        return {"decision": "?", "criterion": "", "reason": "초록 없음", "evidence": ""}
    ask = ask or LL.ollama_judge
    raw = ask(build_prompt(title, abstract, pico, exclusions), model, system=SYSTEM, timeout=300)
    return None if raw is None else decide(raw, f"{title}\n{abstract}", exclusions)


def _s(v) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip()


def record_keys(records: pd.DataFrame) -> list[str]:
    """문헌 고유 키(제목+연도+DOI). 문헌을 다시 가져와도 이미 판정한 문헌은 그대로 이어진다."""
    get = lambda c: records[c] if c in records.columns else pd.Series([""] * len(records), index=records.index)  # noqa: E731
    seen, out = {}, []
    for t, y, d in zip(get("title"), get("year"), get("doi")):
        k = hashlib.sha1("|".join((normalize(_s(t)), _s(y), _s(d).lower())).encode()).hexdigest()[:16]
        seen[k] = seen.get(k, 0) + 1
        out.append(k if seen[k] == 1 else f"{k}-{seen[k]}")
    return out


def fingerprint(pico: dict, model: str) -> str:
    """기준이나 모델이 바뀌면 이전 판정과 섞지 않는다."""
    keep = {k: _s(pico.get(k)) for k in ("population", "intervention", "exclusion_criteria")}
    return hashlib.sha1(json.dumps([PROMPT_VERSION, model, keep], ensure_ascii=False).encode()).hexdigest()[:12]


def priority_order(records: pd.DataFrame, pico: dict) -> list[int]:
    """PICO와 비슷한 문헌부터(중간에 멈춰도 중요한 문헌은 먼저 판정돼 있게). 비교가 안 되면 원래 순서."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = [f"{_s(t)} {_s(a)}" for t, a in zip(records.get("title", []), records.get("abstract", []))]
    query = f"{_s(pico.get('population'))} {_s(pico.get('intervention'))} {_s(pico.get('outcome'))}"
    try:
        m = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(docs + [query])
        score = (m[:-1] @ m[-1].T).toarray().ravel()
    except ValueError:
        return list(range(len(docs)))
    return sorted(range(len(docs)), key=lambda i: (-score[i], i))


def run(records: pd.DataFrame, pico: dict, model: str, state: dict | None, ctx=None, save=None, ask=None,
        limit: int | None = None) -> dict:
    """아직 판정하지 않은 문헌을 판정한다. SAVE_EVERY편마다 저장해 중단해도 이어서 할 수 있다."""
    fp = fingerprint(pico, model)
    if not state or state.get("fingerprint") != fp:
        state = {"fingerprint": fp, "model": model, "decisions": {}, "check": []}
    keys, done = record_keys(records), state["decisions"]
    todo = [i for i in priority_order(records, pico) if keys[i] not in done][:limit]
    excl, fails, t0 = exclusion_items(pico.get("exclusion_criteria")), 0, time.time()
    titles, abstracts = list(records["title"]), list(records.get("abstract", [""] * len(records)))
    try:
        for n, i in enumerate(todo, 1):
            if ctx is not None:
                ctx.check()
                left = (time.time() - t0) / (n - 1) * (len(todo) - n + 1) if n > 1 else 0
                ctx.set((n - 1) / len(todo), f"{n:,}/{len(todo):,}편" + (f" · 약 {eta(left)} 남음" if n > 3 else ""))
            res = judge(titles[i], abstracts[i], pico, excl, model, ask)
            if res is None:
                fails += 1
                if fails >= MAX_FAILS:
                    raise RuntimeError("Ollama가 응답하지 않습니다. Ollama가 켜져 있는지 확인한 뒤 '이어서 판정'을 누르세요. "
                                       "지금까지의 판정은 저장했습니다.")
                continue
            fails = 0
            done[keys[i]] = res
            if save is not None and n % SAVE_EVERY == 0:
                save(state)
    finally:
        if save is not None:
            save(state)
    return state


def eta(sec: float) -> str:
    m = int(sec // 60)
    return f"{m // 60}시간 {m % 60}분" if m >= 60 else f"{max(m, 1)}분"


def final(d: dict) -> str:
    """사람이 고친 판정이 있으면 그것, 없으면 AI 판정."""
    return d.get("human") or d["decision"]


def table(records: pd.DataFrame, state: dict) -> pd.DataFrame:
    dec = (state or {}).get("decisions", {})
    rows = []
    for k, (_, r) in zip(record_keys(records), records.iterrows()):
        d = dec.get(k)
        rows.append({"_key": k, "최종 판정": final(d) if d else "", "AI 판정": d["decision"] if d else "",
                     "사람 확인": (d or {}).get("human", ""), "제외 기준": d["criterion"] if d else "",
                     "이유": d["reason"] if d else "", "근거 문장": d["evidence"] if d else "",
                     "연도": _s(r.get("year")), "제목": _s(r.get("title")), "초록": _s(r.get("abstract"))})
    return pd.DataFrame(rows)


def counts(records: pd.DataFrame, state: dict | None) -> dict:
    """PRISMA·Methods·요약이 같이 쓰는 수."""
    dec = (state or {}).get("decisions", {})
    cur = [dec[k] for k in record_keys(records) if k in dec] if len(records) else []
    fin = [final(d) for d in cur]
    return {"total": len(records), "judged": len(cur), "O": fin.count("O"), "X": fin.count("X"), "?": fin.count("?"),
            "X_ai": sum(d["decision"] == "X" and final(d) == "X" for d in cur),
            "X_human": sum(d["decision"] != "X" and final(d) == "X" for d in cur)}


def make_check(state: dict, n: int = 100, seed: int = 42) -> None:
    """AI가 X로 판정한 문헌에서 무작위 n편(누락 확인용). 같은 판정이면 항상 같은 표본."""
    pool = sorted(k for k, d in state["decisions"].items() if d["decision"] == "X")
    state["check"] = list(pd.Series(pool, dtype=object).sample(min(n, len(pool)), random_state=seed)) if pool else []


def check_stats(state: dict) -> dict:
    """무작위 표본에서 사람이 확인한 결과 → X 중 적격 문헌 비율의 95% 단측 상한(Clopper–Pearson)."""
    from scipy.stats import beta
    dec = state["decisions"]
    seen = [dec[k] for k in state.get("check", []) if k in dec and dec[k].get("human") in ("O", "X")]
    n, miss = len(seen), sum(d["human"] == "O" for d in seen)
    pool = sum(d["decision"] == "X" for d in dec.values())
    upper = 1.0 if n == 0 or miss == n else float(beta.ppf(0.95, miss + 1, n - miss))
    return {"sample": len(state.get("check", [])), "checked": n, "missed": miss, "pool": pool, "upper": upper,
            "complete": n > 0 and n == len(state.get("check", []))}


def pull_model(model: str, ctx=None) -> str:
    """Ollama에 모델을 내려받게 한다(처음 한 번)."""
    req = urllib.request.Request(LL.ollama_url() + "/api/pull", data=json.dumps({"model": model}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            msg = json.loads(line or b"{}")
            if msg.get("error"):
                raise RuntimeError(msg["error"])
            if ctx is not None:
                ctx.check()
                if msg.get("total"):
                    ctx.set(msg.get("completed", 0) / msg["total"], re.sub(r"[0-9a-f]{12,}", "", msg.get("status", "")))
    return model
