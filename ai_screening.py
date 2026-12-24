"""AI O/X 판정 (로컬 Ollama LLM, 무료). 화면은 ai_screen_page.py.

LLM에게 "포함이냐 제외냐"를 바로 묻지 않는다. 기준(대상·중재·배제기준)별로 답과 원문 인용을 받고, 판정은 코드가 정한다.
- X: 대상이나 중재가 맞지 않거나 배제기준에 해당하고, 그 근거 문장이 제목·초록에 실제로 있고, 다시 물어도 같은 답일 때만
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

PROMPT_VERSION = "2026-12-e"
STATE_KEY = "ai_screen"
SAVE_EVERY = 10
MAX_FAILS = 5
SYSTEM = "You are a careful systematic-review screener. Judge only from the given title and abstract."
CRITERIA = {"population": "대상(P) 불일치", "intervention": "중재(I) 불일치"}


def exclusion_items(text: str) -> list[str]:
    return [x for x in (ln.strip(" -•\t") for ln in str(text or "").splitlines()) if x]


ANSWER = {"type": "string", "enum": ["yes", "no", "unclear"]}


def _schema(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props)}


def _screen_schema(n_excl: int) -> dict:
    # 순서가 중요하다: 원문을 먼저 베끼고(quote) 그다음 맞는지 답하게 한다
    text = {"type": "string"}
    return _schema({"population": _schema({"quote": text, "studied": text, "answer": ANSWER}),
                    "intervention": _schema({"quote": text, "studied": text, "answer": ANSWER}),
                    "exclusions": {"type": "array", "minItems": n_excl, "maxItems": n_excl,
                                   "items": _schema({"number": {"type": "integer"}, "quote": text, "applies": ANSWER})}})


CONFIRM_SCHEMA = _schema({"quote": {"type": "string"}, "studied": {"type": "string"}, "why_it_could_match": {"type": "string"}, "answer": ANSWER})


def build_prompt(title: str, abstract: str, pico: dict, exclusions: list[str]) -> str:
    ex = "\n".join(f"{i}. {e}" for i, e in enumerate(exclusions, 1)) or "(none)"
    return (
        # 문헌을 앞에 둔다. 뒤에 두면(2026-12-d) 적격 문헌 12편 중 3편을 잘못 제외했다(tools/bench_ai_screening.py 세트 A)
        f"TITLE: {title}\nABSTRACT: {abstract}\n\n"
        "Compare this record with a systematic review.\n"
        f"POPULATION wanted: {pico.get('population', '')}\n"
        f"INTERVENTION wanted: {pico.get('intervention', '')}\n"
        f"EXCLUSION criteria:\n{ex}\n\n"
        "Fill in the JSON in this order.\n"
        "population.quote: copy the exact words of the TITLE or ABSTRACT that say who or what was studied and under which "
        "condition. Never leave it empty and never copy the wanted criteria.\n"
        "population.studied: the studied population in a few words.\n"
        "population.answer: 'yes' if it is, or is a specific example of, the wanted population; 'no' if it is a different "
        "one or the required condition is absent; 'unclear' if the text does not tell.\n"
        "intervention.quote: copy the exact words that say what was given, applied or examined. Never leave it empty.\n"
        "intervention.studied: what was given, or 'none'.\n"
        "intervention.answer: same rule for the wanted intervention; 'no' if none was given or it is a different kind.\n"
        "exclusions: one entry per exclusion criterion, in order. quote: the exact words that show what kind of study or "
        "treatment this is with regard to that criterion. applies: 'yes' only if the criterion clearly describes this "
        "record, otherwise 'no'."
    )


def confirm_prompt(title: str, abstract: str, claim: str) -> str:
    return (
        f"TITLE: {title}\nABSTRACT: {abstract}\n\n{claim}\n"
        "quote: copy the exact words of the TITLE or ABSTRACT that best show this. Never leave it empty.\n"
        "studied: say what the record actually reports about this in a few words.\n"
        "why_it_could_match: give the best argument that the answer is yes; synonyms and specific examples count.\n"
        "answer: 'yes', 'no' or 'unclear'. Say 'no' only if the argument clearly fails."
    )


def find_quote(quote: str, source: str) -> str:
    """원문에 있는 문장 조각을 돌려준다. 띄어쓰기·대소문자·문장부호 차이와 아주 작은 오탈자만 봐준다."""
    from rapidfuzz import fuzz
    q = str(quote or "").strip().strip("\"'“”. ")
    if len(q) < 4:
        return ""
    if normalize(q) in normalize(source):
        return q
    if len(q) < 15:
        return ""
    m = fuzz.partial_ratio_alignment(q.lower(), source.lower(), score_cutoff=92)
    return source[m.dest_start:m.dest_end].strip() if m else ""


def decide(raw: dict, source: str, exclusions: list[str]) -> dict:
    """LLM 답 → 판정. 근거 인용이 원문에 없으면 제외하지 않는다."""
    def part(name):
        v = raw.get(name)
        return v if isinstance(v, dict) else {}

    ans = {n: str(part(n).get("answer", "")).strip().lower() for n in CRITERIA}
    unproven = ""
    for name, label in CRITERIA.items():
        if ans[name] == "no":
            ev = find_quote(part(name).get("quote"), source)
            if ev:
                return {"decision": "X", "criterion": label, "reason": str(part(name).get("studied") or "")[:200],
                        "evidence": ev, "_check": name}
            unproven = unproven or name
    rows = raw.get("exclusions")
    for num, (text, v) in enumerate(zip(exclusions, rows if isinstance(rows, list) else []), 1):
        if isinstance(v, dict) and str(v.get("applies", "")).strip().lower() == "yes":
            ev = find_quote(v.get("quote"), source)
            if ev:
                return {"decision": "X", "criterion": f"배제기준 {num}", "reason": text[:200], "evidence": ev, "_check": num}
            # 근거를 못 댄 배제기준은 무시한다: P·I가 맞으면 O로 남아 사람이 읽는다
    if not unproven and all(a == "yes" for a in ans.values()):
        return {"decision": "O", "criterion": "", "reason": str(part("intervention").get("studied") or "")[:200],
                "evidence": find_quote(part("intervention").get("quote"), source)
                or find_quote(part("population").get("quote"), source)}
    if unproven:                                    # 근거 문장을 못 찾은 '불일치' → judge()가 근거를 다시 묻는다
        return {"decision": "?", "criterion": "", "reason": f"{CRITERIA[unproven]} 가능성(근거 문장을 확인하지 못함)",
                "evidence": "", "_check": unproven}
    return {"decision": "?", "criterion": "", "reason": "제목·초록만으로 판단하기 어려움", "evidence": ""}


# 글의 종류(리뷰·계획서)는 주제와 상관없이 같은 말로 드러나므로 AI 대신 규칙으로 찾는다: (배제기준의 말, 제목, 초록)
PUBTYPES = [
    (r"review|meta-?\s?analy|리뷰|고찰|종설|메타\s?분석",
     r"\b(?:systematic|narrative|scoping|literature|umbrella|critical|mini|comprehensive|integrative)[\s-]*(?:literature\s)?review\b|:\s*an?\s(?:\w+\s){0,2}review\b"
     r"|\ba review of\b|\bmeta-?analysis\b",
     r"\b(?:this|the present|our|the current)\s(?:\w+\s){0,2}(?:review|meta-analysis)\b|\bwe\s(?:\w+\s)?review\b"
     r"|\bwe\s(?:performed|conducted|undertook)\sa\s(?:\w+\s){0,3}(?:review|meta-analysis)\b"),
    (r"protocol|프로토콜|계획서", r"\b(?:study|trial|review)?\s?protocol\b(?!\s+(?:for|of)\s+(?:extract|isolat|prepar))",
     r"\b(?:this|study|trial)\sprotocol\b"),
]


def publication_type(title: str, abstract: str, exclusions: list[str]) -> dict | None:
    """리뷰·계획서를 배제하기로 했고, 제목이나 초록이 스스로 그렇다고 밝히면 X(근거 문구 포함)."""
    for num, ex in enumerate(exclusions, 1):
        for crit, in_title, in_abstract in PUBTYPES:
            if not re.search(crit, ex, re.I):
                continue
            m = re.search(in_title, title, re.I) or re.search(in_abstract, abstract, re.I)
            if m:
                src = title if re.search(in_title, title, re.I) else abstract
                return {"decision": "X", "criterion": f"배제기준 {num}", "reason": ex[:200],
                        "evidence": src[max(0, m.start() - 40):m.end() + 40].strip()}
    return None


def judge(title, abstract, pico: dict, exclusions: list[str], model: str, ask=None) -> dict | None:
    """한 편 판정. 제외(X)는 반대쪽에서 한 번 더 물어 같은 답일 때만 확정한다.
    LLM이 응답하지 않으면 None(저장하지 않고 다음에 다시)."""
    title, abstract = _s(title), _s(abstract)
    if len(abstract) < 40:
        return publication_type(title, "", exclusions) or {"decision": "?", "criterion": "", "reason": "초록 없음", "evidence": ""}
    kind = publication_type(title, abstract, exclusions)
    if kind:
        return kind
    ask = ask or LL.ollama_judge
    raw = ask(build_prompt(title, abstract, pico, exclusions), model, system=SYSTEM, timeout=300,
              fmt=_screen_schema(len(exclusions)))
    if raw is None:
        return None
    source = f"{title}\n{abstract}"
    d = decide(raw, source, exclusions)
    check = d.pop("_check", None)
    if check is None:
        return d
    if isinstance(check, int):
        claim, keep = f"QUESTION: Does this exclusion criterion apply to the record? Criterion: {exclusions[check - 1]}", "yes"
        claim += "\n(yes = it applies, no = it does not apply)"
    else:
        claim, keep = (f"QUESTION: Does the {check} of this record match, or is it a specific example of, what a review wants? "
                       f"Wanted {check}: {pico.get(check, '')}"), "no"
    again = ask(confirm_prompt(title, abstract, claim), model, system=SYSTEM, timeout=300, fmt=CONFIRM_SCHEMA)
    if again is None:
        return None
    agree = str(again.get("answer", "")).strip().lower() == keep
    if d["decision"] == "?":
        ev = find_quote(again.get("quote"), source) if agree else ""
        return {"decision": "X", "criterion": CRITERIA[check], "reason": str(again.get("studied") or "")[:200],
                "evidence": ev} if ev else d
    if agree:
        return d
    return {"decision": "?", "criterion": "", "reason": f"두 번 물었을 때 답이 달랐음: {d['criterion']} ({d['reason']})"[:200],
            "evidence": d["evidence"]}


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


def match_labels(records: pd.DataFrame, titles, labels) -> dict[int, str]:
    """사람이 이미 판정한 표(제목, O/X)를 프로젝트 문헌과 제목으로 맞춘다 → {행 위치: 'O'|'X'}. 서로 다르게 적힌 제목은 뺀다."""
    yes, no = {"o", "1", "1.0", "include", "included", "포함", "y", "yes"}, {"x", "0", "0.0", "exclude", "excluded", "제외", "배제", "n", "no"}
    lab: dict[str, set] = {}
    for t, v in zip(titles, labels):
        v = _s(v).lower()
        if _s(t) and (v in yes or v in no):
            lab.setdefault(normalize(_s(t)), set()).add("O" if v in yes else "X")
    return {i: next(iter(lab[k])) for i, k in enumerate(normalize(_s(t)) for t in records["title"]) if len(lab.get(k, ())) == 1}


def pick_for_test(labels: dict[int, str], n: int, seed: int = 42) -> list[int]:
    """적격은 있는 대로(최대 n/2), 나머지는 부적격에서 무작위."""
    o = pd.Series([i for i, v in labels.items() if v == "O"], dtype=object)
    x = pd.Series([i for i, v in labels.items() if v == "X"], dtype=object)
    a = o.sample(min(len(o), n // 2), random_state=seed) if len(o) else o
    b = x.sample(min(len(x), n - len(a)), random_state=seed) if len(x) else x
    return sorted([*a, *b])


def compare(records: pd.DataFrame, labels: dict[int, str], rows: list[int], state: dict) -> dict:
    """사람 판정과 AI 판정(사람이 고치기 전) 비교. ?는 사람이 다시 읽으므로 놓친 것이 아니다."""
    from scipy.stats import beta
    keys, dec = record_keys(records), state["decisions"]
    out = {f"{h}{a}": 0 for h in "OX" for a in "OX?"}
    missed = []
    for i in rows:
        d = dec.get(keys[i])
        if d:
            out[labels[i] + d["decision"]] += 1
            if labels[i] == "O" and d["decision"] == "X":
                missed.append(keys[i])
    n, k = sum(out["O" + a] for a in "OX?"), out["OO"] + out["O?"]
    x = sum(out["X" + a] for a in "OX?")
    out.update(n_o=n, n_x=x, recall=k / n if n else None, recall_low=float(beta.ppf(0.05, k, n - k + 1)) if n and k else 0.0,
               saved=out["XX"] / x if x else None, missed=missed)
    return out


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
