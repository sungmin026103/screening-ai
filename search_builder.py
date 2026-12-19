"""메타분석용 검색식 작성 + PRESS 2015 점검.

PRESS 2015(Peer Review of Electronic Search Strategies; McGowan et al., J Clin Epidemiol 2016;75:40-46)의
6개 요소로 검색식을 점검한다:
  1 연구 질문의 번역  2 Boolean·근접 연산자  3 주제어(MeSH·Emtree)  4 자유어  5 철자·구문  6 제한·필터

개념(PICO 블록)마다 주제어와 자유어를 받아 PubMed · Embase(Embase.com) · Scopus · Web of Science ·
Europe PMC · OpenAlex 문법으로 만든다. 같은 개념 안은 OR, 개념끼리는 AND.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

DBS = ("PubMed", "Embase", "Scopus", "Web of Science", "Europe PMC", "OpenAlex")
ROLES = ("P", "I", "C", "O", "S")             # S = 연구 설계(예: 동물실험)
OK, WARN, FAIL, INFO = "✅", "⚠️", "❌", "ℹ️"


@dataclass
class Concept:
    name: str
    role: str = "P"
    headings: list[str] = field(default_factory=list)     # MeSH(PubMed) / Emtree(Embase) 용어
    terms: list[str] = field(default_factory=list)        # 자유어(제목·초록·키워드)
    explode: bool = True


@dataclass
class Limits:
    year_from: int | None = None
    year_to: int | None = None
    english_only: bool = False
    exclude_human_only: bool = False      # '사람만 대상인 문헌 제외'(Animals/Humans 주제어) — 동물실험 SR용


def lines(text: str) -> list[str]:
    """한 줄 또는 세미콜론으로 구분한 입력 → 중복 없는 목록."""
    out = []
    for part in re.split(r"[\n;]+", text or ""):
        p = part.strip().strip(",")
        if p and p.lower() not in {x.lower() for x in out}:
            out.append(p)
    return out


def _phrase(t: str) -> bool:
    return bool(re.search(r"[\s\-/]", t.strip('"\'')))


def _bare(t: str) -> str:
    return t.strip().strip('"\'')


# ---------------------------------------------------------------------------
# 데이터베이스별 문법
# ---------------------------------------------------------------------------
def _pubmed_block(c: Concept) -> list[str]:
    tag = "[Mesh]" if c.explode else "[Mesh:NoExp]"
    out = [f'"{_bare(h)}"{tag}' for h in c.headings]
    out += [(f'"{_bare(t)}"' if _phrase(t) else _bare(t)) + "[tiab]" for t in c.terms]
    return out


def _embase_block(c: Concept) -> list[str]:
    tag = "/exp" if c.explode else "/de"
    out = [f"'{_bare(h).lower()}'{tag}" for h in c.headings]
    out += [(f"'{_bare(t)}'" if _phrase(t) else _bare(t)) + ":ti,ab,kw" for t in c.terms]
    return out


def _plain_terms(c: Concept) -> list[str]:
    return [f'"{_bare(t)}"' if _phrase(t) else _bare(t) for t in c.terms]


def _join_or(items: list[str]) -> str:
    return "(" + " OR ".join(items) + ")" if len(items) > 1 else (items[0] if items else "")


def build_query(concepts: list[Concept], db: str, limits: Limits | None = None, exclude: list[str] | None = None) -> str:
    limits = limits or Limits()
    cs = [c for c in concepts if c.terms or c.headings]
    if db == "PubMed":
        blocks = [_join_or(_pubmed_block(c)) for c in cs]
    elif db == "Embase":
        blocks = [_join_or(_embase_block(c)) for c in cs]
    elif db == "Scopus":
        blocks = [f"TITLE-ABS-KEY({' OR '.join(_plain_terms(c))})" for c in cs if c.terms]
    elif db == "Web of Science":
        blocks = [f"TS=({' OR '.join(_plain_terms(c))})" for c in cs if c.terms]
    elif db == "Europe PMC":
        blocks = [_join_or(_plain_terms(c) + [f'MESH:"{_bare(h)}"' for h in c.headings]) for c in cs]
    elif db == "OpenAlex":                      # 키워드 검색: 개념마다 대표 자유어 하나(절단 기호 없이)
        return " ".join(_bare(c.terms[0]).rstrip("*") for c in cs if c.terms)
    else:
        raise ValueError(db)
    q = " AND ".join(b for b in blocks if b)
    if exclude:
        ex = [f'"{_bare(t)}"' if _phrase(t) else _bare(t) for t in exclude]
        tag = {"PubMed": "[tiab]", "Embase": ":ti,ab,kw"}.get(db, "")
        if db in ("Scopus", "Web of Science"):
            q += f" AND NOT {'TITLE-ABS-KEY' if db == 'Scopus' else 'TS='}({' OR '.join(ex)})"
        else:
            q += " NOT " + _join_or([e + tag for e in ex])
    q += _limits(db, limits)
    return q


def _limits(db: str, lim: Limits) -> str:
    y0, y1 = lim.year_from, lim.year_to
    s = ""
    if db == "PubMed":
        if lim.exclude_human_only:
            s += ' NOT ("Humans"[Mesh] NOT "Animals"[Mesh])'
        if y0 or y1:
            s += f' AND ("{y0 or 1800}"[dp] : "{y1 or 3000}"[dp])'
        if lim.english_only:
            s += " AND english[la]"
    elif db == "Embase":
        if lim.exclude_human_only:
            s += " NOT ([humans]/lim NOT [animals]/lim)"
        if y0 or y1:
            s += f" AND [{y0 or 1800}-{y1 or 3000}]/py"
        if lim.english_only:
            s += " AND [english]/lim"
    elif db == "Scopus":
        if y0:
            s += f" AND PUBYEAR > {y0 - 1}"
        if y1:
            s += f" AND PUBYEAR < {y1 + 1}"
        if lim.english_only:
            s += " AND LANGUAGE(english)"
    elif db == "Web of Science":
        if y0 or y1:
            s += f" AND PY=({y0 or 1800}-{y1 or 3000})"
        if lim.english_only:
            s += " AND LA=(English)"
    elif db == "Europe PMC":
        if y0 or y1:
            s += f" AND (PUB_YEAR:[{y0 or 1800} TO {y1 or 3000}])"
        if lim.english_only:
            s += " AND LANG:eng"
    return s


def numbered_lines(concepts: list[Concept], limits: Limits | None = None, exclude: list[str] | None = None) -> str:
    """Ovid·Embase식 줄번호 검색 기록(PubMed 문법): 개념별 줄 → #n AND #m. 부록(검색 전략 보고)용."""
    out, nums = [], []
    for i, c in enumerate([c for c in concepts if c.terms or c.headings], start=1):
        out.append(f"#{i}  {_join_or(_pubmed_block(c))}   /* {c.role}: {c.name} */")
        nums.append(f"#{i}")
    n = len(nums) + 1
    out.append(f"#{n}  {' AND '.join(nums)}")
    core = build_query(concepts, "PubMed")
    tail = build_query(concepts, "PubMed", limits, exclude)[len(core):]
    if tail.strip():
        out.append(f"#{n + 1}  #{n}{tail}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 자유어 보강 제안(PRESS 4·5)
# ---------------------------------------------------------------------------
_UKUS = [("isation", "ization"), ("ise", "ize"), ("ised", "ized"), ("ising", "izing"), ("yse", "yze"),
         ("ysed", "yzed"), ("tre", "ter"), ("ogue", "og")]
_OUR_SKIP = {"four", "hour", "pour", "sour", "your", "tour", "our", "flour", "dour", "scour", "jour"}
_STEMS = {"haem": "hem", "anaem": "anem", "faec": "fec", "aetiol": "etiol", "paed": "ped", "oedem": "edem",
          "oestr": "estr", "foet": "fet", "coeliac": "celiac", "oesoph": "esoph", "leukaem": "leukem",
          "ischaem": "ischem", "glycaem": "glycem", "lipaem": "lipem", "anaesth": "anesth", "orthopaed": "orthoped",
          "caesar": "cesar", "diarrhoea": "diarrhea"}


def spelling_variants(term: str) -> list[str]:
    """영국·미국 철자 변이(US↔UK). 이미 '*'로 덮이는 경우는 제외."""
    t = _bare(term)
    low = t.lower()
    cands = set()
    for uk, us in _STEMS.items():
        if uk in low:
            cands.add(low.replace(uk, us))
    for w in re.findall(r"[a-z]+", low):
        for uk, us in _UKUS:
            if w.endswith(uk) and len(w) > len(uk) + 2:
                cands.add(low.replace(w, w[: -len(uk)] + us))
            elif w.endswith(us) and len(w) > len(us) + 2:
                cands.add(low.replace(w, w[: -len(us)] + uk))
        m = re.match(r"^(\w+?)our(s|ed|ing)?$", w)                      # tumour(s) → tumor(s)
        if m and w not in _OUR_SKIP and len(m.group(1)) > 1:
            cands.add(low.replace(w, m.group(1) + "or" + (m.group(2) or "")))
        m = re.match(r"^(\w+?[aimv])or(s|ed|ing)?$", w)                 # tumor, behavior, flavor
        if m and len(m.group(1)) > 2:
            cands.add(low.replace(w, m.group(1) + "our" + (m.group(2) or "")))
    cands.discard(low)
    star = t.rstrip("*").lower()
    return sorted(c for c in cands if not (t.endswith("*") and c.startswith(star)))


def truncation_hint(term: str) -> str | None:
    """복수형(-s)으로 끝나는 단어 하나짜리 자유어 → 절단 검색 제안(예: carotenoids → carotenoid*)."""
    t = _bare(term)
    if _phrase(t) or t.endswith("*") or len(t) < 5:
        return None
    if t.lower().endswith(("ies",)):
        return t[:-3] + "*"
    if t.lower().endswith("s") and not t.lower().endswith(("ss", "us", "is")):
        return t[:-1] + "*"
    return None


def mesh_lookup(term: str, transport=None, email: str = "") -> list[str]:
    """NCBI E-utilities(무료)로 MeSH 표목 후보 찾기. 네트워크가 없으면 빈 목록."""
    if transport is None:
        from feasibility.search_apis import _get as transport
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    try:
        ids = json.loads(transport(base + "esearch.fcgi", {"db": "mesh", "term": term, "retmode": "json",
                                                            "retmax": 8, "tool": "SRStudio", "email": email}))
        idl = ids.get("esearchresult", {}).get("idlist", [])
        if not idl:
            return []
        summ = json.loads(transport(base + "esummary.fcgi", {"db": "mesh", "id": ",".join(idl), "retmode": "json",
                                                             "tool": "SRStudio", "email": email}))
        res = summ.get("result", {})
        out = []
        for i in res.get("uids", []):
            names = res.get(i, {}).get("ds_meshterms") or []
            if names and names[0] not in out:
                out.append(names[0])
        return out
    except Exception:
        return []


# ---------------------------------------------------------------------------
# PRESS 2015 점검
# ---------------------------------------------------------------------------
def _split_top(q: str, op: str) -> list[str]:
    """괄호·따옴표 바깥의 연산자로 나누기."""
    parts, depth, quote, buf, i = [], 0, None, "", 0
    pat = f" {op} "
    while i < len(q):
        ch = q[i]
        if quote:
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if not quote and depth == 0 and q[i:i + len(pat)].upper() == pat:
            parts.append(buf)
            buf, i = "", i + len(pat)
            continue
        buf += ch
        i += 1
    parts.append(buf)
    return [p.strip() for p in parts if p.strip()]


def _mixed_ops(q: str) -> bool:
    """같은 괄호 깊이에서 AND와 OR가 괄호 없이 섞였는지(우선순위 오류)."""
    level: dict[int, set] = {}
    depth, quote = 0, None
    toks = re.split(r"(\(|\)|\"|\s+)", q)
    for t in toks:
        if not t:
            continue
        if quote:
            if t == '"':
                quote = None
            continue
        if t == '"':
            quote = '"'
        elif t == "(":
            depth += 1
        elif t == ")":
            level.pop(depth, None)
            depth -= 1
        elif t.upper() in ("AND", "OR"):
            level.setdefault(depth, set()).add(t.upper())
            if len(level[depth]) > 1:
                return True
    return False


def press_check(query: str, db: str = "PubMed", concepts: list[Concept] | None = None,
                limits: Limits | None = None, exclude: list[str] | None = None) -> list[dict]:
    """반환: [{element, status, message}] — PRESS 2015 6개 요소별 점검 결과."""
    q = query.strip()
    out: list[dict] = []

    def add(el, st, msg):
        out.append({"PRESS 요소": el, "판정": st, "내용": msg})

    E1, E2, E3, E4, E5, E6 = ("1 질문 번역", "2 Boolean·근접 연산자", "3 주제어", "4 자유어", "5 철자·구문",
                              "6 제한·필터")
    if not q:
        add(E1, FAIL, "검색식이 비어 있습니다.")
        return out

    # 1 질문 번역
    blocks = _split_top(re.sub(r"\s+NOT\s+.*$", "", q, flags=re.I), "AND")
    nb = len([b for b in blocks if not re.match(r'^\(?"\d{4}"\[dp\]|^PUBYEAR|^PY=|^LA=|^LANGUAGE|^english\[la\]|^\[',
                                               b, re.I)])
    if nb <= 1:
        add(E1, WARN, "AND로 묶인 개념이 1개뿐입니다. 대상(P)과 중재·노출(I/E)은 따로 블록을 만드세요.")
    elif nb > 4:
        add(E1, WARN, f"AND로 묶인 개념이 {nb}개입니다. 개념이 많을수록 놓치는 문헌이 늘어납니다(보통 2–4개).")
    else:
        add(E1, OK, f"개념 블록 {nb}개가 AND로 연결돼 있습니다.")
    if concepts and any(c.role == "O" for c in concepts if c.terms or c.headings):
        add(E1, INFO, "결과(O) 개념이 들어 있습니다. 초록에 결과 지표가 안 적힌 문헌을 놓칠 수 있어, "
                      "Cochrane Handbook은 보통 P·I(·S)만으로 검색하길 권합니다.")

    # 2 Boolean
    if q.count("(") != q.count(")"):
        add(E2, FAIL, f"괄호 짝이 맞지 않습니다(여는 괄호 {q.count('(')}개, 닫는 괄호 {q.count(')')}개).")
    elif _mixed_ops(q):
        add(E2, FAIL, "같은 괄호 안에서 AND와 OR가 섞였습니다. 동의어는 OR로 괄호에 묶고, 개념끼리만 AND로 연결하세요.")
    else:
        add(E2, OK, "괄호와 AND/OR 중첩이 올바릅니다.")
    if re.search(r"\s(and|or|not)\s", q):
        add(E2, WARN, "소문자 and/or/not이 있습니다. 데이터베이스에 따라 연산자로 인식되지 않으니 대문자로 쓰세요.")
    if re.search(r"\bNOT\b", q) and not (limits and limits.exclude_human_only and not exclude):
        add(E2, WARN, "NOT은 관련 문헌까지 빼기 쉽습니다(예: 사람과 동물을 함께 다룬 논문). 꼭 필요한지 확인하세요.")
    if db in ("Embase", "Scopus", "Web of Science") and not re.search(r"\b(NEAR|W|PRE|ADJ)/?\d", q, re.I):
        add(E2, INFO, "근접 연산자(Embase NEAR/n, Scopus W/n, WoS NEAR/n)를 쓰면 구 검색보다 표현 변이를 더 잡습니다.")

    # 3 주제어
    if db == "PubMed":
        has = bool(re.search(r"\[(Mesh|mh|majr)(:NoExp)?\]", q, re.I))
        add(E3, OK if has else FAIL, "MeSH 표목이 있습니다." if has else "MeSH 표목이 없습니다. 개념마다 MeSH를 추가하세요.")
    elif db == "Embase":
        has = bool(re.search(r"/(exp|de|mj)\b", q))
        add(E3, OK if has else FAIL, "Emtree 표목이 있습니다." if has else "Emtree 표목(/exp)이 없습니다.")
    else:
        add(E3, INFO, f"{db}에는 통제어휘 검색이 없거나 제한적입니다. 자유어를 더 넓게 넣으세요.")
    if concepts and db in ("PubMed", "Embase"):
        miss = [c.name for c in concepts if c.terms and not c.headings and c.role != "S"]
        if miss:
            add(E3, WARN, "주제어가 없는 개념: " + ", ".join(miss))
        noexp = [c.name for c in concepts if c.headings and not c.explode]
        if noexp:
            add(E3, INFO, "하위어 확장(explode)을 끈 개념: " + ", ".join(noexp) + " — 하위 개념 문헌이 빠지지 않는지 확인하세요.")

    # 4 자유어
    if db == "PubMed" and not re.search(r"\[(tiab|ti|tw|ab)\]", q, re.I):
        add(E4, FAIL, "자유어 필드 태그([tiab])가 없습니다. 아직 색인되지 않은 최신 문헌을 놓칩니다.")
    if concepts:
        thin = [c.name for c in concepts if (c.terms or c.headings) and len(c.terms) < 2]
        if thin:
            add(E4, WARN, "자유어가 2개 미만인 개념: " + ", ".join(thin) + " — 동의어·약어·상품명·학명을 더하세요.")
        sugg = {}
        for c in concepts:
            have = {_bare(t).lower() for t in c.terms}
            for t in c.terms:
                v = [x for x in spelling_variants(t) if x not in have]
                if v:
                    sugg[t] = v
        if sugg:
            add(E4, WARN, "철자 변이(영국·미국)가 빠졌습니다: " +
                "; ".join(f"{k} → {', '.join(v)}" for k, v in list(sugg.items())[:6]))
        tr = {t: truncation_hint(t) for c in concepts for t in c.terms}
        tr = {k: v for k, v in tr.items() if v}
        if tr:
            add(E4, INFO, "절단 검색(*) 후보: " + "; ".join(f"{k} → {v}" for k, v in list(tr.items())[:6]))
    if not any(r["PRESS 요소"] == E4 and r["판정"] in (FAIL, WARN) for r in out):
        add(E4, OK, "자유어가 개념마다 충분히 들어 있습니다.")

    # 5 철자·구문
    issues = []
    if q.count('"') % 2:
        issues.append("따옴표 짝이 맞지 않음")
    if re.search(r"\(\s*\)|\"\"|''", q):
        issues.append("빈 괄호 또는 빈 따옴표")
    if re.search(r"(AND|OR|NOT)\s*\)|\(\s*(AND|OR)|^\s*(AND|OR)|(AND|OR|NOT)\s*$", q):
        issues.append("연산자 앞뒤에 검색어가 없음")
    if re.search(r"\b(OR|AND)\s+\1\b", q):
        issues.append("연산자 중복")
    words = [w.lower() for w in re.findall(r'("[^"]+"|[\w\-\*]+)\[tiab\]', q)]
    dup = sorted({w for w in words if words.count(w) > 1})
    if dup:
        issues.append("같은 자유어 반복: " + ", ".join(dup[:5]))
    if db == "PubMed" and re.search(r"\b\w{1,3}\*", q):
        issues.append("너무 짧은 절단(예: rat*은 rate·ratio까지 검색)")
    add(E5, WARN if issues else OK, "; ".join(issues) if issues else "철자·구문 오류를 찾지 못했습니다(오탈자는 직접 확인).")

    # 6 제한·필터
    lim = limits or Limits()
    notes = []
    if lim.english_only or re.search(r"english\[la\]|LANGUAGE\(|LA=|\[english\]/lim|LANG:", q, re.I):
        notes.append("언어 제한은 출판·언어 비뚤림을 만들 수 있습니다. 근거를 Methods에 적으세요")
    if lim.year_from or re.search(r"\[dp\]|PUBYEAR|PY=|/py|PUB_YEAR", q):
        notes.append("연도 제한의 근거(예: 측정법 도입 시점)를 적으세요")
    if lim.exclude_human_only:
        notes.append("'사람만 대상 제외'는 Animals/Humans 주제어에 기대므로 색인 전 최신 문헌에는 적용되지 않습니다. "
                     "동물실험 SR이라면 검증된 SYRCLE 동물 필터(Hooijmans 2010; de Vries 2011)를 쓰는 편이 안전합니다")
    add(E6, WARN if notes else OK, "; ".join(notes) if notes else "제한·필터가 없습니다(민감도 우선).")
    return out
