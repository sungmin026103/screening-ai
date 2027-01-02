"""검색식을 실제로 돌려 확인한다(NCBI E-utilities · Europe PMC, 무료): 건수, 없는 구·주제어, 꼭 나와야 할 논문의 재현율, MeSH 동의어.

재현율 = 검색식이 찾은 기준 논문 / PubMed에 있는 기준 논문(relative recall; Sampson 2006, Lagisz 2025).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter

import search_builder as S

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_last = [0.0]
# 거의 모든 논문에 붙는 주제어(체크 태그)는 제안하지 않는다
CHECK_TAGS = {"animals", "humans", "male", "female", "rats", "mice", "rats, sprague-dawley", "rats, wistar", "mice, inbred c57bl", "adult",
              "middle aged", "aged", "young adult", "adolescent", "child", "disease models, animal", "time factors", "treatment outcome"}


def signature(search: dict) -> str:
    """검색어·제한이 바뀌었는지 보는 표지. 저장한 건수가 지금 검색식의 것인지 확인하는 데 쓴다."""
    cs, lim, exclude, _v = S.from_state(search)
    return hashlib.sha1(json.dumps([S.build_query(cs, "PubMed", lim, exclude, v) for v in S.VERSIONS]).encode()).hexdigest()[:12]


def post(url: str, params: dict) -> bytes:
    """NCBI는 POST(검색식이 길면 주소 길이 제한을 넘는다), 초당 3회까지. Europe PMC는 짧으면 GET, 길면 searchPOST."""
    data = urllib.parse.urlencode(params).encode()
    if url == EPMC:
        url, data = (f"{url}?{data.decode()}", None) if len(data) < 6000 else (url + "POST", data)
    for i in range(3):
        wait = _last[0] + 0.36 - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "SRStudio/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or i == 2:
                raise
            time.sleep(1.5 * (i + 1))
    raise OSError("no reply")


def _esearch(term: str, retmax: int = 0, transport=post) -> dict:
    d = json.loads(transport(EUTILS + "esearch.fcgi", {"db": "pubmed", "term": term, "retmode": "json", "retmax": retmax, "tool": "SRStudio"}))
    r = d.get("esearchresult", {})
    if "count" not in r:
        raise OSError(r.get("ERROR") or d.get("error") or "PubMed 오류")
    return r


def pubmed(term: str, transport=post) -> dict:
    """{"count", "missing": PubMed에 없는 구·주제어}. 없는 구는 조용히 무시되므로 반드시 고쳐야 한다."""
    r = _esearch(term, transport=transport)
    return {"count": int(r["count"]), "missing": (r.get("warninglist") or {}).get("quotedphrasesnotfound") or []}


def epmc_count(query: str, transport=post) -> int:
    d = json.loads(transport(EPMC, {"query": query, "format": "json", "pageSize": 1, "resultType": "idlist"}))
    if "hitCount" not in d:
        raise OSError(str(d.get("errMsg") or "Europe PMC 오류"))
    return int(d["hitCount"])


def entry_terms(heading: str, transport=post) -> list[str]:
    """MeSH 표목의 공식 동의어 중 자유어로 쓸 만한 것(도치형 'Atrophy, Muscular' 제외, 단·복수는 절단으로 합침)."""
    d = json.loads(transport(EUTILS + "esearch.fcgi", {"db": "mesh", "term": f'"{heading}"[MeSH Terms]', "retmode": "json", "retmax": 5,
                                                       "tool": "SRStudio"}))
    ids = d.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    res = json.loads(transport(EUTILS + "esummary.fcgi", {"db": "mesh", "id": ",".join(ids), "retmode": "json", "tool": "SRStudio"}))["result"]
    names = next((res[i]["ds_meshterms"] for i in res.get("uids", [])
                  if (res[i].get("ds_meshterms") or [""])[0].lower() == heading.strip().lower()), [])
    seen: dict[str, str] = {}
    for n in names:
        n = n.strip()
        if "," in n or len(n) < 3:
            continue
        low = n if n.isupper() else n.lower()
        stem = low[:-1] if low.endswith("s") and not low.endswith(("ss", "us", "is")) and len(low) > 5 else low
        if stem in seen:                                              # 단·복수가 다 있으면 절단 하나로
            seen[stem] = stem + "*"
        else:
            seen[stem] = low
    return list(seen.values())


def resolve(text: str, transport=post) -> tuple[list[dict], list[str]]:
    """PMID·DOI 목록 → ([{pmid, title}], PubMed에서 못 찾은 것)."""
    pmids, lost = [], []
    for tok in re.split(r"[\s,;]+", text or ""):
        tok = re.sub(r"^(https?://(dx\.)?doi\.org/|https?://pubmed\.ncbi\.nlm\.nih\.gov/|doi:|pmid:?)", "", tok.strip(), flags=re.I).strip("/.")
        if not tok:
            continue
        if re.fullmatch(r"\d{4,9}", tok):
            pmids.append(tok)
        elif tok.startswith("10."):
            ids = _esearch(f'"{tok}"[aid]', 2, transport).get("idlist") or []
            pmids.append(ids[0]) if len(ids) == 1 else lost.append(tok)
        else:
            lost.append(tok)
    pmids = list(dict.fromkeys(pmids))
    if not pmids:
        return [], lost
    res = json.loads(transport(EUTILS + "esummary.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "json", "tool": "SRStudio"})).get("result", {})
    out = []
    for p in pmids:
        t = (res.get(p) or {}).get("title")
        out.append({"pmid": p, "title": t}) if t else lost.append(p)
    return out, lost


def found(query: str, pmids: list[str], transport=post) -> set[str]:
    if not query or not pmids:
        return set()
    return set(_esearch(f"({query}) AND ({' OR '.join(p + '[uid]' for p in pmids)})", len(pmids), transport).get("idlist") or [])


def compare(concepts, limits, exclude, seeds: list[dict], transport=post, progress=None) -> dict:
    """다섯 버전의 건수·재현율과, 놓친 논문마다 어느 개념에서 빠졌는지."""
    pmids = [s["pmid"] for s in seeds]
    rows, missing, cache = {}, [], {}
    for i, v in enumerate(S.VERSIONS, 1):
        q, e = S.build_query(concepts, "PubMed", limits, exclude, v), S.build_query(concepts, "Europe PMC", limits, exclude, v)
        if q not in cache:
            p = pubmed(q, transport)
            try:
                n = epmc_count(e, transport)
            except Exception:  # noqa: BLE001 - Europe PMC가 잠깐 안 되어도 PubMed 결과는 보여 준다
                n = None
            cache[q] = {"pubmed": p["count"], "epmc": n, "found": sorted(found(q, pmids, transport))}
            missing += [m for m in p["missing"] if m not in missing]
        rows[str(v)] = dict(cache[q])
        if progress:
            progress(i / (len(S.VERSIONS) + 1))
    use = S.plan(concepts, 2, limits)
    blocks = {c.name: found(S._block(c, "PubMed", m), pmids, transport) for c, m in use} if pmids else {}
    lost = {p: [n for n, ok in blocks.items() if p not in ok] for p in pmids if p not in rows["2"]["found"]}
    return {"rows": rows, "missing": missing, "lost": lost, "seeds": seeds}


def recommend(rows: dict, n_seeds: int) -> int:
    """기준 논문을 가장 많이 찾는 버전 중 가장 좁은 것. 본검색용이므로 ③보다 좁은 버전은 권하지 않고, 기준 논문이 10편 미만이면 ②."""
    if n_seeds < 10:
        return 1 if n_seeds and len(rows["1"]["found"]) > len(rows["2"]["found"]) else 2
    top = max(len(rows[str(v)]["found"]) for v in (1, 2, 3))
    return max(v for v in (1, 2, 3) if len(rows[str(v)]["found"]) == top)


def seed_headings(pmids: list[str], have: list[str], transport=post) -> list[tuple[str, int]]:
    """기준 논문에 자주 붙은 MeSH 중 검색식에 없는 것 [(표목, 편수)]."""
    if not pmids:
        return []
    root = ET.fromstring(transport(EUTILS + "efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "tool": "SRStudio"}))
    c = Counter(d.text for a in root.iter("PubmedArticle") for d in {x.text: x for x in a.iter("DescriptorName")}.values())
    skip = CHECK_TAGS | {h.lower() for h in have}
    return [(h, n) for h, n in c.most_common(40) if h.lower() not in skip and n >= max(2, 0.15 * len(pmids))][:12]


def history(concepts, limits, exclude, version: int, transport=post, run: bool = True) -> list[dict]:
    """논문 부록용 줄번호 검색 기록 [{no, query, hits}](run=False면 hits=None) — PubMed, 개념마다 용어 한 줄씩."""
    use = S.plan(concepts, version, limits)
    out, block_no = [], []
    for c, m in use:
        first = len(out) + 1
        for t in S._pubmed_block(c, m):
            out.append({"no": len(out) + 1, "query": t, "term": t})
        last = len(out)
        if last > first:
            out.append({"no": last + 1, "query": f"#{first}-#{last} combined with OR  [{c.name}]", "term": S._block(c, "PubMed", m)})
        block_no.append(len(out))
    if len(block_no) > 1:
        full = S.build_query(concepts, "PubMed", S.Limits(study=limits.study), None, version)
        out.append({"no": len(out) + 1, "query": " AND ".join(f"#{n}" for n in block_no), "term": full})
    q = S.build_query(concepts, "PubMed", limits, exclude, version)
    if q != out[-1]["term"]:
        out.append({"no": len(out) + 1, "query": f"#{len(out)} with limits: {q[len(out[-1]['term']):].strip()}", "term": q})
    for r in out:
        term = r.pop("term")
        r["hits"] = pubmed(term, transport)["count"] if run else None
    return out
