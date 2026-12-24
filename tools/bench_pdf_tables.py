"""실제 공개 논문으로 표 읽기 정확도를 잰다(인터넷 필요): python tools/bench_pdf_tables.py dev|test [편수]

PMC 공개 논문은 같은 표가 PDF와 XML로 다 있다. XML 표를 정답으로 놓고 PDF에서 읽은 칸을 채점한다.
dev = 고칠 때 보는 논문, test = 확인용(결과를 보고 고쳤다면 OFFSET을 옮겨 새 논문으로 바꾼다).
"""
import io
import json
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pdf_tables as T  # noqa: E402

QUERY = ('OPEN_ACCESS:y AND HAS_PDF:y AND (TITLE:rats OR TITLE:mice) AND (TITLE:supplementation OR TITLE:extract OR TITLE:diet) '
         'AND "mean ± SD" AND "Table 2" AND FIRST_PDATE:[2012-01-01 TO 2025-12-31]')
OFFSET = {"dev": 0, "test": 200}


def get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "SR-Studio table benchmark (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ids(n):
    out, cur = [], "*"
    while len(out) < n:
        d = json.loads(get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": QUERY, "format": "json", "pageSize": 100, "cursorMark": cur, "sort": "P_PDATE_D desc"})))
        rows = d["resultList"]["result"]
        out += [r["pmcid"] for r in rows if r.get("pmcid")]
        if not rows or d.get("nextCursorMark") in (None, cur):
            break
        cur = d["nextCursorMark"]
    return out


def _oa(pmc):
    rec = get(f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmc}").decode()
    m = re.search(r'format="pdf"[^>]*href="([^"]+)"', rec) or re.search(r'format="tgz"[^>]*href="([^"]+)"', rec)
    if not m:
        raise ValueError("기록 없음")
    blob = get(m.group(1).replace("ftp://", "https://"), 60)
    if blob[:4] != b"%PDF":
        with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
            pdfs = [x for x in tf.getmembers() if x.name.lower().endswith(".pdf")]
            blob = tf.extractfile(max(pdfs, key=lambda x: x.size)).read()
    return blob


SOURCES = {
    "s3": lambda p: get(f"https://pmc-oa-opendata.s3.amazonaws.com/{p}.1/{p}.1.pdf", 40),
    "epmc": lambda p: get(f"https://europepmc.org/articles/{p}?pdf=render", 40),
    "oa": _oa,
}
WORKS = {}                      # 주소별 성공/실패 수(계속 실패하는 곳은 더 묻지 않는다)


CACHE = Path.home() / "pmc_cache"


def paper(pmc):
    """(xml, pdf) 또는 오류 문자열. 받은 것은 CACHE에 두고 다시 쓴다."""
    x, d, no = (CACHE / f"{pmc}.{e}" for e in ("xml", "pdf", "skip"))
    if x.exists() and d.exists():
        return x.read_bytes(), d.read_bytes()
    if no.exists():
        return no.read_text(encoding="utf-8")
    out = "시간 초과" if time.time() > DEADLINE else _fetch(pmc)
    CACHE.mkdir(exist_ok=True)
    if isinstance(out, tuple):
        x.write_bytes(out[0])
        d.write_bytes(out[1])
    elif "표 없음" in out:
        no.write_text(out, encoding="utf-8")
    return out


DEADLINE = time.time() + 600


def _fetch(pmc):
    try:
        for i in range(2):
            try:
                xml = get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML", 25)
                break
            except TimeoutError:
                if i == 1:
                    raise
    except Exception as e:
        return f"xml {type(e).__name__} {e}"
    if b"<table-wrap" not in xml:
        return "표 없음"
    try:
        if len(truth(xml)) < 4:
            return "± 표 없음"
    except ET.ParseError:
        return "xml 해석 실패"
    err = []
    for name, f in SOURCES.items():
        ok, bad = WORKS.get(name, (0, 0))
        if bad >= 12 and not ok:
            continue
        try:
            blob = f(pmc)
            if blob[:4] != b"%PDF":
                raise ValueError("PDF 아님")
            WORKS[name] = (ok + 1, bad)
            return xml, blob
        except Exception as e:
            WORKS[name] = (ok, bad + 1)
            err.append(f"{name} {type(e).__name__} {str(e)[:40]}")
    return " / ".join(err) or "받을 곳 없음"


def text(e):
    """위첨자·아래첨자의 각주 표시는 빼고."""
    out = [e.text or ""]
    for c in e:
        if c.tag not in ("sup", "xref", "fn"):
            out.append(text(c))
        out.append(c.tail or "")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def truth(xml):
    """[(행 이름, 열 이름, 평균, 오차)]"""
    out = []
    for tab in ET.fromstring(xml).iter("table"):
        grid, heads = [], 0
        for part in ("thead", "tbody"):
            for sec in tab.iter(part):
                for tr in sec.iter("tr"):
                    r = len(grid)
                    grid.append({})
                    heads += part == "thead"
                    c = 0
                    for td in tr:
                        if td.tag not in ("td", "th"):
                            continue
                        while c in grid[r]:
                            c += 1
                        cs, rs = int(td.get("colspan") or 1), int(td.get("rowspan") or 1)
                        for i in range(rs):
                            while len(grid) <= r + i:
                                grid.append({})
                            for j in range(cs):
                                grid[r + i][c + j] = text(td)
                        c += cs
        # tbody 맨 위에 머리글이 더 있는 논문: ± 값이 없는 앞줄도 머리글로
        while heads < len(grid) and not any(T.VALUE.search(v) for v in grid[heads].values()) \
                and len(set(grid[heads].values())) > 2 and not any(re.fullmatch(r"[<\d.\s–-]+", v or "x") for v in grid[heads].values()):
            heads += 1
        for r in grid[heads:]:
            for c, v in r.items():
                for m in T.VALUE.finditer(v):
                    head = " ".join(dict.fromkeys(grid[h].get(c, "") for h in range(heads)))
                    head = re.sub(r"\(?(mean|±|S\.?E\.?M?|S\.?D)\)?\.?", " ", head)
                    out.append((r.get(0, ""), head, *(norm(m.group(i)) for i in (1, 2))))
    return out


def norm(s):
    return f"{T.to_float(s):g}"


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def like(a, b):
    """b(정답)의 단어가 a에 60% 이상. 띄어쓰기·줄바꿈 하이픈 차이는 봐준다."""
    flat = re.sub(r"[^a-z0-9]", "", a.lower())
    b = re.sub(r"\\documentclass.*?\\end\{document\}", " ", b)
    want = toks(b)
    return not want or sum(t in toks(a) or len(t) > 3 and t in flat for t in want) / len(want) >= 0.6


def main(which, n):
    listing = CACHE / f"ids_{which}.json"
    if listing.exists():
        pool = json.loads(listing.read_text())
    else:
        pool = ids(OFFSET[which] + 3 * n)[OFFSET[which]:]
        CACHE.mkdir(exist_ok=True)
        listing.write_text(json.dumps(pool))
    print("후보", len(pool), flush=True)
    tot = dict(논문=0, 정답칸=0, 읽은칸=0, 숫자맞음=0, 행열까지맞음=0, 놓침=0)
    skipped, clean = {}, 0
    with ThreadPoolExecutor(5) as ex:
        fetched = list(ex.map(paper, pool))                      # 순서를 지켜 같은 논문이 뽑히게
    print("받기 끝", WORKS, flush=True)
    for pmc, p in zip(pool, fetched):
        if tot["논문"] >= n:
            break
        if isinstance(p, str):
            skipped[p[:60]] = skipped.get(p[:60], 0) + 1
            continue
        want = truth(p[0])
        t0 = time.time()
        try:
            tabs, warns = T.find_tables(p[1])
        except Exception as e:
            print(f"!! {pmc} {type(e).__name__}: {e}")
            tabs, warns = [], ["오류"]
        got = [(t, r, i, c) for t in tabs for r in t.rows for i, c in r.cells.items()]
        nums = {}
        for lab, head, m, d in want:
            nums.setdefault((m, d), []).append((lab, head))
        good = full = 0
        bad = []
        for t, r, i, c in got:
            k = (norm(c.mean_text), norm(c.disp_text))
            hs = r.headers or t.headers
            if k not in nums:
                bad.append(("숫자", c.raw, r.label, hs[i]))
                continue
            good += 1
            if any(like(f"{r.section} {r.label} {' '.join(r.texts.values())}", lab) and like(hs[i], head) for lab, head in nums[k]):
                full += 1
            else:
                bad.append(("행/열", c.raw, f"{r.section} › {r.label}", hs[i], "정답", nums[k][0]))
        seen = {(norm(c.mean_text), norm(c.disp_text)) for *_, c in got}
        miss = sum(len(v) for k, v in nums.items() if k not in seen)
        tot["논문"] += 1
        clean += not bad
        for k, v in zip(("정답칸", "읽은칸", "숫자맞음", "행열까지맞음", "놓침"), (len(want), len(got), good, full, miss)):
            tot[k] += v
        flags = sum(bool(t.flags) for t in tabs)
        print(f"{pmc} 정답 {len(want)} 읽음 {len(got)} 숫자 {good} 행열 {full} 놓침 {miss} 표시된표 {flags}/{len(tabs)} {time.time() - t0:.0f}s {warns[:1]}")
        for b in bad[:4]:
            print("     ", b)
        if not got:
            print("      표 없음:", [(t.page, t.name, t.flags) for t in tabs][:4])
    print("건너뜀", skipped)
    g = max(tot["읽은칸"], 1)
    print(f"::notice::{which}: {tot} | 숫자 정확도 {tot['숫자맞음'] / g:.2%} · 행/열까지 {tot['행열까지맞음'] / g:.2%} · "
          f"찾은 비율 {1 - tot['놓침'] / max(tot['정답칸'], 1):.1%} · 틀린 칸 없는 논문 {clean}/{tot['논문']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev", int(sys.argv[2]) if len(sys.argv) > 2 else 40)
