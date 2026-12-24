"""실제 공개 논문으로 표 읽기 정확도를 잰다(인터넷 필요): python tools/bench_pdf_tables.py dev|test|final [편수]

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
OFFSET = {"dev": 0, "test": 200, "final": 600}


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
    s3 = None
    try:
        s3 = xml = get(f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1.xml", 25)
    except Exception:
        pass
    try:
        for i in range(0 if s3 else 2):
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
    for ti, tab in enumerate(ET.fromstring(xml).iter("table")):
        grid, heads, r = [], 0, -1
        for part in ("thead", "tbody"):
            for sec in tab.iter(part):
                for tr in sec.iter("tr"):
                    r += 1
                    if len(grid) <= r:                           # 위 행의 rowspan이 이미 만들어 둔 줄이면 그대로 쓴다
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
            vc = [c for c, v in r.items() if T.VALUE.search(v)]
            names = lambda cs: " ".join(dict.fromkeys(r[c] for c in cs if r[c])).strip()  # noqa: E731
            lab = names([c for c in sorted(r) if vc and c < min(vc)]) or names([c for c in sorted(r) if vc and c > max(vc)])
            for c, v in r.items():
                for m in T.VALUE.finditer(v):
                    head = " ".join(dict.fromkeys(grid[h].get(c, "") for h in range(heads)))
                    head = re.sub(r"\(?(mean|±|S\.?E\.?M?|S\.?D)\)?\.?", " ", head)
                    out.append((lab, head, *(norm(m.group(i)) for i in (1, 2)), ti))
    return out


def norm(s):
    return f"{T.to_float(s):g}"


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def sim(a, b):
    """두 이름의 비슷한 정도(0–1). 붙어 버린 단어는 봐준다."""
    b = re.sub(r"\\documentclass.*?\\end\{document\}", " ", b)
    x, y, fx, fy = toks(a), toks(b), re.sub(r"[^a-z0-9]", "", a.lower()), re.sub(r"[^a-z0-9]", "", b.lower())
    if not x or not y:
        return float(fx == fy)
    hit = sum(t in y or len(t) > 3 and t in fy for t in x) + sum(t in x or len(t) > 3 and t in fx for t in y)
    return hit / (len(x) + len(y))


def linked(name, right, others):
    """'맞음' | '모름'(이름이 비거나 두 이름을 가리지 못함) | '틀림'(정답이 아닌 줄/열과 더 비슷함)."""
    s = sim(name, right)
    best = max((sim(name, o) for o in others if o != right), default=0)
    return "틀림" if best > s + 0.05 else "맞음" if s > 0 and s >= best and (s > best or right == "") else "모름" if s == best or s == 0 else "맞음"


def dump(data, t):
    """머리글 부근 줄의 칸 좌표(원인 찾기용)."""
    import pdfplumber
    if t.rotate:
        return
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        k = 0
        for ln in T._lines(pdf.pages[t.page - 1]):
            ln = [w for w in ln if t.bbox[0] - 2 <= w["x0"] <= t.bbox[2] + 2 and t.bbox[1] - 1 <= w["top"] <= t.bbox[3]]
            if ln and k < 9:
                k += 1
                print("        ", " | ".join(f"{s.text[:34]}@{s.x0:.0f}-{s.x1:.0f}" for s in T._segments(ln, T.VALUE)))


def main(which, n):
    listing = CACHE / f"ids_{which}.json"
    if listing.exists():
        pool = json.loads(listing.read_text())
    else:
        pool = ids(OFFSET[which] + 3 * n)[OFFSET[which]:]
        CACHE.mkdir(exist_ok=True)
        listing.write_text(json.dumps(pool))
    print("후보", len(pool), flush=True)
    tot = dict(논문=0, 정답칸=0, 읽은칸=0, 숫자맞음=0, 행열까지맞음=0, 틀린연결=0, 표시없이틀림=0, 놓침=0)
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
        T.DEBUG.clear()
        try:
            tabs, warns = T.find_tables(p[1])
        except Exception as e:
            print(f"!! {pmc} {type(e).__name__}: {e}")
            tabs, warns = [], ["오류"]
        got = [(t, r, i, c) for t in tabs for r in t.rows for i, c in r.cells.items()]
        nums = {}
        labs, heads_ = {}, {}
        for lab, head, m, d, ti in want:
            nums.setdefault((m, d), []).append((lab, head, ti))
            labs.setdefault(ti, set()).add(lab)
            heads_.setdefault(ti, set()).add(head)
        good = full = wrong = 0
        bad = []
        for t, r, i, c in got:
            k = (norm(c.mean_text), norm(c.disp_text))
            hs = r.headers or t.headers
            if k not in nums:                                    # 정렬용 숨은 숫자가 뒤에 붙은 XML('3.56' + '118…')
                k = next((q for q in nums if q[0] == k[0] and q[1].startswith(k[1]) and q[0].startswith(q[1][len(k[1]):] or "!")), k)
            if k not in nums:
                bad.append(("숫자", c.raw, r.label, hs[i], [w[2:4] for w in want[:3]]))
                continue
            good += 1
            rank = {"맞음": 0, "모름": 1, "틀림": 2}
            row, col, lab, head = min(((min((linked(x, lab, labs[ti]) for x in (r.label, f"{r.section} {r.label} {' '.join(r.texts.values())}")),
                                            key=rank.get),
                                        linked(hs[i], head, heads_[ti]), lab, head) for lab, head, ti in nums[k]),
                                      key=lambda x: rank[x[0]] + rank[x[1]])
            full += row == col == "맞음"
            wrong += "틀림" in (row, col)
            if (row, col) != ("맞음", "맞음"):
                bad.append((f"행{row} 열{col}", c.raw, f"{r.section} › {r.label}", hs[i], "정답", lab, head, t))
        seen = {(norm(c.mean_text), norm(c.disp_text)) for *_, c in got}
        miss = sum(len(v) for k, v in nums.items() if k not in seen and not any(k[0] == a and k[1].startswith(b) for a, b in seen))
        tot["논문"] += 1
        clean += not bad
        for k, v in zip(("정답칸", "읽은칸", "숫자맞음", "행열까지맞음", "틀린연결", "표시없이틀림", "놓침"),
                        (len(want), len(got), good, full, wrong, sum("틀림" in b[0] and not b[-1].flags for b in bad if len(b) > 5), miss)):
            tot[k] += v
        flags = sum(bool(t.flags) for t in tabs)
        print(f"{pmc} 정답 {len(want)} 읽음 {len(got)} 숫자 {good} 행열 {full} 틀린연결 {wrong} 놓침 {miss} 표시된표 {flags}/{len(tabs)} {time.time() - t0:.0f}s {warns[:1]}")
        shown = set()
        for b in sorted(bad, key=lambda b: "틀림" not in b[0]):
            t = b[-1] if len(b) > 5 else None
            if id(t) in shown or len(shown) >= 2:
                continue
            shown.add(id(t))
            print("     ", b[:7])
            if t is not None:
                print("       머리글", t.headers, "|", t.caption[-80:], t.flags)
                dump(p[1], t)
        if miss > 0.3 * len(want):
            print("      이유:", T.DEBUG[-8:])
            import pdfplumber
            with pdfplumber.open(io.BytesIO(p[1])) as pdf:
                tx = [(i + 1, (g.extract_text() or "").count("±"), len(g.images), re.findall(r"^.{0,3}T(?:able|ABLE).{0,40}", g.extract_text() or "", re.M)[:3])
                      for i, g in enumerate(pdf.pages)]
                found = {t.page for t in tabs}
                for i, g in enumerate(pdf.pages):
                    if i + 1 not in found and (g.extract_text() or "").count("±") > 8:
                        for ln in [x for x in T._lines(g) if any("±" in w["text"] or w["text"].startswith("Table") for w in x)][:5]:
                            print("        놓친 쪽", i + 1, " | ".join(f"{q.text[:40]}@{q.x0:.0f}-{q.x1:.0f}" for q in T._segments(ln, T.VALUE)))
            print("      많이 놓침:", [(t.page, t.name, len(t.rows), t.flags) for t in tabs][:6], [x for x in tx if x[1] > 3 or x[3]][:8])
    print("건너뜀", skipped)
    g = max(tot["읽은칸"], 1)
    print(f"::notice::{which}: {tot} | 숫자 정확도 {tot['숫자맞음'] / g:.2%} · 행/열까지 {tot['행열까지맞음'] / g:.2%} · 틀린 연결 {tot['틀린연결'] / g:.2%}(표시 없이 {tot['표시없이틀림']}) · "
          f"찾은 비율 {1 - tot['놓침'] / max(tot['정답칸'], 1):.1%} · 틀린 칸 없는 논문 {clean}/{tot['논문']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev", int(sys.argv[2]) if len(sys.argv) > 2 else 40)
