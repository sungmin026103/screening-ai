"""AI O/X 판정: 근거 없는 제외 금지, 이어하기, 기준 변경, 무작위 확인 상한."""
import pandas as pd
import pytest

import ai_screening as A

PICO = {"population": "Rodents with hindlimb unloading", "intervention": "Dietary supplement",
        "exclusion_criteria": "Review articles\nIn vitro studies"}
EX = A.exclusion_items(PICO["exclusion_criteria"])
SRC = "Astaxanthin in mice\nMale mice underwent hindlimb unloading and received astaxanthin in the diet for two weeks."


def ans(p="yes", i="yes", n=0, pq="hindlimb unloading", iq="received astaxanthin", eq=""):
    return {"population": {"studied": "mice", "answer": p, "quote": pq},
            "intervention": {"studied": "astaxanthin", "answer": i, "quote": iq}, "exclusions": [{"number": k, "quote": eq, "applies": "yes" if k == n else "no"} for k in (1, 2)]}


def recs(n=25):
    return pd.DataFrame({"title": [f"Study {i}" for i in range(n)], "year": ["2020"] * n, "doi": [""] * n,
                         "abstract": [SRC if i % 2 else "Healthy adults performed resistance exercise for twelve weeks."
                                      for i in range(n)]})


def fake(prompt, model, **k):
    if "QUESTION:" in prompt:
        return {"answer": "no"}
    return ans() if "astaxanthin in the diet" in prompt else ans(p="no", pq="Healthy adults", i="no", iq="resistance exercise")


@pytest.mark.parametrize("raw,want", [
    (ans(), "O"),
    (ans(p="no"), "X"),
    (ans(p="no", pq="patients with cancer"), "?"),               # 원문에 없는 인용 → 제외하지 않는다
    (ans(i="no", iq=""), "?"),
    (ans(i="unclear"), "?"),
    (ans(n=2, eq="two weeks"), "X"),
    (ans(n=2, eq=""), "O"),                                      # 근거 없는 배제기준은 무시 → 사람이 읽는다
    (ans(p="no", pq="Male mice underwent hindlimb unloadng"), "X"),  # 작은 오탈자
    (ans(n=9, eq="two weeks"), "O"),                             # 없는 번호
    ({}, "?"), ({"population": "yes", "intervention": None, "exclusions": "x"}, "?"),
])
def test_decide_never_excludes_without_verbatim_quote(raw, want):
    d = A.decide(raw, SRC, EX)
    assert d["decision"] == want
    if want == "X" and "unloadng" not in str(raw):
        assert d["criterion"] and d["evidence"] in SRC


@pytest.mark.parametrize("first,second,want", [
    (ans(p="no"), "no", "X"), (ans(p="no"), "yes", "?"), (ans(p="no"), "unclear", "?"),
    (ans(n=2, eq="two weeks"), "yes", "X"), (ans(n=2, eq="two weeks"), "no", "?")])
def test_exclusion_needs_a_second_agreeing_answer(first, second, want):
    t, a = SRC.split("\n")
    d = A.judge(t, a, PICO, EX, "m", lambda p, *x, **k: {"answer": second} if "QUESTION:" in p else first)
    assert d["decision"] == want and "_check" not in d
    no_quote = ans(p="no", pq="")                                # 근거가 비면 다시 물어서 원문 근거를 받아야만 제외
    for q, w in (("two weeks", "X"), ("not in text at all", "?")):
        assert A.judge(t, a, PICO, EX, "m", lambda p, *x, **k: {"answer": "no", "quote": q} if "QUESTION:" in p
                       else no_quote)["decision"] == w
    assert A.judge(t, a, PICO, EX, "m", lambda p, *x, **k: None if "QUESTION:" in p else first) is None


def test_no_abstract_goes_to_human_without_calling_llm():
    def boom(*a, **k):
        raise AssertionError("호출하면 안 됨")
    assert A.judge("Title", float("nan"), PICO, EX, "m", boom)["decision"] == "?"


def test_run_resumes_and_restarts_when_criteria_change():
    r, saved = recs(), []
    st = A.run(r, PICO, "m", None, save=lambda s: saved.append(len(s["decisions"])), ask=fake, limit=12)
    assert len(st["decisions"]) == 12 and saved == [10, 12]
    calls = []
    st = A.run(r, PICO, "m", st, ask=lambda *a, **k: calls.append("QUESTION:" not in a[0]) or fake(*a, **k))
    assert sum(calls) == 13 and A.counts(r, st) == {"total": 25, "judged": 25, "O": 12, "X": 13, "?": 0, "X_ai": 13, "X_human": 0}
    st2 = A.run(r, {**PICO, "population": "Humans"}, "m", st, ask=fake, limit=3)
    assert len(st2["decisions"]) == 3


def test_ollama_down_keeps_finished_work():
    r, n, saved = recs(), [], {}

    def flaky(*a, **k):
        n.append(1)
        return fake(*a, **k) if len(n) <= 10 else None
    with pytest.raises(RuntimeError, match="Ollama"):
        A.run(r, PICO, "m", None, save=lambda s: saved.update(s), ask=flaky)
    assert 5 <= len(saved["decisions"]) <= 10


def test_human_override_and_random_check():
    r = recs(400)
    st = A.run(r, PICO, "m", None, ask=fake)
    A.make_check(st, 100)
    assert len(st["check"]) == 100 and not A.check_stats(st)["complete"]
    first = list(st["check"])
    A.make_check(st, 100)
    assert st["check"] == first                                   # 같은 판정이면 같은 표본
    for k in st["check"]:
        st["decisions"][k]["human"] = "X"
    s = A.check_stats(st)
    assert s["complete"] and s["missed"] == 0 and s["upper"] == pytest.approx(1 - 0.05 ** (1 / 100))
    st["decisions"][st["check"][0]]["human"] = "O"
    s = A.check_stats(st)
    assert s["missed"] == 1 and s["upper"] == pytest.approx(0.04656, abs=1e-4) and s["pool"] == 200
    assert A.counts(r, st)["O"] == 201


def test_methods_say_ai_screened():
    import methods_writer as MW
    st = A.run(recs(), PICO, "qwen2.5:7b", None, ask=fake)
    out = MW.build_methods(MW.MethodsInputs(), PICO, ai={**A.counts(recs(), st), "model": "qwen2.5:7b", "check": A.check_stats(st)})
    t = dict(out["sections"])["Study selection"]
    assert "large language model (qwen2.5:7b)" in t and "13 were excluded" in t and "[result of the manual check" in t
    assert "independently screened titles" not in t
    assert "independently screened titles" in dict(MW.build_methods(MW.MethodsInputs(), PICO)["sections"])["Study selection"]


@pytest.mark.parametrize("title,abstract,x", [
    ("Curcumin and muscle: a narrative review", "", True), ("Curcumin", "This review summarizes evidence on curcumin in rats and humans.", True),
    ("Curcumin", "We performed a meta-analysis of 22 randomized trials of curcumin.", True),
    ("Curcumin in rats", "Rats were fed curcumin. Slides were reviewed by two pathologists in a blinded manner.", False),
    ("Curcumin in rats", "Findings are consistent with a previous systematic review of curcumin in rats and mice.", False)])
def test_review_articles_are_found_by_rule_with_evidence(title, abstract, x):
    d = A.publication_type(title, abstract, EX)
    assert bool(d) == x and (not x or d["criterion"] == "배제기준 1" and d["evidence"] in title + "\n" + abstract)
    assert A.publication_type(title, abstract, ["In vitro studies"]) is None         # 배제기준에 없으면 쓰지 않는다


def test_compare_with_my_labels():
    r = recs(40)
    lab = A.match_labels(r, [f"study {i}." if i else "Study 0" for i in range(40)], ["O" if i % 2 else "X" for i in range(39)] + ["?"])
    assert len(lab) == 39 and lab[1] == "O"
    rows = A.pick_for_test(lab, 20)
    assert len(rows) == 20 and sum(lab[i] == "O" for i in rows) == 10 and rows == A.pick_for_test(lab, 20)
    st = A.run(r.iloc[rows].reset_index(drop=True), PICO, "m", None, ask=fake)
    c = A.compare(r, lab, rows, st)
    assert c["recall"] == 1 and c["OO"] == 10 and c["XX"] == 10 and c["recall_low"] == pytest.approx(0.05 ** 0.1)
    wrong = {i: "O" for i in rows}
    assert len(A.compare(r, wrong, rows, st)["missed"]) == 10
