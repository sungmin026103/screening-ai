"""AI O/X 판정을 실제 Ollama 모델로 재 본다: python tools/bench_ai_screening.py qwen2.5:7b [다른 모델 ...]

직접 지어낸 가상 초록 30편(적격 12 · 부적격 18)이다. 모델·프롬프트를 비교하는 용도이고, 실제 문헌에서의 성능을 뜻하지 않는다.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ai_screening as A  # noqa: E402

PICO = {"population": "Rodents exposed to simulated microgravity or muscle disuse (hindlimb unloading, immobilization, denervation)",
        "intervention": "Any dietary supplement, nutrient or food-derived compound",
        "exclusion_criteria": "Review articles or meta-analyses\nIn vitro studies without animals\nPharmaceutical drugs only"}
CASES = [
    ("O", "Astaxanthin attenuates soleus atrophy in unloaded mice", "Male C57BL/6 mice were subjected to hindlimb unloading for 14 days and received astaxanthin by oral gavage. Soleus mass and fiber cross-sectional area were higher than in unloaded controls."),
    ("O", "Leucine and recovery from casting", "Rats had one hindlimb immobilized with a cast for 10 days. A diet enriched with 5% leucine was given during recovery. Leucine accelerated the restoration of gastrocnemius weight."),
    ("O", "Resveratrol and bone loss during tail suspension", "Thirty Wistar rats underwent tail suspension for three weeks with or without resveratrol. Femoral bone mineral density declined less in supplemented rats."),
    ("O", "Fish oil feeding and denervated muscle", "Sciatic nerve transection was performed in mice fed a fish oil or corn oil diet. Fish oil lowered atrogin-1 expression in the tibialis anterior."),
    ("O", "Quercetin prevents mitochondrial dysfunction", "We examined whether quercetin protects muscle in a mouse model of disuse. Animals were tail-suspended for 10 days and quercetin glycosides were mixed into the chow. Mitochondrial DNA content was preserved."),
    ("O", "Effect of whey protein on unloading-induced changes", "Rats were assigned to ground control, hindlimb suspension, or hindlimb suspension plus whey protein. Whey protein did not prevent the fall in muscle mass."),
    ("O", "Vitamin E and oxidative stress in the immobilized hindlimb", "Vitamin E was injected in rats before 8 days of hindlimb immobilization. Lipid peroxidation in the soleus was reduced."),
    ("O", "Green tea catechins", "Aged rats received green tea extract daily while exposed to 14 days of hindlimb unloading followed by reloading. Satellite cell proliferation improved after reloading."),
    ("O", "Beta-hydroxy-beta-methylbutyrate in disuse", "HMB was given to old rats throughout two weeks of hindlimb suspension. Plantaris mass and force were measured. HMB lowered apoptotic signaling."),
    ("O", "Dried plum diet restores trabecular bone", "Skeletally mature mice were hindlimb unloaded and fed a diet containing dried plum. MicroCT showed preserved trabecular bone volume."),
    ("O", "Creatine loading before hindlimb suspension", "Mice drank creatine-supplemented water prior to 7 days of unloading. Muscle fatigue resistance was assessed in situ."),
    ("O", "Ursolic acid and neurogenic atrophy", "Following unilateral sciatic denervation, mice were given ursolic acid, a triterpene found in apple peel. Muscle weight loss was partially prevented."),
    ("X", "Resistance exercise in older adults", "Sixty healthy older adults completed 12 weeks of supervised resistance exercise. Leg press strength increased by 25 percent compared with the control group."),
    ("X", "Treadmill running during hindlimb unloading", "Rats were hindlimb unloaded for four weeks and performed intermittent treadmill running. No dietary treatment was applied. Running preserved bone density."),
    ("X", "Astaxanthin in C2C12 myotubes", "C2C12 myotubes were treated with dexamethasone and astaxanthin in culture. Myotube diameter increased. No animals were used."),
    ("X", "Nutritional countermeasures for spaceflight: a review", "This review summarizes published evidence on nutritional countermeasures against muscle loss in rodents and astronauts and discusses future directions."),
    ("X", "Zoledronate prevents disuse osteopenia", "Rats received a single dose of the bisphosphonate drug zoledronate before hindlimb unloading. Bone loss was prevented."),
    ("X", "Dietary fiber and serum cholesterol", "Hamsters fed a high-cholesterol diet were supplemented with oat fiber for six weeks. Total and LDL cholesterol decreased."),
    ("X", "Curcumin in diet-induced obese mice", "Obese mice on a high-fat diet received curcumin for 12 weeks. Body weight gain and hepatic steatosis were reduced."),
    ("X", "Tomato growth under simulated microgravity", "Tomato seedlings were grown on a clinostat to simulate microgravity. Root orientation and auxin transport were altered."),
    ("X", "Bed rest and protein intake in young men", "Twenty healthy young men underwent 14 days of bed rest while consuming a high-protein or a normal diet. Lean mass was measured by DXA."),
    ("X", "Myostatin antibody treatment in casted mice", "Mice with one hindlimb casted were treated with a monoclonal antibody drug against myostatin. Muscle mass was maintained."),
    ("X", "Probiotic lactobacilli and colitis", "Mice with dextran sulfate sodium-induced colitis received Lactobacillus plantarum. Colon length and histological scores improved."),
    ("X", "Meta-analysis of creatine supplementation", "We performed a meta-analysis of 22 randomized trials of creatine supplementation in athletes. Pooled effects on strength were positive."),
    ("X", "Whole body vibration for unloaded rats", "Whole body vibration was applied to rats during 21 days of tail suspension. The mechanical stimulus increased bone formation rate."),
    ("X", "Survey of supplement use among pilots", "A questionnaire on dietary supplement use was completed by 512 military pilots. Protein powder was the most common product."),
    ("X", "Gene expression after hindlimb unloading", "Transcriptomic changes were characterized in the soleus of mice after 1, 3 and 7 days of hindlimb unloading. No treatment was tested."),
    ("X", "Green tea polyphenols in osteoclast culture", "RAW264.7 cells were differentiated into osteoclasts in vitro in the presence of epigallocatechin gallate. Resorption pits decreased."),
    ("X", "Milk quality in dairy cows", "Holstein cows were fed selenium-enriched yeast and milk selenium concentration was monitored for 60 days."),
    ("X", "Machine learning for satellite images", "A convolutional neural network was trained to segment crop fields from satellite images. Accuracy exceeded 92 percent."),
]


def bench(model: str) -> dict:
    excl, t0, rows = A.exclusion_items(PICO["exclusion_criteria"]), time.time(), []
    for truth, title, abstract in CASES:
        d = A.judge(title, abstract, PICO, excl, model)
        rows.append((truth, (d or {"decision": "실패"})["decision"], title, (d or {}).get("criterion", ""), (d or {}).get("reason", "")))
    n = lambda t, p: sum(r[0] == t and r[1] == p for r in rows)  # noqa: E731
    print(f"\n== {model}")
    for r in rows:
        if r[0] != r[1]:
            print("  ", *r, sep=" | ")
    return {"model": model, "적격 12편": f"O {n('O', 'O')} · ? {n('O', '?')} · 잘못 제외 {n('O', 'X')}",
            "부적격 18편": f"X {n('X', 'X')} · ? {n('X', '?')} · 잘못 포함 {n('X', 'O')}",
            "실패": sum(r[1] == "실패" for r in rows), "초/편": round((time.time() - t0) / len(CASES), 1)}


if __name__ == "__main__":
    for m in sys.argv[1:]:
        print("::notice::" + " / ".join(f"{k}: {v}" for k, v in bench(m).items()), flush=True)
