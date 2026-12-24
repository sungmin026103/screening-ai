"""AI O/X 판정을 실제 Ollama 모델로 재 본다: python tools/bench_ai_screening.py qwen2.5:7b [다른 모델 ...] [A B C]

직접 지어낸 가상 초록이다. A(30편)·B(20편)는 프롬프트를 고칠 때 본 세트,
C(16편)는 2026-12-c까지의 확인용, D(20편)는 2026-12-d의 확인용 세트다. 결과를 보고 고쳤다면 새 확인용 세트를 만든다. 모델·프롬프트를 비교하는 용도이고, 실제 문헌에서의 성능을 뜻하지 않는다.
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

PICO_B = {"population": "Adults with type 2 diabetes", "intervention": "Probiotics or synbiotics",
          "exclusion_criteria": "Animal studies\nReview articles\nStudy protocols without results"}
CASES_B = [
    ("O", "Lactobacillus and glycemic control", "Sixty patients with type 2 diabetes were randomized to capsules containing Lactobacillus acidophilus or placebo for 12 weeks. HbA1c fell in the active arm."),
    ("O", "Synbiotic bread in diabetic patients", "Eighty-one T2DM patients consumed synbiotic bread with Lactobacillus sporogenes and inulin for 8 weeks. Serum insulin decreased compared with control bread."),
    ("O", "Fermented milk and inflammation", "Individuals living with non-insulin-dependent diabetes drank kefir enriched with Bifidobacterium lactis daily. C-reactive protein was unchanged."),
    ("O", "VSL#3 as an adjunct to metformin", "Outpatients with type 2 diabetes on stable metformin received a multi-strain probiotic mixture or placebo for six months. Fasting glucose was the primary endpoint."),
    ("O", "Gut permeability after bifidobacteria", "In a double-blind crossover trial, 30 adults with type 2 diabetes took Bifidobacterium longum. Zonulin concentrations were measured before and after each period."),
    ("O", "Diabetic nephropathy and soy milk", "Forty subjects with type 2 diabetes and nephropathy received soy milk fermented with Lactobacillus plantarum A7 or conventional soy milk. Albuminuria improved."),
    ("O", "Live bacteria and lipid profile", "We tested yogurt containing live Lactobacillus casei in 45 people with type 2 diabetes. Total cholesterol was reduced after six weeks."),
    ("O", "Clostridium butyricum supplementation", "Newly diagnosed type 2 diabetic patients were given Clostridium butyricum tablets, a butyrate-producing probiotic, for 12 weeks."),
    ("X", "Probiotics in streptozotocin-diabetic rats", "Male rats made diabetic with streptozotocin were gavaged with Lactobacillus rhamnosus for 6 weeks. Blood glucose was lower than in untreated diabetic rats."),
    ("X", "Probiotics in gestational diabetes", "Pregnant women with gestational diabetes received probiotic capsules for 8 weeks. Fasting glucose was compared with placebo."),
    ("X", "Probiotics for infant colic", "Breastfed infants with colic were given Lactobacillus reuteri drops. Crying time was recorded by parents for 21 days."),
    ("X", "Empagliflozin and heart failure", "Patients with type 2 diabetes were randomized to empagliflozin or placebo. Hospitalization for heart failure was reduced."),
    ("X", "Protocol for a probiotic trial in diabetes", "This protocol describes a planned randomized trial of a probiotic in adults with type 2 diabetes. Recruitment will begin next year and no results are available."),
    ("X", "Probiotics and type 2 diabetes: a narrative review", "This narrative review discusses mechanisms by which probiotics may influence glucose metabolism in type 2 diabetes."),
    ("X", "Aerobic training in type 2 diabetes", "Adults with type 2 diabetes completed 16 weeks of supervised aerobic training. Insulin sensitivity improved. Diet was not modified."),
    ("X", "Probiotics in healthy volunteers", "Healthy young volunteers without any metabolic disease consumed Lactobacillus gasseri for four weeks. Fecal microbiota composition was analyzed."),
    ("X", "Type 1 diabetes in children and probiotics", "Children with recent-onset type 1 diabetes received Lactobacillus rhamnosus GG for six months. C-peptide decline did not differ from placebo."),
    ("X", "Cinnamon for glycemic control", "Patients with type 2 diabetes took cinnamon capsules or placebo for three months. HbA1c did not change."),
    ("X", "Antibiotic resistance in poultry", "Escherichia coli isolates from broiler farms were tested for resistance to twelve antibiotics."),
    ("X", "Retinal imaging with deep learning", "A deep learning system was trained to detect diabetic retinopathy in fundus photographs of patients with type 2 diabetes."),
]
PICO_C = {"population": "Laboratory animals (mice, rats, rabbits, hamsters)",
          "intervention": "Exposure to N-nitrosamines or heterocyclic amines formed in processed or cooked meat",
          "exclusion_criteria": "Human studies\nReview articles\nStudies that only report chemical analysis of food"}
CASES_C = [
    ("O", "NDEA accelerates atherosclerosis in Apoe-null mice", "Apoe-deficient mice were given drinking water containing N-nitrosodiethylamine for 12 weeks. Aortic plaque area doubled relative to vehicle."),
    ("O", "PhIP and vascular function in rats", "Rats received 2-amino-1-methyl-6-phenylimidazo[4,5-b]pyridine by gavage for four weeks. Acetylcholine-induced relaxation of aortic rings was impaired."),
    ("O", "Cardiac effects of dimethylnitrosamine", "Male Wistar rats were injected with dimethylnitrosamine three times per week. Left ventricular fibrosis was found on histology."),
    ("O", "MeIQx feeding and lipid peroxidation", "Hamsters were fed a diet containing MeIQx, a mutagen isolated from fried beef. Plasma malondialdehyde and heart weight were recorded."),
    ("O", "NNK-independent endothelial injury by N-nitrosopyrrolidine", "Rabbits were exposed to N-nitrosopyrrolidine, a compound found in fried bacon, and endothelial denudation was quantified."),
    ("O", "IQ induces cardiomyopathy", "Mice treated with 2-amino-3-methylimidazo[4,5-f]quinoline for 30 weeks developed myocardial necrosis and mitochondrial swelling."),
    ("X", "Processed meat and heart disease in a cohort", "We followed 120,000 men and women for 12 years. Higher processed meat consumption was associated with coronary heart disease."),
    ("X", "Occurrence of nitrosamines in sausages", "Seventy commercial sausages were analyzed by gas chromatography. N-nitrosopiperidine was detected in 40 percent of samples."),
    ("X", "High-fat diet and atherosclerosis", "Ldlr-deficient mice were fed a Western diet for 16 weeks. Plaque burden and macrophage content were assessed."),
    ("X", "Nitrosamines and disease: a review", "We review the chemistry, metabolism and toxicology of N-nitroso compounds and their possible contribution to chronic disease."),
    ("X", "Cadmium and hypertension in rats", "Rats drank water containing cadmium chloride for eight weeks. Systolic pressure increased and aortic nitric oxide decreased."),
    ("X", "PhIP-DNA adducts in human volunteers", "Healthy volunteers consumed well-done chicken and urinary PhIP metabolites were measured for 24 hours."),
    ("X", "Marinades reduce heterocyclic amines in beef", "Beef patties were marinated with rosemary before grilling. Heterocyclic amine content was measured by liquid chromatography."),
    ("X", "Exercise training in spontaneously hypertensive rats", "Spontaneously hypertensive rats ran on a treadmill for 10 weeks. Blood pressure declined."),
    ("X", "Trimethylamine N-oxide promotes thrombosis in mice", "Mice were injected with trimethylamine N-oxide and time to carotid occlusion was measured."),
    ("X", "Speech recognition in noisy rooms", "A neural network was trained to recognize speech recorded in noisy rooms."),
]
PICO_D = {"population": "Rodents with diet-induced obesity (high-fat or Western diet)", "intervention": "Carotenoids (e.g. astaxanthin, fucoxanthin, lycopene, lutein, beta-carotene)",
          "exclusion_criteria": "Review articles\nStudies in humans\nCell culture only\nConference protocol or study protocol"}
CASES_D = [
    ("O", "Fucoxanthin suppresses weight gain", "C57BL/6J mice were fed a high-fat diet with or without fucoxanthin for 8 weeks. Epididymal fat mass and plasma leptin were lower with fucoxanthin."),
    ("O", "Tomato oleoresin and hepatic steatosis", "Rats consuming a 60% kcal fat diet were given tomato oleoresin standardized to lycopene. Liver triglycerides fell by one third."),
    ("O", "Xanthophyll-rich marigold extract in obese mice", "Mice made obese with a Western diet received marigold extract containing lutein and zeaxanthin. Glucose tolerance was unchanged."),
    ("O", "Retinal protection by a red pigment from Haematococcus", "Obese mice on a high-fat diet were supplemented with Haematococcus pluvialis extract rich in astaxanthin. Retinal inflammation was attenuated."),
    ("O", "Gut microbiota and beta-carotene", "High-fat-fed Sprague-Dawley rats received beta-carotene by gavage for ten weeks. Cecal short-chain fatty acids increased."),
    ("O", "Bacterioruberin from halophilic archaea reduces adiposity", "The C50 carotenoid bacterioruberin was administered orally to mice with obesity induced by a high-fat diet. Adipocyte size was reduced."),
    ("O", "Apo-10'-lycopenoic acid and inflammation", "Mice fed a high-fat diet were supplemented with a lycopene metabolite, apo-10'-lycopenoic acid. Hepatic SIRT1 activity rose."),
    ("X", "Astaxanthin in overweight adults", "Twenty-three overweight adults took 5 or 20 mg astaxanthin daily for three weeks. Plasma isoprostanes declined."),
    ("X", "Fucoxanthin in 3T3-L1 adipocytes", "3T3-L1 preadipocytes were differentiated in the presence of fucoxanthin. Lipid accumulation decreased in a dose-dependent manner."),
    ("X", "Resveratrol and high-fat diet", "Mice on a high-fat diet received resveratrol for 12 weeks. Insulin sensitivity improved."),
    ("X", "Lycopene and prostate tumors", "Nude mice bearing prostate cancer xenografts were fed lycopene. Tumor volume was reduced. Animals received standard chow."),
    ("X", "Carotenoids and obesity: current knowledge", "In this review we discuss how dietary carotenoids influence adipose tissue biology in animals and humans."),
    ("X", "Carotenoid content of maize lines", "Beta-carotene and lutein were quantified in 200 maize inbred lines by HPLC."),
    ("X", "Sleeve gastrectomy in obese rats", "Rats with diet-induced obesity underwent sleeve gastrectomy or sham surgery. Food intake was recorded for 60 days."),
    ("X", "Serum carotenoids and metabolic syndrome", "Serum carotenoid concentrations were inversely associated with metabolic syndrome in a cross-sectional survey of 4,500 adults."),
    ("X", "Astaxanthin and exercise endurance", "Lean mice fed standard chow received astaxanthin and swam to exhaustion. Time to fatigue was prolonged."),
    ("X", "Dietary salt and blood pressure", "Dahl salt-sensitive rats were fed 8% sodium chloride for four weeks and blood pressure was measured by telemetry."),
    ("X", "Carotenoid pigmentation in salmon", "Atlantic salmon were fed diets with canthaxanthin or astaxanthin and flesh color was scored."),
    ("X", "Bariatric outcomes registry", "Data from a national registry of bariatric surgery were analyzed for complications."),
    ("X", "High-fat diet alters hepatic clock genes", "Mice fed a high-fat diet showed phase shifts in hepatic clock gene expression. No supplement was tested."),
]
SETS = {"A": (PICO, CASES), "B": (PICO_B, CASES_B), "C": (PICO_C, CASES_C), "D": (PICO_D, CASES_D)}


def bench(model: str, name: str) -> dict:
    pico, cases = SETS[name]
    excl, t0, rows = A.exclusion_items(pico["exclusion_criteria"]), time.time(), []
    for truth, title, abstract in cases:
        d = A.judge(title, abstract, pico, excl, model)
        rows.append((truth, (d or {"decision": "실패"})["decision"], title, (d or {}).get("criterion", ""), (d or {}).get("reason", "")))
    n = lambda t, p: sum(r[0] == t and r[1] == p for r in rows)  # noqa: E731
    print(f"\n== {model} {name}")
    for r in rows:
        if r[0] != r[1]:
            print("  ", *r, sep=" | ")
    no, nx = sum(r[0] == "O" for r in rows), sum(r[0] == "X" for r in rows)
    return {"세트": name, "model": model, f"적격 {no}편": f"O {n('O', 'O')} · ? {n('O', '?')} · 잘못 제외 {n('O', 'X')}",
            f"부적격 {nx}편": f"X {n('X', 'X')} · ? {n('X', '?')} · 잘못 포함 {n('X', 'O')}",
            "실패": sum(r[1] == "실패" for r in rows), "초/편": round((time.time() - t0) / len(cases), 1)}


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a in SETS] or list(SETS)
    for m in [a for a in sys.argv[1:] if a not in SETS]:
        for name in names:
            print("::notice::" + " / ".join(f"{k}: {v}" for k, v in bench(m, name).items()), flush=True)
