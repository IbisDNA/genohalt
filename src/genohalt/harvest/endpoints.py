"""Deterministic canonical endpoint extraction and disjoint distractor bank (GenoHalt v0.4).

Extracts a clean, concise canonical endpoint string (2-8 words, e.g. "type 2 diabetes",
"Crohn's disease", "coronary artery disease") per (pmcid, table_id) strictly from:
  1. GWAS Catalog DISEASE/TRAIT (when PMID is seeded in gwas_v2),
  2. JATS <article-title>,
  3. table <caption>.

Never falls back to "the reported phenotype". Articles whose endpoint cannot be extracted
cleanly and assigned to a verified biomedical family are rejected.

Distractor endpoints for hard present-variant NOT_ENOUGH_INFO items are drawn from a
controlled family-tagged bank using strict pairwise disjointness (disjoint families,
non-conflicting families, zero shared distinctive lexical tokens, and absent from the
target paper's title/captions/passages).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

BANNED_PLACEHOLDER = "the reported phenotype"
MIN_WORDS = 2
MAX_WORDS = 8

# Multi-label biomedical disease/trait family patterns.
# An endpoint may belong to multiple families (e.g. "type 1 diabetes" -> metabolic_endocrine
# + autoimmune_inflammatory; "diabetic nephropathy" -> metabolic_endocrine + renal_urological).
FAMILY_PATTERNS: dict[str, re.Pattern[str]] = {
    "cardiovascular": re.compile(
        r"\b(?:coronary artery|coronary heart|myocardial infarction|ischemic heart|ischaemic heart|"
        r"heart failure|atrial fibrillation|hypertension|hypertensive|blood pressure|systolic|"
        r"diastolic|pulse pressure|atheroscleros\w*|carotid|aneurysm|peripheral arter\w*|"
        r"cardiomyopath\w*|cardiovascular|angina|arrhythmia|sudden cardiac|heart disease|"
        r"coronary disease|congenital heart|aortic|mitral|calcific aortic|cardiomegaly|"
        r"venous thromboembol\w*|deep vein thrombosis|pulmonary embolism|venous thrombosis|"
        r"thrombosis|thromboembol\w*|electrocardiograph\w*|qt interval|pr interval|qrs|"
        r"coronary calcium|intima[- ]media|myocardial|stroke|ischemic stroke|ischaemic stroke|"
        r"hemorrhagic stroke|intracerebral hemorrhage|cerebrovascular|subarachnoid hemorrhage|"
        r"orthostatic hypotension|hypotension|"
        r"acute coronary|coronary stenosis|arterial stiffness|restenosis|myocarditis|"
        r"endocarditis|varicose vein\w*|preeclampsia|pre-eclampsia)\b",
        re.I,
    ),
    "metabolic_endocrine": re.compile(
        r"\b(?:type [12] diabetes|diabetes mellitus|gestational diabetes|diabetic|glycemi\w*|"
        r"glycaemi\w*|fasting glucose|blood glucose|serum glucose|plasma glucose|insulin|"
        r"hba1c|glycated hemoglobin|glycated haemoglobin|hemoglobin a1c|homa[- ]ir|"
        r"metabolic syndrome|dyslipid\w*|hyperlipid\w*|hypercholesterol\w*|cholesterol|"
        r"\bldl\b|\bhdl\b|triglyceride\w*|lipoprotein\w*|apolipoprotein\w*|lipid\b|lipids\b|"
        r"adiponectin|leptin|thyroid\w*|hypothyroid\w*|hyperthyroid\w*|graves|hashimoto|"
        r"goiter|goitre|polycystic ovar\w*|\bpcos\b|fatty liver|\bnafld\b|\bnash\b|"
        r"steatohepatitis|steatosis|gout|uric acid|hyperuricemi\w*|serum urate|urate levels?|"
        r"metabolic disease|hyperparathyroid\w*|adrenal|cushing|vitamin d|serum calcium|"
        r"fatty acid\w*|homocysteine|bilirubin|metabolic disorder|obesity|obese|adiposity|"
        r"hypertriglycerid\w*|hypoglycemi\w*|acromegaly|phenylketonuria|hemochromatos\w*)\b",
        re.I,
    ),
    "anthropometric": re.compile(
        r"\b(?:body mass index|\bbmi\b|waist[- ]to[- ]hip|waist circumference|hip circumference|"
        r"body height|adult height|standing height|body fat|fat mass|lean mass|birth weight|"
        r"birth length|head circumference|overweight|obesity|obese|adiposity|anthropometric|"
        r"weight gain|weight loss|body composition|visceral fat|subcutaneous fat)\b",
        re.I,
    ),
    "autoimmune_inflammatory": re.compile(
        r"\b(?:crohn'?s?|ulcerative colitis|inflammatory bowel|\bibd\b|rheumatoid arthritis|"
        r"systemic lupus|\bsle\b|lupus erythematosus|lupus nephritis|ankylosing spondylitis|"
        r"axial spondyloarthritis|psoriasis|psoriatic|celiac|coeliac|sj[oö]gren'?s?|"
        r"systemic sclerosis|scleroderma|vitiligo|alopecia areata|multiple sclerosis|"
        r"myasthenia gravis|autoimmune|type 1 diabetes|graves'? disease|hashimoto'?s?|"
        r"juvenile idiopathic arthritis|vasculitis|beh[cç]et'?s?|kawasaki|sarcoidosis|"
        r"pemphigus|dermatomyositis|polymyositis|primary biliary cholangitis|"
        r"primary sclerosing cholangitis|iga nephropathy|autoimmunity|giant cell arteritis|"
        r"takayasu|guillain[- ]barr[eé]|antiphospholipid|addison'?s? disease|"
        r"idiopathic thrombocytopenic|uveitis|familial mediterranean fever)\b",
        re.I,
    ),
    "oncology_solid": re.compile(
        r"\b(?:cancer\w*|carcinoma\w*|tumor\w*|tumour\w*|neoplasm\w*|adenocarcinoma\w*|"
        r"sarcoma\w*|melanoma\w*|glioma\w*|glioblastoma\w*|meningioma\w*|neuroblastoma\w*|"
        r"hepatoma\w*|retinoblastoma\w*|mesothelioma\w*|medulloblastoma\w*|blastoma\w*|"
        r"malignan\w*|osteosarcoma\w*|cholangiocarcinoma\w*|squamous cell|basal cell|"
        r"clear cell|renal cell|hepatocellular|colorectal|pancreatic ductal|triple[- ]negative|"
        r"prostate cancer|breast cancer|breast density|mammographic density|"
        r"lung cancer|gastric cancer|ovarian cancer|"
        r"endometrial cancer|cervical cancer|bladder cancer|thyroid cancer|esophageal cancer|"
        r"oesophageal cancer|nasopharyngeal|papillary thyroid|oral cancer|laryngeal cancer|"
        r"pharyngeal cancer|testicular cancer|gallbladder cancer|skin cancer|brain cancer|"
        r"colon cancer|rectal cancer|liver cancer|kidney cancer|head and neck|stomach cancer|"
        r"non[- ]small cell lung|small cell lung|colorectal adenoma|adenoma\w*|"
        r"leiomyoma\w*|uterine fibroid\w*|barrett'?s? esophagus|neuroendocrine|pheochromocytoma)\b",
        re.I,
    ),
    "hematologic": re.compile(
        r"\b(?:leukemi\w*|leukaemi\w*|lymphoma\w*|myeloma\w*|hodgkin'?s?|myelodysplastic|"
        r"myeloproliferative|anemi\w*|anaemi\w*|hemoglobin|haemoglobin|platelet\w*|"
        r"thrombocythemia|thrombocytopenia|thalassemi\w*|sickle cell|hemophilia|haemophilia|"
        r"coagulation|factor viii|factor ix|von willebrand|leukocyte\w*|neutrophil\w*|"
        r"lymphocyte\w*|eosinophil\w*|basophil\w*|monocyte\w*|erythrocyte\w*|hematocrit|"
        r"red blood cell|white blood cell|mean corpuscular|reticulocyte\w*|ferritin|"
        r"serum iron|iron deficiency|transferrin|hemochromatos\w*|hematologic\w*|"
        r"haematologic\w*|myeloid|lymphoblastic|b[- ]cell|t[- ]cell|erythropoiet\w*)\b",
        re.I,
    ),
    "neurological": re.compile(
        r"\b(?:alzheimer'?s?|parkinson'?s?|dementia|epileps\w*|seizure\w*|migraine\w*|"
        r"amyotrophic lateral sclerosis|\bals\b|neuropath\w*|huntington'?s?|essential tremor|"
        r"dystonia|ataxia|restless legs|narcoleps\w*|multiple sclerosis|brain volume|"
        r"cortical thickness|hippocampal|cognitive|executive function|processing speed|"
        r"amyloid|tau protein|lewy body|frontotemporal|stroke|ischemic stroke|ischaemic stroke|"
        r"hemorrhagic stroke|intracerebral hemorrhage|cerebrovascular|subarachnoid hemorrhage|"
        r"cerebral palsy|neural tube|spina bifida|neurodegenerat\w*|hydrocephalus|"
        r"trigeminal neuralgia|cluster headache|myasthenia gravis|bell'?s? palsy|"
        r"peripheral nerve|neurological|white matter)\b",
        re.I,
    ),
    "psychiatric_behavioral": re.compile(
        r"\b(?:schizophrenia|bipolar|major depress\w*|depressive disorder|depression|"
        r"anxiety disorder|generalized anxiety|panic disorder|obsessive[- ]compulsive|\bocd\b|"
        r"post[- ]traumatic stress|\bptsd\b|\badhd\b|attention[- ]deficit|autism|autistic|"
        r"\basd\b|anorexia|bulimia|eating disorder|substance use|alcohol dependence|"
        r"alcohol use|nicotine|smoking initiation|smoking cessation|cannabis|opioid|"
        r"cocaine|heroin|insomnia|sleep duration|chronotype|morningness|neuroticism|"
        r"mood disorder|suicid\w*|tourette'?s?|psychotic|psychosis|conduct disorder|"
        r"antisocial|borderline personality|educational attainment|risk tolerance|"
        r"cognitive performance|intelligence|well[- ]being|happiness|loneliness|"
        r"depressive symptoms|behavioral|behavioural|internalizing|externalizing)\b",
        re.I,
    ),
    "respiratory": re.compile(
        r"\b(?:asthma|copd|chronic obstructive pulmonary|pulmonary fibrosis|idiopathic pulmonary|"
        r"emphysema|bronchiectas\w*|lung function|\bfev1\b|\bfvc\b|peak expiratory|"
        r"allergic rhinitis|hay fever|rhinosinusitis|sleep apnea|sleep apnoea|obstructive sleep|"
        r"pneumonia|acute respiratory distress|\bards\b|tuberculosis|cystic fibrosis|"
        r"pulmonary arterial hypertension|pulmonary hypertension|bronchitis|interstitial lung|"
        r"airway hyperresponsiveness|wheez\w*|chronic cough|covid[- ]19|sars[- ]cov[- ]2|"
        r"respiratory infection|respiratory syncytial|respiratory failure|sarcoidosis)\b",
        re.I,
    ),
    "renal_urological": re.compile(
        r"\b(?:chronic kidney|\bckd\b|renal disease|kidney disease|diabetic nephropathy|"
        r"nephropath\w*|iga nephropathy|glomerulonephritis|lupus nephritis|nephrotic|"
        r"end[- ]stage renal|\besrd\b|end[- ]stage kidney|\begfr\b|glomerular filtration|"
        r"serum creatinine|creatinine|albuminuria|proteinuria|microalbuminuria|kidney function|"
        r"renal function|kidney failure|acute kidney injury|polycystic kidney|"
        r"nephrolithiasis|urolithiasis|kidney stone\w*|renal stone\w*|urinary tract|"
        r"urinary incontinence|bladder dysfunction|benign prostatic hyperplasia|\bbph\b|"
        r"prostatic hyperplasia|renal transplant|kidney transplant|cystatin c|blood urea)\b",
        re.I,
    ),
    "gastrointestinal_hepatic": re.compile(
        r"\b(?:crohn'?s?|ulcerative colitis|inflammatory bowel|\bibd\b|irritable bowel|\bibs\b|"
        r"liver disease|hepatic|cirrhosis|hepatitis|biliary|cholangitis|pancreatitis|"
        r"gallstone\w*|cholelithiasis|gastroesophageal reflux|\bgerd\b|acid reflux|"
        r"barrett'?s?|peptic ulcer|gastric ulcer|duodenal ulcer|diverticul\w*|mucosal atrophy|"
        r"fatty liver|\bnafld\b|\bnash\b|steatohepatitis|steatosis|liver fibrosis|"
        r"liver enzyme\w*|alanine aminotransferase|aspartate aminotransferase|"
        r"gamma[- ]glutamyl|alkaline phosphatase|bilirubin|celiac|coeliac|dyspepsia|"
        r"appendicitis|gastritis|esophagitis|colorectal|bowel disease|stool|gut microbiome|"
        r"gastrointestinal|non[- ]alcoholic fatty)\b",
        re.I,
    ),
    "musculoskeletal": re.compile(
        r"\b(?:osteoporosis|osteoporotic|bone mineral density|\bbmd\b|bone density|fracture\w*|"
        r"hip fracture|vertebral fracture|osteoarthritis|knee osteoarthritis|hip osteoarthritis|"
        r"rheumatoid arthritis|ankylosing spondylitis|gout|disc degeneration|intervertebral disc|"
        r"lumbar disc|scoliosis|sarcopenia|muscle mass|grip strength|hand grip|muscle strength|"
        r"dupuytren'?s?|frozen shoulder|rotator cuff|tendinopath\w*|achilles|acl injury|"
        r"carpal tunnel|paget'?s? disease|osteogenesis|chondrocalcinosis|articular cartilage|"
        r"bone loss|spinal stenosis|juvenile idiopathic arthritis|myopathy|musculoskeletal)\b",
        re.I,
    ),
    "ophthalmic": re.compile(
        r"\b(?:glaucoma|open[- ]angle glaucoma|angle[- ]closure glaucoma|macular degeneration|"
        r"\bamd\b|cataract\w*|myopia|nearsighted\w*|refractive error|hyperopia|astigmatism|"
        r"diabetic retinopathy|retinopathy|keratoconus|corneal thickness|corneal|intraocular pressure|"
        r"optic disc|optic cup|vertical cup|retinal detachment|retinal vein|retinal vessel|"
        r"uveitis|strabismus|amblyopia|dry eye|fuchs|exfoliation syndrome|pseudoexfoliation|"
        r"visual acuity|age[- ]related macular|ocular|eye disease)\b",
        re.I,
    ),
    "dermatologic": re.compile(
        r"\b(?:psoriasis|psoriatic|atopic dermatitis|eczema|contact dermatitis|vitiligo|"
        r"alopecia|androgenetic alopecia|hair loss|balding|acne|rosacea|hidradenitis|"
        r"pemphigus|urticaria|keloid|skin aging|skin pigmentation|pigmentation|freckling|"
        r"tanning|hair color|hair colour|eye color|eye colour|melanoma|basal cell carcinoma|"
        r"squamous cell carcinoma|seborrheic|ichthyosis|erythema|dermatitis|cutaneou\w*|"
        r"skin disease|skin cancer|lichen planus|wound healing|onychomycosis)\b",
        re.I,
    ),
    "reproductive_obstetric": re.compile(
        r"\b(?:endometriosis|uterine fibroid\w*|leiomyoma\w*|polycystic ovar\w*|\bpcos\b|"
        r"preeclampsia|pre-eclampsia|eclampsia|gestational diabetes|preterm birth|"
        r"premature birth|spontaneous preterm|birth weight|miscarriage|pregnancy loss|"
        r"recurrent pregnancy|infertility|male infertility|female infertility|azoospermia|"
        r"oligospermia|menopause|age at menopause|menarche|age at menarche|ovarian reserve|"
        r"placental|cesarean|gestational hypertension|postpartum|stillbirth|hyperemesis|"
        r"cryptorchidism|hypospadias|erectile dysfunction|reproductive|obstetric)\b",
        re.I,
    ),
    "infectious_immune": re.compile(
        r"\b(?:covid[- ]19|sars[- ]cov[- ]2|coronavirus|influenza|hiv|aids|hepatitis [abcde]|"
        r"\bhbv\b|\bhcv\b|malaria|tuberculosis|sepsis|septic shock|meningitis|dengue|"
        r"leprosy|typhoid|herpes|epstein[- ]barr|\bebv\b|cytomegalovirus|\bcmv\b|\bhpv\b|"
        r"human papillomavirus|pneumonia|bacteremia|bacterial infection|viral infection|"
        r"fungal infection|helminth|chagas|leishmaniasis|schistosomiasis|zika|ebola|"
        r"syphilis|chlamydia|gonorrhea|helicobacter pylori|periodontitis|vaccine response|"
        r"c[- ]reactive protein|\bcrp\b|interleukin|cytokine|immunoglobulin|\bige\b|\bigg\b|"
        r"\biga\b|tumor necrosis factor|tnf[- ]alpha|allergic sensitization|allergy|atopy|"
        r"food allergy|peanut allergy|drug hypersensitivity|stevens[- ]johnson|"
        r"toxic epidermal necrolysis|infectious|infection susceptibility|immune response|"
        r"complement component|lymphocyte count|leukocyte count)\b",
        re.I,
    ),
    "dental_oral": re.compile(
        r"\b(?:periodontitis|periodontal|dental caries|tooth decay|tooth loss|edentulism|"
        r"cleft lip|cleft palate|orofacial cleft|nonsyndromic cleft|oral lichen planus|"
        r"apical periodontitis|gingivitis|malocclusion|root resorption|bruxism|temporomandibular|"
        r"oral health|dental|caries|periodont\w*)\b",
        re.I,
    ),
    "otolaryngologic": re.compile(
        r"\b(?:hearing loss|sensorineural hearing|age[- ]related hearing|deafness|tinnitus|"
        r"otosclerosis|meniere'?s?|otitis media|chronic otitis|allergic rhinitis|nasal polyp\w*|"
        r"chronic rhinosinusitis|sinusitis|vertigo|vestibular|laryngitis|tonsillitis|"
        r"vocal fold|anosmia|olfactory|sudden deafness|noise[- ]induced hearing)\b",
        re.I,
    ),
    "aging_longevity": re.compile(
        r"\b(?:longevity|lifespan|healthspan|extreme longevity|parental lifespan|telomere length|"
        r"leukocyte telomere|epigenetic age|biological age|frailty|healthy aging|healthy ageing|"
        r"age[- ]related decline|centenarian|accelerated aging|aging trait|survival time)\b",
        re.I,
    ),
    "pharmacogenomic": re.compile(
        r"\b(?:drug response|warfarin dose|clopidogrel|statin|myopathy|cisplatin|"
        r"methotrexate|tamoxifen|chemotherapy[- ]induced|drug[- ]induced liver|"
        r"adverse drug|drug toxicity|treatment response|antipsychotic|antidepressant response|"
        r"aspirin resistance|metformin response|insulin response|opioid dose|radiation toxicity|"
        r"hypersensitivity reaction|drug metabolism|pharmacokinet\w*|pharmacogenom\w*|"
        r"antiepileptic\w*|drug responsiveness)\b",
        re.I,
    ),
}

# Pairs of distinct families that share clinical/pathophysiologic overlap and must NEVER
# be paired as distractors for hard present-variant NOT_ENOUGH_INFO items.
CONFLICTING_FAMILY_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(pair)
    for pair in [
        ("cardiovascular", "metabolic_endocrine"),       # cardiometabolic overlap (e.g. BP vs lipids/T2D)
        ("cardiovascular", "renal_urological"),          # hypertension / cardiorenal
        ("cardiovascular", "neurological"),              # stroke / cerebrovascular
        ("cardiovascular", "reproductive_obstetric"),    # preeclampsia / gestational HTN
        ("metabolic_endocrine", "anthropometric"),       # BMI / obesity / T2D
        ("metabolic_endocrine", "gastrointestinal_hepatic"),  # NAFLD / bilirubin / liver enzymes
        ("metabolic_endocrine", "renal_urological"),     # diabetic nephropathy / urate
        ("metabolic_endocrine", "reproductive_obstetric"),  # PCOS / gestational diabetes
        ("oncology_solid", "hematologic"),               # cancer vs leukemia/lymphoma
        ("autoimmune_inflammatory", "dermatologic"),     # psoriasis / vitiligo / alopecia / eczema
        ("autoimmune_inflammatory", "musculoskeletal"),  # RA / AS / JIA
        ("autoimmune_inflammatory", "gastrointestinal_hepatic"),  # IBD / Crohn / UC / celiac / PBC
        ("autoimmune_inflammatory", "infectious_immune"),  # immune biomarkers / inflammation
        ("autoimmune_inflammatory", "ophthalmic"),       # uveitis
        ("neurological", "psychiatric_behavioral"),      # neuropsychiatric / cognition
        ("respiratory", "infectious_immune"),            # COVID / pneumonia / TB / allergy
        ("respiratory", "otolaryngologic"),              # rhinitis / sinusitis
        ("hematologic", "infectious_immune"),            # leukocyte / lymphocyte / immune counts
        ("oncology_solid", "pharmacogenomic"),           # chemotherapy toxicity / drug response
        ("dermatologic", "infectious_immune"),           # drug hypersensitivity / SJS / atopy
        ("dermatologic", "respiratory"),                 # atopic march: eczema / asthma
        ("aging_longevity", "cardiovascular"),           # lifespan / cardiovascular mortality
        ("aging_longevity", "neurological"),             # age-related decline / dementia
    ]
)

# Stopwords and generic biomedical words ignored when checking lexical disjointness between endpoints,
# OR forbidden inside standalone canonical endpoints.
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "for", "from", "in",
    "into", "is", "it", "of", "on", "or", "per", "than", "that", "the", "their", "these",
    "this", "those", "to", "upon", "via", "vs", "versus", "was", "were", "with", "within",
    "without", "not", "no", "non", "type", "level", "levels", "disease", "disorder",
    "syndrome", "condition", "risk", "susceptibility", "rate", "rates", "score", "index",
    "ratio", "count", "counts", "concentration", "concentrations", "status", "trait",
    "traits", "phenotype", "phenotypes", "factor", "factors", "volume", "mass", "size",
    "age", "onset", "late", "early", "primary", "secondary", "chronic", "acute", "severe",
    "mild", "moderate", "total", "adult", "childhood", "pediatric", "paediatric", "familial",
    "idiopathic", "essential", "hereditary", "congenital", "spontaneous", "advanced",
    "major", "minor", "general", "common", "complex", "related", "associated", "induced",
    "specific", "human", "mean", "high", "low", "positive", "negative", "serum", "plasma",
    "blood", "circulating", "urinary", "cell", "cells",
})

# Words that disqualify a candidate string as a noisy fragment rather than a clean endpoint.
_BAD_ENDPOINT_RE = re.compile(
    r"\b(?:rs[1-9]\d*|polymorphisms?|snps?|variants?|alleles?|genotypes?|haplotypes?|"
    r"genes?|loci|locus|chromosom\w*|mutations?|exons?|introns?|promoters?|microRNA|mirna|lncrna|"
    r"gwas|genome[- ]wide|meta[- ]analysis|case[- ]control|cohort|cohorts|biobank|ukb|"
    r"study|studies|analysis|analyses|regression|association|associations|associated|"
    r"relationship|relationships|correlation|correlations|correlate|correlates|"
    r"effect|effects|impact|impacts|role|roles|influence|contribution|mechanism|mechanisms|"
    r"pathway|pathways|model|models|table|tables|figure|figures|supplement\w*|appendix|"
    r"reported|present|current|our|their|these|those|this|whether|between|among|"
    r"chinese|japanese|korean|european|african|caucasian|hispanic|asian|indian|turkish|"
    r"iranian|polish|british|finnish|swedish|danish|german|french|italian|spanish|"
    r"american|brazilian|arab|egyptian|taiwanese|han|uighur|uyghur|mongolian|thai|vietnamese|"
    r"jordanian|pakistani|nigerian|ethiopian|kenyan|ghanaian|moroccan|tunisian|algerian|"
    r"saudi|qatari|emirati|israeli|lebanese|malaysian|indonesian|filipino|singaporean|"
    r"mexican|colombian|chilean|argentinian|peruvian|canadian|australian|scottish|irish|"
    r"dutch|belgian|swiss|austrian|norwegian|portuguese|greek|hungarian|czech|romanian|"
    r"ukrainian|russian|serbian|croatian|nordic|scandinavian|mediterranean|"
    r"participants?|subjects?|individuals?|patients?|cases|controls?|probands?|cohorts?|"
    r"odds|hazard|relative|confidence|interval|p[- ]?value|bonferroni|mendelian|"
    r"randomization|randomisation|polygenic|prs|grs|heritability|pleiotrop\w*|"
    r"prediction|diagnostic|biomarkers?|markers?|screening|sequencing|array|chip|"
    r"expression|methylation|transcriptom\w*|proteom\w*|metabolom\w*|eqtl|pqtl|mqtl|"
    r"et\s+al|multiple\s+traits|all\s+traits|other\s+traits|medication\s+use|"
    r"unknown|unspecified|unadjusted|adjusted|multivariate|univariate|stratified|"
    r"overall|combined|pooled|subgroup|subgroups|clinical|genetic|genomic|molecular|"
    r"single[- ]nucleotide|nucleotide|sequence|sequencing|coverage|density\s+of\s+snps|"
    r"sample\s+size|hardy[- ]weinberg|linkage|disequilibrium|haplotype|copy\s+number|cnv|vntr|"
    r"questionnaire|interview|self[- ]reported|hospital\w*|register|registry|database|"
    r"systematic\s+review|review|protocol|validation|replication|discovery|fine[- ]mapping|"
    r"interaction|interactions|epistasis|gxe|gxg|enrichment|annotation|functional|"
    r"survival\s+analysis|survival\s+of|time\s+to|length\s+of|number\s+of|history\s+of|family\s+history|"
    r"million\s+veteran|veteran\s+program|analytic|per\s+se|with\s+and\s+without|based\s+on|"
    r"but\s+not|for\s+each|potential\s+link|and\s+its|subsequent|trajectory|prevalence|"
    r"improving|validating|protection\s+against|protective\s+against|resistance\s+to|response\s+to|and\s+in|icd\s*\d+|"
    r"group|receptor|chain|region|burden|alone\s+and|apoe|e4\+|intake|mets[- ]ir|"
    r"non[- ]invasive|sibling|estimation\s+of|adult\s+chronic|youth\s+depression)\b",
    re.I,
)

# Forbidden trailing/leading single words that indicate truncation or modifier fragments.
_BAD_EDGE_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "during", "following",
    "for", "from", "in", "including", "into", "is", "near", "not", "no", "of", "on", "or",
    "other", "over", "per", "since", "than", "that", "the", "their", "these", "this",
    "those", "through", "to", "under", "upon", "using", "via", "vs", "versus", "was",
    "were", "when", "where", "which", "while", "who", "with", "within", "without",
    "susceptibility", "predisposition", "risk", "risks", "status", "occurrence",
    "development", "incidence", "prevalence", "presence", "absence", "progression",
    "severity", "outcome", "outcomes", "response", "sensitivity",
    "association", "associations", "trait", "traits", "phenotype", "phenotypes",
    "related", "associated", "specific", "dependent", "independent", "positive",
    "negative", "high", "low", "higher", "lower", "increased", "decreased", "elevated",
    "reduced", "based", "driven", "mediated", "caused", "derived", "measured",
})

# Trailing-only disqualifiers (valid as leading modifiers, e.g. "diabetic retinopathy").
_BAD_TRAILING_WORDS = frozenset({
    "epileptic", "diabetic", "asthmatic", "hypertensive", "obese", "pregnant", "elderly",
    "affected", "untreated", "treated", "healthy", "normotensive", "hospitalized",
    "responsiveness", "drug", "drugs",
    "defined", "classified", "stratified", "adjusted", "estimated",
})

_BAD_CHARS_RE = re.compile(r"[,:;|=<>%[\]{}?!*†‡§¶^~`@#\\/\"]")

# Known canonical casing restorations for eponyms and acronyms.
_CANONICAL_CASING: dict[str, str] = {
    "crohn's": "Crohn's",
    "crohns": "Crohn's",
    "parkinson's": "Parkinson's",
    "parkinsons": "Parkinson's",
    "alzheimer's": "Alzheimer's",
    "alzheimers": "Alzheimer's",
    "huntington's": "Huntington's",
    "graves'": "Graves'",
    "graves": "Graves'",
    "hashimoto's": "Hashimoto's",
    "sjögren's": "Sjögren's",
    "sjogren's": "Sjögren's",
    "hodgkin's": "Hodgkin's",
    "barrett's": "Barrett's",
    "dupuytren's": "Dupuytren's",
    "paget's": "Paget's",
    "behçet's": "Behçet's",
    "behcet's": "Behçet's",
    "tourette's": "Tourette's",
    "meniere's": "Meniere's",
    "addison's": "Addison's",
    "cushing's": "Cushing's",
    "bell's": "Bell's",
    "kawasaki": "Kawasaki",
    "lewy": "Lewy",
    "ldl": "LDL",
    "hdl": "HDL",
    "vldl": "VLDL",
    "bmi": "BMI",
    "bmd": "BMD",
    "ckd": "CKD",
    "copd": "COPD",
    "cad": "CAD",
    "chd": "CHD",
    "t2d": "T2D",
    "t1d": "T1D",
    "ibd": "IBD",
    "ibs": "IBS",
    "sle": "SLE",
    "amd": "AMD",
    "pcos": "PCOS",
    "nafld": "NAFLD",
    "nash": "NASH",
    "gerd": "GERD",
    "als": "ALS",
    "adhd": "ADHD",
    "ocd": "OCD",
    "ptsd": "PTSD",
    "asd": "ASD",
    "ipf": "IPF",
    "iga": "IgA",
    "ige": "IgE",
    "igg": "IgG",
    "hba1c": "HbA1c",
    "egfr": "eGFR",
    "fev1": "FEV1",
    "fvc": "FVC",
    "esrd": "ESRD",
    "bph": "BPH",
    "vte": "VTE",
    "dvt": "DVT",
    "crp": "CRP",
    "covid-19": "COVID-19",
    "sars-cov-2": "SARS-CoV-2",
    "hiv": "HIV",
    "hbv": "HBV",
    "hcv": "HCV",
    "hpv": "HPV",
    "ebv": "EBV",
    "cmv": "CMV",
    "hla": "HLA",
    "tnf-alpha": "TNF-alpha",
    "ii": "II",
    "iii": "III",
    "iv": "IV",
    "non-hodgkin's": "non-Hodgkin's",
    "non-hodgkin": "non-Hodgkin",
    "waldenström": "Waldenström",
    "wolff-parkinson-white": "Wolff-Parkinson-White",
    "type i": "type I",
    "type ii": "type II",
}

_UK_TO_US_RE: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bhaemorrhag", re.I), "hemorrhag"),
    (re.compile(r"\btumour", re.I), "tumor"),
    (re.compile(r"\boesophag", re.I), "esophag"),
    (re.compile(r"\bleukaemi", re.I), "leukemi"),
    (re.compile(r"\banaemi", re.I), "anemi"),
    (re.compile(r"\bcoeliac", re.I), "celiac"),
    (re.compile(r"\bischaemi", re.I), "ischemi"),
    (re.compile(r"\bpaediatric", re.I), "pediatric"),
    (re.compile(r"\bhaemoglobin", re.I), "hemoglobin"),
    (re.compile(r"\bapnoea", re.I), "apnea"),
    (re.compile(r"\bglycaemi", re.I), "glycemi"),
    (re.compile(r"\bhaematolog", re.I), "hematolog"),
    (re.compile(r"\bnon-alcoholic\b", re.I), "nonalcoholic"),
)

# Ordered regex patterns to extract candidate endpoint phrases from titles & table captions.
_TITLE_CAPTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "risk of <EP> in/among/..." or "susceptibility to <EP>"
    re.compile(
        r"\b(?:increased\s+risk\s+of|reduced\s+risk\s+of|risk\s+(?:of|for)|susceptibility\s+to|"
        r"predisposition\s+to|genetic\s+liability\s+to|liability\s+to|development\s+of|"
        r"progression\s+of|severity\s+of|recurrence\s+of|prognosis\s+(?:of|in)|"
        r"survival\s+in|mortality\s+in|outcomes?\s+(?:in|following)|patients?\s+with|women\s+with|men\s+with|"
        r"children\s+with|adults\s+with|subjects?\s+with|individuals?\s+with|"
        r"biomarkers?\s+(?:for|of)|variants?\s+(?:for|of)|loci\s+for|promote|promotes|"
        r"impact\s+of\s+[^.;:]{1,60}?\s+on|influence\s+of\s+[^.;:]{1,60}?\s+on|"
        r"effect\s+of\s+[^.;:]{1,60}?\s+on|role\s+of\s+[^.;:]{1,60}?\s+in|"
        r"interactions?\s+of\s+[^.;:]{1,80}?\s+on)\s+"
        r"(?:developing\s+)?([A-Za-z][A-Za-z0-9'’\- ]{3,90}?)"
        r"(?=\s*(?:\bin\b|\bamong\b|\bacross\b|\busing\b|\bby\b|\baccording\b|\bstratified\b|"
        r"\bfrom\b|\bafter\b|\bbefore\b|\bduring\b|\bwith\b|\bthrough\b|\bvia\b|\bas\b|"
        r"\bwho\b|\bcompared\b|\bversus\b|\bvs\.?\b|\band\b\s+(?:its|other|related|subsequent|all)\b|"
        r"\bfor\b|\binfluence\b|\bpredict\b|[:,;.\(\)]|$))",
        re.I,
    ),
    # "association(s) with/between ... and <EP>"
    re.compile(
        r"\b(?:associations?\s+(?:of\s+[^.;:]{1,90}?\s+)?with|associated\s+with|"
        r"linked\s+to|confer(?:s|ring)?\s+(?:risk\s+for|susceptibility\s+to)|"
        r"relationship\s+between\s+[^.;:]{1,90}?\s+and|correlation\s+between\s+[^.;:]{1,90}?\s+and|"
        r"meta[- ]analysis\s+of\s+[^.;:]{0,60}?\bin|genome[- ]wide\s+association\s+study\s+(?:of|for|in)|"
        r"gwas\s+(?:of|for|in)|genetics?\s+of|genetic\s+architecture\s+of|"
        r"genetic\s+basis\s+of|genetic\s+determinants?\s+of)\s+"
        r"(?:the\s+risk\s+of\s+|susceptibility\s+to\s+|developing\s+)?"
        r"([A-Za-z][A-Za-z0-9'’\- ]{3,90}?)"
        r"(?=\s*(?:\bin\b|\bamong\b|\bacross\b|\busing\b|\bby\b|\baccording\b|\bstratified\b|"
        r"\bfrom\b|\bafter\b|\bbefore\b|\bduring\b|\bwith\b|\bthrough\b|\bvia\b|\bwho\b|"
        r"\bcompared\b|\bversus\b|\bvs\.?\b|[:,;.\(\)]|$))",
        re.I,
    ),
    # Leading "<EP>: a genome-wide association study / meta-analysis / ..."
    re.compile(
        r"^\s*(?:table\s+\d+[a-z]?\.?\s*[:.\-–]?\s*)?"
        r"([A-Za-z][A-Za-z0-9'’\- ]{3,70}?)\s*:\s*"
        r"(?:a\s+)?(?:genome[- ]wide|meta[- ]analysis|systematic|case[- ]control|cohort|"
        r"association|genetic|multi[- ]ancestry|cross[- ]ancestry|two[- ]sample)",
        re.I,
    ),
    # Trailing "in <EP>:" before subtitle
    re.compile(
        r"\bin\s+([A-Za-z][A-Za-z0-9'’\- ]{3,65}?)(?=\s*(?:[,:;.\(\)]|\bresults\s+from\b|$))",
        re.I,
    ),
    # Caption "and <EP> risk" / "for <EP>" (handles "9 studied polymorphisms and gestational diabetes mellitus risk"
    # and "Genome-wide association and replication for ease of skin tanning" cleanly!)
    re.compile(
        r"\b(?:and|for)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9'’\- ]{3,65}?)\s+"
        r"(?:risk|susceptibility|patients?|cases?|cohorts?|status|incidence|mortality)\b"
        r"(?=\s*(?:\bin\b|\bamong\b|\bby\b|\band\b|\baccording\b|\bstratified\b|[:,;.\(\)]|$))",
        re.I,
    ),
    re.compile(
        r"\b(?:association\s+and\s+replication\s+for|replication\s+(?:study\s+)?for|"
        r"genome[- ]wide\s+association\s+and\s+replication\s+for)\s+"
        r"(?:the\s+)?([A-Za-z][A-Za-z0-9'’\- ]{3,65}?)"
        r"(?=\s*(?:\bin\b|\bamong\b|\bby\b|\busing\b|[:,;.\(\)]|$))",
        re.I,
    ),
    # Caption "<EP> risk" / "<EP> susceptibility" / "<EP> patients"
    re.compile(
        r"\b([A-Za-z][A-Za-z0-9'’\- ]{3,65}?)\s+"
        r"(?:risk|susceptibility|patients?|cases?|cohorts?|status|incidence|mortality)\b"
        r"(?=\s*(?:\bin\b|\bamong\b|\bby\b|\band\b|\baccording\b|\bstratified\b|[:,;.\(\)]|$))",
        re.I,
    ),
)

_LEADING_STRIP_RE = re.compile(
    r"^(?:the|a|an|both|all|overall|incident|prevalent|self[- ]reported|doctor[- ]diagnosed|"
    r"identified|reported|novel|known|selected|specific|common|"
    r"(?:people|patients|individuals|subjects)\s+with|"
    r"risk\s+(?:of|for)|susceptibility\s+to|presence\s+of|history\s+of|development\s+of|"
    r"progression\s+of|severity\s+of|diagnosis\s+of|table\s+\d+[a-z]?\.?\s*[:.\-–]?|"
    r"summary\s+of|results\s+(?:of|for)|associations?\s+(?:of|with|for)|odds\s+ratios?\s+for)\s+",
    re.I,
)
_TRAILING_STRIP_RE = re.compile(
    r"\s+(?:and\s+(?:the\s+)?risk\s+factors|risk|risks|susceptibility|predisposition|status|occurrence|development|incidence|"
    r"prevalence|mortality|severity|progression|aggressiveness|patients?|cases?|controls?|"
    r"cohorts?|outcomes?|measurements?|values?|levels?\s+of|trait|phenotype|disease\s+risk|"
    r"subtype|subtypes|relapse|survival|responsiveness|"
    r"identified|found|reported|associated|studied|observed|measured|detected|"
    r"defined|classified|stratified|adjusted|estimated)$",
    re.I,
)


def _normalize_whitespace(text: str) -> str:
    s = str(text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    for pat, repl in _UK_TO_US_RE:
        s = pat.sub(repl, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_parentheticals(text: str) -> str:
    # Remove trailing parenthetical qualifiers such as "(PheCode 416)", "(EA)", "(N=1234)", "(discovery)"
    out = re.sub(r"\s*\([^)]{0,80}\)\s*", " ", text)
    return _normalize_whitespace(out)


def _apply_canonical_casing(phrase: str) -> str:
    tokens = phrase.split()
    out: list[str] = []
    for tok in tokens:
        # Preserve hyphenated acronyms/eponyms cleanly
        low = tok.lower()
        if low in _CANONICAL_CASING:
            out.append(_CANONICAL_CASING[low])
        elif "-" in tok and any(p.lower() in _CANONICAL_CASING for p in tok.split("-")):
            parts = [
                _CANONICAL_CASING.get(p.lower(), p.lower())
                for p in tok.split("-")
            ]
            out.append("-".join(parts))
        elif re.fullmatch(r"[A-Z0-9]{2,5}", tok) and tok not in ("IN", "OF", "OR", "AND", "FOR", "THE", "AT", "TO", "BY"):
            # Keep short genuine acronyms like DNA/LDL/HDL/CKD/SLE/CAD/T2D
            out.append(tok)
        elif re.fullmatch(r"[A-Z][a-z]+'s", tok):
            out.append(tok)
        else:
            out.append(low)
    res = " ".join(out)
    # Restore multi-word patterns like "type II"
    res = re.sub(r"\btype i\b", "type I", res)
    res = re.sub(r"\btype ii\b", "type II", res)
    res = re.sub(r"\btype iii\b", "type III", res)
    res = re.sub(r"\bcrohns disease\b", "Crohn's disease", res, flags=re.I)
    res = re.sub(r"\balzheimers disease\b", "Alzheimer's disease", res, flags=re.I)
    res = re.sub(r"\bparkinsons disease\b", "Parkinson's disease", res, flags=re.I)
    return res


def classify_endpoint_families(endpoint: str) -> frozenset[str]:
    """Return all biomedical disease/trait families matching `endpoint`."""
    norm = _normalize_whitespace(endpoint)
    if not norm:
        return frozenset()
    hits = {fam for fam, pat in FAMILY_PATTERNS.items() if pat.search(norm)}
    return frozenset(hits)


def distinctive_tokens(endpoint: str) -> frozenset[str]:
    """Return normalized distinctive lexical tokens (>= 3 chars, non-stopword/generic)."""
    toks = re.findall(r"[a-z0-9]+", endpoint.lower())
    out = set()
    for t in toks:
        if len(t) < 3 or t in _STOPWORDS:
            continue
        # Basic singularization stem for plural/singular collision checks
        stem = t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t
        out.add(stem)
    return frozenset(out)


def normalize_endpoint(raw: str) -> str | None:
    """Normalize a raw GWAS trait or title/caption phrase into a clean 2-8 word canonical endpoint.

    Returns None if the candidate fails length, cleanliness, banned-placeholder, or family checks.
    """
    if not raw:
        return None
    s = _normalize_whitespace(raw)
    s = _strip_parentheticals(s)
    # Strip trailing punctuation and footnote markers
    s = s.strip(" .,:;-–—'\"")
    # Iteratively strip leading filler phrases and trailing generic nouns
    for _ in range(4):
        s_next = _LEADING_STRIP_RE.sub("", s).strip(" .,:;-–—")
        if s_next == s:
            break
        s = s_next
    for _ in range(3):
        s_next = _TRAILING_STRIP_RE.sub("", s).strip(" .,:;-–—")
        if s_next == s:
            break
        s = s_next
    s = _normalize_whitespace(s)
    if not s or s.lower() == BANNED_PLACEHOLDER:
        return None
    if _BAD_CHARS_RE.search(s):
        return None
    # Reject gene-symbol-heavy or numeric-only strings (e.g., "IL6 -174 G/C", "17q21 locus")
    if re.search(r"\b\d+q\d+|\b\d+p\d+", s, re.I):
        return None
    if _BAD_ENDPOINT_RE.search(s):
        return None
    # Reject strings with digits other than known disease/biomarker digits (1, 2, 3, 4, 19, 12, etc.)
    if re.search(r"\b\d{3,}\b", s):
        return None
    tokens = s.split()
    if not (MIN_WORDS <= len(tokens) <= MAX_WORDS):
        return None
    if tokens[0].lower() in _BAD_EDGE_WORDS or tokens[-1].lower() in _BAD_EDGE_WORDS or tokens[-1].lower() in _BAD_TRAILING_WORDS:
        return None
    # Require at least one alphabetic word of length >= 4
    if not any(len(re.sub(r"[^A-Za-z]", "", t)) >= 4 for t in tokens):
        return None
    # Reject excessive internal conjunctions (e.g., "diabetes and hypertension and obesity")
    if sum(1 for t in tokens if t.lower() in ("and", "or")) > 1:
        return None
    if tokens[0].lower() in ("and", "or") or tokens[-1].lower() in ("and", "or"):
        return None
    # Reject phrases that still look like raw preposition chains ("risk of ... for ...")
    if sum(1 for t in tokens if t.lower() in ("of", "in", "for", "with", "from")) > 2:
        return None
    # Must not end in a standalone preposition or comparative adjective
    canon = _apply_canonical_casing(s)
    if canon.lower() == BANNED_PLACEHOLDER:
        return None
    # Must map cleanly to >= 1 recognized biomedical disease/trait family
    if not classify_endpoint_families(canon):
        return None
    return canon


def _extract_from_text(text: str) -> str | None:
    s = _normalize_whitespace(text)
    if not s:
        return None
    # Try high-precision syntactic patterns first
    for pat in _TITLE_CAPTION_PATTERNS:
        for m in pat.finditer(s):
            cand = m.group(1)
            norm = normalize_endpoint(cand)
            if norm is not None:
                return norm
            # Handle multi-clause spans like "9 studied polymorphisms and gestational diabetes mellitus"
            # without disturbing valid two-noun endpoints (which already succeeded above).
            if re.search(r"\b(?:and|for)\b", cand, re.I):
                parts = [p.strip() for p in re.split(r"\b(?:and|for)\b", cand, flags=re.I) if p.strip()]
                for part in reversed(parts[1:]):
                    norm_part = normalize_endpoint(part)
                    if norm_part is not None:
                        return norm_part
    # High-precision fallback: longest exact match against curated canonical disease names
    low = s.lower()
    best: str | None = None
    for seed in CURATED_DISTRACTOR_SEEDS:
        sl = seed.lower()
        if re.search(rf"(?<![a-z0-9]){re.escape(sl)}(?![a-z0-9])", low):
            if best is None or len(seed) > len(best):
                best = seed
    return best


def load_gwas_trait_by_pmid(gwas_dir: Path) -> dict[str, list[str]]:
    """Build a pmid -> ordered unique DISEASE/TRAIT list from local GWAS Catalog v2 Parquet files.

    Memoizes normalize_endpoint() by raw string so 1.2M-row associations.parquet loads in ~2s.
    Returns {} cleanly if optional pandas/pyarrow or Parquet files are unavailable.
    """
    gwas_dir = Path(gwas_dir)
    studies_p = gwas_dir / "studies.parquet"
    assoc_p = gwas_dir / "associations.parquet"
    if not studies_p.exists() and not assoc_p.exists():
        return {}
    try:
        import pandas as pd
    except ImportError:
        return {}

    norm_cache: dict[str, str | None] = {}

    def _norm(val: str) -> str | None:
        if val not in norm_cache:
            norm_cache[val] = normalize_endpoint(val)
        return norm_cache[val]

    counts_by_pmid: dict[str, Counter[str]] = defaultdict(Counter)
    if studies_p.exists():
        df_s = pd.read_parquet(studies_p, columns=["pubmed_id", "disease_trait"])
        df_s = df_s.dropna(subset=["pubmed_id", "disease_trait"])
        for pmid_val, trait_val in zip(df_s["pubmed_id"].astype("int64").astype(str), df_s["disease_trait"].astype(str)):
            norm = _norm(trait_val)
            if norm is not None:
                counts_by_pmid[pmid_val][norm] += 2  # prefer curated study disease_trait
    if assoc_p.exists():
        df_a = pd.read_parquet(assoc_p, columns=["pubmed_id", "reported_trait"])
        df_a = df_a.dropna(subset=["pubmed_id", "reported_trait"])
        for pmid_val, arr in zip(df_a["pubmed_id"].astype("int64").astype(str), df_a["reported_trait"]):
            if arr is None:
                continue
            vals = [arr] if isinstance(arr, str) else list(arr)
            for trait_val in vals:
                norm = _norm(str(trait_val))
                if norm is not None:
                    counts_by_pmid[pmid_val][norm] += 1
    return {
        pmid: [t for t, _ in cnt.most_common(5)]
        for pmid, cnt in counts_by_pmid.items()
        if cnt
    }


def extract_endpoint_for_table(
    article: Mapping[str, Any],
    table_id: str | None = None,
    *,
    pmid: str | None = None,
    gwas_traits_by_pmid: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any] | None:
    """Extract a canonical 2-8 word endpoint for (pmcid, table_id) with strict table-scope priority.

    Priority (Fix 3):
      1. Clean table <caption> endpoint (table scope ALWAYS beats study-level GWAS Catalog or title),
      2. GWAS Catalog DISEASE/TRAIT (only if caption names no distinct endpoint/quantitative trait),
      3. JATS <article-title> (same guard).

    Returns None when no clean endpoint can be extracted (never falls back to placeholder).
    """
    pmid_key = str(pmid or article.get("pmid") or "").strip()
    title = str(article.get("title") or "")
    caption = ""
    if table_id:
        for t in article.get("tables") or []:
            if str(t.get("table_id")) == str(table_id):
                caption = str(t.get("caption") or "")
                break

    # 1. Clean table <caption> endpoint (highest priority!)
    cap_ep = _extract_from_text(caption) if caption else None
    if cap_ep:
        fams = sorted(classify_endpoint_families(cap_ep))
        if fams:
            return {
                "endpoint": cap_ep,
                "source": "table_caption",
                "families": fams,
                "pmcid": str(article.get("pmcid") or ""),
                "table_id": str(table_id or ""),
            }

    cap_low = caption.lower()
    cap_mentions_quant = bool(
        re.search(r"\b(?:psa\s+level|ng/ml|mg/dl|mmol/l|tanning|pigmentation|hair\s+color|eye\s+color|mmhg)\b", cap_low)
    )

    # 2. GWAS Catalog DISEASE/TRAIT when seeded (never force disease onto quantitative/tanning caption)
    if pmid_key and gwas_traits_by_pmid and not cap_mentions_quant:
        gwas_cands = gwas_traits_by_pmid.get(pmid_key) or ()
        if gwas_cands:
            chosen = next((t for t in gwas_cands if t.lower() in cap_low), gwas_cands[0])
            fams = sorted(classify_endpoint_families(chosen))
            if fams:
                return {
                    "endpoint": chosen,
                    "source": "gwas_catalog",
                    "families": fams,
                    "pmcid": str(article.get("pmcid") or ""),
                    "table_id": str(table_id or ""),
                }

    # 3. JATS <article-title>
    if not cap_mentions_quant:
        title_ep = _extract_from_text(title)
        if title_ep:
            return {
                "endpoint": title_ep,
                "source": "article_title",
                "families": sorted(classify_endpoint_families(title_ep)),
                "pmcid": str(article.get("pmcid") or ""),
                "table_id": str(table_id or ""),
            }
    return None


def endpoints_are_disjoint(
    endpoint_a: str,
    endpoint_b: str,
    *,
    families_a: frozenset[str] | None = None,
    families_b: frozenset[str] | None = None,
) -> bool:
    """Return True iff two endpoints belong to strictly disjoint, non-conflicting families
    with zero shared distinctive lexical tokens.
    """
    if not endpoint_a or not endpoint_b:
        return False
    na = _normalize_whitespace(endpoint_a).lower()
    nb = _normalize_whitespace(endpoint_b).lower()
    if na == nb or na in nb or nb in na:
        return False
    fa = families_a if families_a is not None else classify_endpoint_families(endpoint_a)
    fb = families_b if families_b is not None else classify_endpoint_families(endpoint_b)
    if not fa or not fb:
        return False
    if fa & fb:
        return False
    for a in fa:
        for b in fb:
            if frozenset((a, b)) in CONFLICTING_FAMILY_PAIRS:
                return False
    ta = distinctive_tokens(endpoint_a)
    tb = distinctive_tokens(endpoint_b)
    if not ta or not tb or (ta & tb):
        return False
    return True


# Curated seed bank used as deterministic fallback/unit-test reference and merged with
# empirical corpus endpoints during v0.4 harvest. Every entry has verified families.
CURATED_DISTRACTOR_SEEDS: tuple[str, ...] = (
    # cardiovascular
    "coronary artery disease",
    "myocardial infarction",
    "atrial fibrillation",
    "heart failure",
    "essential hypertension",
    "venous thromboembolism",
    # metabolic_endocrine
    "type 2 diabetes",
    "polycystic ovary syndrome",
    "Graves' disease",
    "Hashimoto's thyroiditis",
    "primary hyperparathyroidism",
    # autoimmune_inflammatory
    "Crohn's disease",
    "ulcerative colitis",
    "rheumatoid arthritis",
    "systemic lupus erythematosus",
    "ankylosing spondylitis",
    "multiple sclerosis",
    # oncology_solid
    "breast cancer",
    "colorectal cancer",
    "prostate cancer",
    "gastric cancer",
    "hepatocellular carcinoma",
    "pancreatic cancer",
    "lung cancer",
    "ovarian cancer",
    "endometrial cancer",
    "bladder cancer",
    "renal cell carcinoma",
    "thyroid cancer",
    # hematologic
    "chronic lymphocytic leukemia",
    "acute lymphoblastic leukemia",
    "sickle cell anemia",
    "iron deficiency anemia",
    "multiple myeloma",
    # neurological
    "Alzheimer's disease",
    "Parkinson's disease",
    "amyotrophic lateral sclerosis",
    "idiopathic generalized epilepsy",
    "essential tremor",
    "restless legs syndrome",
    # psychiatric_behavioral
    "bipolar disorder",
    "major depressive disorder",
    "obsessive-compulsive disorder",
    "panic disorder",
    "post-traumatic stress disorder",
    "autism spectrum disorder",
    "anorexia nervosa",
    # respiratory
    "chronic obstructive pulmonary disease",
    "idiopathic pulmonary fibrosis",
    "bronchial asthma",
    "obstructive sleep apnea",
    "cystic fibrosis",
    # renal_urological
    "chronic kidney disease",
    "benign prostatic hyperplasia",
    "calcium oxalate nephrolithiasis",
    "idiopathic nephrotic syndrome",
    # musculoskeletal
    "knee osteoarthritis",
    "lumbar disc degeneration",
    "postmenopausal osteoporosis",
    "bone mineral density",
    # ophthalmic
    "primary open-angle glaucoma",
    "age-related macular degeneration",
    "diabetic retinopathy",
    "primary angle-closure glaucoma",
    "senile cataract",
    # dermatologic
    "atopic dermatitis",
    "androgenetic alopecia",
    "chronic spontaneous urticaria",
    "hidradenitis suppurativa",
    # reproductive_obstetric
    "uterine fibroids",
    "spontaneous preterm birth",
    "recurrent pregnancy loss",
    "male infertility",
    # dental_oral
    "chronic periodontitis",
    "dental caries",
    "nonsyndromic cleft palate",
    # otolaryngologic
    "age-related hearing loss",
    "chronic rhinosinusitis",
    "chronic otitis media",
    # aging_longevity
    "telomere length",
    "extreme longevity",
)


def build_distractor_bank(
    empirical_endpoints: Sequence[str] = (),
    *,
    include_curated: bool = True,
    max_per_family: int = 80,
) -> dict[str, Any]:
    """Build a controlled cross-category distractor bank indexed by verified family sets.

    Prefers real canonical corpus endpoints so hard present-variant NEI claims share the exact
    phrasing and word-length distribution of true SUPPORTS/REFUTES claims (zero lexical giveaway).
    """
    counts: Counter[str] = Counter()
    for ep in empirical_endpoints:
        norm = normalize_endpoint(ep)
        if norm is not None:
            counts[norm] += 1
    if include_curated:
        for ep in CURATED_DISTRACTOR_SEEDS:
            norm = normalize_endpoint(ep)
            if norm is not None:
                counts.setdefault(norm, 0)

    by_primary_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    entries: list[dict[str, Any]] = []
    # Prefer empirical endpoints (higher count first), then curated seeds
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    for ep, freq in ordered:
        fams = sorted(classify_endpoint_families(ep))
        if not fams:
            continue
        primary = fams[0]
        if len(by_primary_family[primary]) >= max_per_family and freq == 0:
            continue
        rec = {
            "endpoint": ep,
            "families": fams,
            "tokens": sorted(distinctive_tokens(ep)),
            "corpus_freq": int(freq),
        }
        by_primary_family[primary].append(rec)
        entries.append(rec)

    return {
        "schema": "genohalt-v0.4-distractor-bank",
        "total_endpoints": len(entries),
        "family_counts": {k: len(v) for k, v in sorted(by_primary_family.items())},
        "entries": entries,
    }


def select_disjoint_distractor(
    true_endpoint: str,
    bank: Mapping[str, Any],
    *,
    paper_text: str = "",
    rng: random.Random | None = None,
    prefer_empirical: bool = True,
    used_counts: Mapping[str, int] | None = None,
) -> dict[str, Any] | None:
    """Pick a distractor endpoint strictly disjoint from `true_endpoint` and absent from `paper_text`."""
    true_fams = classify_endpoint_families(true_endpoint)
    if not true_fams:
        return None
    paper_low = paper_text.lower() if paper_text else ""
    paper_toks = set(re.findall(r"[a-z0-9]+", paper_low)) if paper_low else set()

    candidates: list[dict[str, Any]] = []
    for entry in bank.get("entries") or ():
        cand_ep = str(entry["endpoint"])
        cand_fams = frozenset(entry.get("families") or ())
        if not endpoints_are_disjoint(true_endpoint, cand_ep, families_a=true_fams, families_b=cand_fams):
            continue
        if paper_low:
            if cand_ep.lower() in paper_low:
                continue
            # Also reject if all distinctive tokens of the distractor appear in the paper text
            # (prevents accidentally picking a synonym/secondary trait discussed in the same paper).
            dtoks = set(entry.get("tokens") or distinctive_tokens(cand_ep))
            if dtoks and dtoks.issubset(paper_toks):
                continue
            # Reject single highly distinctive disease eponym appearing in paper title/text
            if any(len(t) >= 7 and t in paper_toks for t in dtoks if t not in ("disorder", "cancer", "carcinoma", "disease", "syndrome", "failure", "chronic", "primary", "density", "length", "artery", "hearing", "birth", "weight")):
                continue
        candidates.append(dict(entry))

    if not candidates:
        return None
    if prefer_empirical:
        emp = [c for c in candidates if int(c.get("corpus_freq", 0)) > 0]
        if emp:
            candidates = emp
    if used_counts:
        # Balance distractor reuse to avoid over-concentrating a few phrases
        min_u = min(used_counts.get(c["endpoint"], 0) for c in candidates)
        candidates = [c for c in candidates if used_counts.get(c["endpoint"], 0) <= min_u + 1]
    if rng is not None:
        return rng.choice(candidates)
    return candidates[0]


def save_distractor_bank(bank: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
