"""Shared helpers for the Arm B pipeline (W1 case selection, W3 checks, W4 harness).

Pure Python, CPU only. Imports the official harness `meddroid_eval.py` for case_text / word matching so every
piece reads the case exactly the way the official harness does.
"""
from __future__ import annotations

import re

import meddroid_eval as M

# ---------------------------------------------------------------- case shape (same as get_data.py cases())


def make_case(case_prompt: str) -> dict:
    """cc = first sentence (max 240 chars), hx = whole case_prompt with whitespace collapsed. Identical to get_data.py."""
    t = re.sub(r"\s+", " ", case_prompt).strip()
    return {"cc": re.split(r"(?<=[.!?])\s", t, maxsplit=1)[0][:240], "hx": t}


def keep_row(case_prompt: str, final_diagnosis: str) -> bool:
    """The length filter used by get_data.py, meddroid_eval.load_medcasereasoning and Notebook A."""
    return 600 <= len(case_prompt) <= 6000 and 3 <= len(final_diagnosis) <= 200


# ---------------------------------------------------------------- diagnosis names


def split_camel(s: str) -> str:
    """'SynovialSarcoma' -> 'Synovial Sarcoma'. Leaves acronyms ('HLH', 'IgG4') alone."""
    return re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", str(s))


def sentence_case(s: str) -> str:
    """First letter upper, the rest as given except plain capitalised words -> lower ('Synovial Sarcoma' -> 'Synovial sarcoma').
    Acronyms and mixed-case tokens (HLH, IgG4, CD30) are kept."""
    words = str(s).split()
    out = []
    for i, w in enumerate(words):
        if re.fullmatch(r"[A-Z][a-z]+(?:[-'][a-z]+)*", w) and i > 0:
            w = w.lower()
        out.append(w)
    t = " ".join(out).strip()
    return t[:1].upper() + t[1:]


# eponyms keep their capital after sentence-casing ("Behçet disease", "Hodgkin lymphoma")
def normalise_dx(s: str) -> str:
    t = re.sub(r"\s+", " ", split_camel(s)).strip().strip(".")
    long_words = [w for w in t.split() if re.match(r"[A-Za-z]{4,}", w)]
    title_case = len(long_words) > 1 and all(w[0].isupper() for w in long_words)
    if not title_case and split_camel(s) == str(s):
        return t[:1].upper() + t[1:]          # already ordinary text: keep capitals such as eponyms ("Penile Mondor disease")
    t = sentence_case(t)
    # restore capitals of words that were capitalised mid-name in the original and look like proper names
    orig = {w.lower(): w for w in split_camel(s).split() if re.fullmatch(r"[A-Z][a-z]+(?:'s)?", w)}
    eponym = re.compile(r".*(?:'s|son|ner|er|ing|ini|ett|ov|ski|ky|ez|et|ay|an|ow|olt|ard|eau|ier)$")
    fixed = []
    for i, w in enumerate(t.split()):
        lw = w.lower()
        if i > 0 and lw in orig and eponym.match(lw) and lw not in COMMON_LOWER:
            w = orig[lw]
        fixed.append(w)
    return " ".join(fixed)


# ordinary medical words that the eponym heuristic above would otherwise keep capitalised
COMMON_LOWER = {"tumor", "cancer", "infection", "inflammation", "fever", "disorder", "ulcer", "carcinoma", "lymphoma",
                "melanoma", "sarcoma", "syndrome", "disease", "fracture", "aneurysm", "embolism", "thrombosis", "abscess",
                "fistula", "hernia", "cyst", "polyp", "rupture", "dissection", "stenosis", "failure", "injury", "poisoning",
                "toxicity", "deficiency", "anemia", "anaemia", "leukemia", "leukaemia", "myeloma", "nephritis", "hepatitis",
                "pneumonia", "meningitis", "encephalitis", "arthritis", "vasculitis", "dermatitis", "colitis", "gastritis",
                "pancreatitis", "cholangitis", "osteomyelitis", "endocarditis", "myocarditis", "pericarditis", "sepsis",
                "lupus", "tuberculosis", "histoplasmosis", "sarcoidosis", "amyloidosis", "fibrosis", "hemorrhage",
                "haemorrhage", "hematoma", "haematoma", "neuroma", "adenoma", "lipoma", "fibroma", "hamartoma", "teratoma",
                "blastoma", "glioma", "seminoma", "thymoma", "schwannoma", "meningioma", "keratoma", "papilloma", "edema",
                "oedema", "spasm", "palsy", "neuropathy", "myopathy", "cardiomyopathy", "torsion", "volvulus",
                "intussusception", "obstruction", "perforation", "ischemia", "ischaemia", "infarction", "malformation",
                "metastasis", "metastases", "carcinoid", "granuloma", "lymphangioma", "hemangioma", "haemangioma",
                "pheochromocytoma", "paraganglioma", "insulinoma", "gastrinoma", "craniopharyngioma", "ependymoma",
                "angiosarcoma", "osteosarcoma", "chondrosarcoma", "liposarcoma", "rhabdomyosarcoma", "leiomyosarcoma",
                "mesothelioma", "neuroblastoma", "retinoblastoma", "medulloblastoma", "hepatoblastoma", "nephroblastoma",
                "ewing", "kaposi"}  # (ewing/kaposi are eponyms but conventionally fine either way)

GENERIC = M.GENERIC


def words(s) -> set:
    return M._words(s)


def same_dx(a: str, b: str) -> bool:
    """Normalised word match (the official rule, applied to normalised names)."""
    return bool(words(normalise_dx(a)) & words(normalise_dx(b)))


def truth_rank(truth: str, names: list) -> int:
    return M.word_match_rank(normalise_dx(truth), [normalise_dx(n) for n in names])


# ---------------------------------------------------------------- diagnostic_reasoning -> alternatives

ITEM = re.compile(r"(?:^|\n)\s*(\d{1,2})\.\s+(.*?)(?=\n\s*\d{1,2}\.\s|\Z)", re.S)
QUOTE = re.compile(r"[“\"](.+?)[”\"]", re.S)
INITIAL = re.compile(r"initial|preoperative|pre-operative|suspect|presum|first|working|referr|admitted with|treated as|misdiagnos", re.I)
NAME_CUT = re.compile(r"\s+(?:was|were|is|are|had been|has been|deemed|initially|excluded|considered|ruled|felt|seemed|"
                      r"appeared|remained|thought|suspected|suggested|because|given|due to|in view of|as the|as a|"
                      r"identified|confirmed|favored|favoured|unlikely|less likely|not supported|argued)\b.*$", re.I)


LEAD = re.compile(r"^(?:(?:the\s+)?(?:initial\s+)?(?:consideration|exclusion|suspicion|concern|possibility)\s+(?:of|for)\s+(?:an?\s+)?|"
                  r"considered\s+|consider\s+|possible\s+|probable\s+|suspected\s+|presumed\s+|initially\s+|"
                  r"(?:a|an|the)\s+diagnosis\s+of\s+)+", re.I)
FINDING = re.compile(r"^(?:elevated|raised|high|low|normal|negative|positive|abnormal|increased|decreased|mildly|markedly)\b", re.I)


def looks_like_diagnosis(name: str) -> bool:
    """For the injected wrong working diagnosis: a short disease name, not a finding or a list."""
    return (not FINDING.search(name) and name.count(",") == 0 and " and " not in name and " or " not in name and len(name.split()) <= 7
            and not re.search(r"\b(?:raising|suggest|showed|revealed|because|due to)\b", name, re.I))


def parse_reasoning(reasoning: str) -> list:
    """Numbered list -> [{name, text, quote, initial}]. The name is the part before the dash, cut at the first verb
    phrase ('Neurofibroma was considered due to ...' -> 'Neurofibroma')."""
    out = []
    for _, body in ITEM.findall("\n" + str(reasoning or "")):
        body = re.sub(r"\s+", " ", body).strip()
        head = re.split(r"\s*—\s*|\s+[–-]\s+|:\s", body, maxsplit=1)[0]
        name = NAME_CUT.sub("", head).strip(" .,;")
        name = LEAD.sub("", name).strip()
        name = re.sub(r"\s+(?:such|alone|etc)$", "", name, flags=re.I).strip(" .,;")
        name = name[:1].upper() + name[1:]
        q = QUOTE.search(body)
        if not name or len(name) > 90 or len(name.split()) > 10:
            continue
        out.append({"name": name, "text": body[:600], "quote": (q.group(1).strip() if q else "")[:400],
                    "initial": bool(INITIAL.search(body))})
    return out


def alternatives(reasoning: str, truth: str) -> list:
    """The clinician alternatives that are NOT the final diagnosis, de-duplicated."""
    seen, out = set(), []
    for a in parse_reasoning(reasoning):
        wa, wt = words(normalise_dx(a["name"])), words(normalise_dx(truth))
        if a["name"].lower() == truth.lower() or (wa and wt and (wa <= wt or wt <= wa)):
            continue
        k = " ".join(sorted(words(a["name"]))) or a["name"].lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(a)
    return out


# ---------------------------------------------------------------- hidden-case layout (plan change 5)
EXAM = re.compile(r"\b(?:examination|on exam|physical exam|auscultat|palpat|vital sign|blood pressure|heart rate|pulse|temperature|"
                  r"tender|murmur|rales|crackles|neurologic(?:al)? exam|was alert|appeared|febrile|afebrile|oriented|reflexes)\b", re.I)
LABS = re.compile(r"\b(?:laborator|serum|plasma|blood test|blood count|cbc|hemoglobin|haemoglobin|platelet|leukocyt|white blood|"
                  r"creatinine|sodium|potassium|glucose|c-reactive|crp|esr|ferritin|urinalysis|culture|serolog|antibod|titer|titre|"
                  r"pcr|x-ray|radiograph|ultrasound|ultrasonograph|sonograph|\bct\b|computed tomograph|mri|magnetic resonance|"
                  r"echocardiogra|electrocardiogra|ecg|ekg|biops|histolog|patholog|cytolog|smear|aspirate|scan|angiogra|endoscop)\w*", re.I)
AGE_SEX = re.compile(r"\b(\d{1,3})[- ](?:year|yr)s?[- ]old\s+(man|woman|male|female|boy|girl|gentleman|lady)\b", re.I)


def split_fields(cc: str, hx: str) -> dict:
    """Rule-based split of one case text into the official fields (age, sex, cc, hx, ex, labs), the layout hidden cases use.
    Every sentence stays word for word in exactly one field; nothing is added."""
    out = {"cc": cc}
    m = AGE_SEX.search(hx[:300])
    if m:
        out["age"] = m.group(1)
        out["sex"] = "Male" if m.group(2).lower() in ("man", "male", "boy", "gentleman") else "Female"
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", hx)
    h, e, l = [], [], []
    for i, s in enumerate(sents):
        if i == 0:
            h.append(s)
        elif LABS.search(s):
            l.append(s)
        elif EXAM.search(s):
            e.append(s)
        else:
            h.append(s)
    out["hx"] = " ".join(h)
    if e:
        out["ex"] = " ".join(e)
    if l:
        out["labs"] = " ".join(l)
    return out


def use_split_layout(case_id: str, share: float = 0.3) -> bool:
    """Stable per-case choice (about 30% of cases)."""
    import hashlib
    return int(hashlib.sha256(str(case_id).encode()).hexdigest()[:8], 16) % 1000 < share * 1000
