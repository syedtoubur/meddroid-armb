"""ICD-10-CM checker (W2).

Uses the public-domain ICD-10-CM code list via the `simple-icd-10-cm` pip package
(pip install simple-icd-10-cm==1.5.0). No network needed after install.

check(name, code) -> (ok, used_code, reason)
  ok        : True if the code exists AND its description shares >=1 meaningful word with the name
              (directly, or via the 3-character parent category).
  used_code : the code that passed (the given one or its parent), else None.
We never "auto-fix" a code to a different one: a failure is sent back to the teacher (plan §4.9, §5.1 #5).
"""
from __future__ import annotations
import re

import simple_icd_10_cm as cm

STOP = {"the", "and", "with", "without", "other", "unspecified", "specified", "due", "not", "elsewhere", "classified",
        "type", "site", "organism", "disease", "disorder", "of", "in", "to", "for", "acute", "chronic",
        "syndrome", "unsp", "part", "multiple", "left", "right", "bilateral", "nos", "condition", "a", "an",
        "or", "by", "on", "as", "at", "from", "its", "no", "use", "additional", "code", "following", "certain"}

# map common clinical words onto the words ICD descriptions use
SYN = {"gastric": "stomach", "hepatic": "liver", "renal": "kidney", "pulmonary": "lung", "cardiac": "heart",
       "cutaneous": "skin", "cerebral": "brain", "pancreatic": "pancreas", "esophageal": "esophagus",
       "oesophageal": "esophagus", "colonic": "colon", "colorectal": "colon", "carcinoma": "malignant",
       "cancer": "malignant", "sarcoma": "malignant", "lymphoma": "lymphoma", "tumor": "neoplasm", "tumour": "neoplasm",
       "neoplasm": "neoplasm", "adenocarcinoma": "malignant", "melanoma": "melanoma", "leukaemia": "leukemia",
       "haemorrhage": "hemorrhage", "anaemia": "anemia", "oedema": "edema", "vasculitis": "vasculitis",
       "osteosarcoma": "bone", "intestinal": "intestine", "ovarian": "ovary", "uterine": "uterus",
       "bronchial": "bronchus", "vertebral": "vertebra", "spinal": "spine", "ocular": "eye", "orbital": "orbit",
       "thyroid": "thyroid", "adrenal": "adrenal", "hematoma": "hematoma", "haematoma": "hematoma",
       "metastatic": "secondary", "metastasis": "secondary", "metastases": "secondary", "infection": "infection",
       "infectious": "infection", "bacterial": "bacterial", "viral": "viral", "fungal": "mycosis", "mycotic": "mycosis",
       "myocardial": "myocardium", "pericardial": "pericardium", "endocardial": "endocardium", "aortic": "aorta",
       "arterial": "artery", "venous": "vein", "nasal": "nose", "laryngeal": "larynx", "pharyngeal": "pharynx",
       "mammary": "breast", "testicular": "testis", "prostatic": "prostate", "biliary": "bile", "cholangitis": "cholangitis",
       "dermal": "skin", "muscular": "muscle", "neural": "nerve", "neuropathy": "neuropathy", "nephritis": "nephritis",
       "glomerulonephritis": "glomerular", "dic": "coagulation", "disseminated": "disseminated"}


def stems(s: str) -> set:
    out = set()
    for w in re.findall(r"[a-z]{3,}", str(s).lower()):
        if w in STOP:
            continue
        w = SYN.get(w, w)
        out.add(w[:5])
    return out


def valid(code: str) -> bool:
    code = (code or "").strip().upper()
    return bool(re.match(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$", code)) and cm.is_valid_item(code)


def desc(code: str) -> str:
    return cm.get_description(code.strip().upper()) if valid(code) else ""


def _overlap(name: str, code: str) -> bool:
    d = desc(code)
    if not d:
        return False
    return bool(stems(name) & stems(d))


NEWBORN = re.compile(r"newborn|neonat|preterm|born at|gestation|\b\d+[- ](?:day|week)s?[- ]old|infant", re.I)
PREG = re.compile(r"pregnan|gestation|postpartum|puerper|trimester|gravida|deliver", re.I)


ANATOMY = {"cardiac", "heart", "pulmonary", "lung", "hepatic", "liver", "renal", "kidney", "gastric", "stomach", "bone", "skin",
           "cutaneous", "brain", "cerebral", "spinal", "spine", "colon", "colonic", "intestinal", "intestine", "bowel", "pancreatic",
           "pancreas", "ovarian", "ovary", "uterine", "uterus", "breast", "thyroid", "adrenal", "neck", "head", "chest",
           "abdominal", "abdomen", "pelvic", "lower", "upper", "right", "left", "ventricular", "atrial", "aortic", "arterial",
           "venous", "vein", "artery", "coronary", "esophageal", "esophagus", "biliary", "gallbladder", "nasal", "orbital",
           "ocular", "eye", "ear", "soft", "tissue", "muscle", "nerve", "joint", "intra", "retroperitoneal", "peritoneal"}


def strong_match(name: str, code: str) -> bool:
    """A full code must cover at least half of the name's own words (a synonym/expansion counts): 'Burkitt lymphoma'
    is not accepted for 'Diffuse large B-cell lymphoma' just because both say lymphoma."""
    d = _words(desc(code))
    own = [w for w in re.findall(r"[a-z0-9]+", str(name).lower()) if len(w) >= 3 and w not in WSTOP]
    if not d or not own:
        return False
    hit = 0
    for w in own:
        w1 = w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("is", "us", "ss")) else w
        if w1 in d or any(x in d for x in EXPAND.get(w1, [])):
            hit += 1
    disease_hit = any((w in d or any(x in d for x in EXPAND.get(w, []))) and w not in ANATOMY for w in
                      [x[:-1] if len(x) > 4 and x.endswith("s") and not x.endswith(("is", "us", "ss")) else x for x in own])
    # half the name's words, and at least one of them must be the disease word, not only the organ
    # ('cardiac arrest' shares only 'cardiac' with 'cardiac perforation')
    return hit >= max(1, -(-len(own) // 2)) and (disease_hit or all(w in ANATOMY for w in own))


def check(name: str, code: str, case: str = ""):
    """case: the case text, used to reject perinatal (P) codes in non-newborns and obstetric (O) codes outside pregnancy.
    A 3-character category needs one shared meaningful word with the name; a longer code must cover half the name."""
    code = (code or "").strip().upper()
    if not valid(code):
        return False, None, f"code {code!r} not in ICD-10-CM"
    if case and code[0] == "P" and not NEWBORN.search(case):
        return False, None, f"code {code} is a newborn (perinatal) code but the patient is not a newborn"
    if case and code[0] == "O" and not PREG.search(case):
        return False, None, f"code {code} is a pregnancy code but the case does not mention pregnancy"
    if len(code) <= 3 and _overlap(name, code):
        return True, code, "ok (category)"
    if len(code) > 3 and (strong_match(name, code) or (_overlap(name, code) and _overlap(name, code[:3]) and strong_match(name, code[:3]))):
        return True, code, "ok"
    return False, None, f"code {code} ({desc(code)[:60]}) does not match name {name!r}"


_INDEX = None
# word-level expansion for the candidate search: ICD descriptions name tumours by behaviour and site
EXPAND = {"adenoma": ["benign", "neoplasm"], "carcinoma": ["malignant", "neoplasm"], "cancer": ["malignant", "neoplasm"],
          "adenocarcinoma": ["malignant", "neoplasm"], "sarcoma": ["malignant", "neoplasm"], "osteosarcoma": ["malignant", "neoplasm", "bone"],
          "chondrosarcoma": ["malignant", "neoplasm", "bone"], "liposarcoma": ["malignant", "neoplasm", "soft", "tissue"],
          "tumor": ["neoplasm"], "tumour": ["neoplasm"], "metastasis": ["secondary", "malignant"], "metastatic": ["secondary", "malignant"],
          "hepatic": ["liver"], "renal": ["kidney"], "pulmonary": ["lung"], "gastric": ["stomach"], "cardiac": ["heart"],
          "cutaneous": ["skin"], "cerebral": ["brain"], "pancreatic": ["pancreas"], "ovarian": ["ovary"], "uterine": ["uterus"],
          "colonic": ["colon"], "esophageal": ["esophagus"], "oesophageal": ["esophagus"], "intestinal": ["intestine"],
          "haemorrhage": ["hemorrhage"], "anaemia": ["anemia"], "leukaemia": ["leukemia"], "tumoral": ["neoplasm"],
          "enchondroma": ["benign", "neoplasm"], "chondroma": ["benign", "neoplasm"], "osteoma": ["benign", "neoplasm"],
          "osteochondroma": ["benign", "neoplasm"], "fibroma": ["benign", "neoplasm"], "lipoma": ["lipomatous", "neoplasm"],
          "hemangioma": ["hemangioma"], "haemangioma": ["hemangioma"], "schwannoma": ["benign", "neoplasm", "nerve"],
          "meningioma": ["benign", "neoplasm", "meninges"], "hydatid": ["echinococcus", "echinococcosis"],
          "echinococcal": ["echinococcus"], "blastoma": ["malignant", "neoplasm"], "lymphangioma": ["lymphangioma"]}
WSTOP = STOP | {"disease", "disorder", "syndrome", "infection", "related"}


def _words(s: str) -> set:
    out = set()
    for w in re.findall(r"[a-z0-9]+", str(s).lower()):
        if len(w) < 3 or w in WSTOP:
            continue
        w = w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("is", "us", "ss")) else w
        out.add(w)
        out.update(EXPAND.get(w, []))
    return out


def _index():
    """Inverted index word -> codes over all ICD-10-CM codes (built once, about 98k codes, under 2 s)."""
    global _INDEX
    if _INDEX is None:
        inv, st = {}, {}
        for c in dict.fromkeys(cm.get_all_codes(with_dots=True)):      # some codes are listed twice (block + category)
            if not re.match(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$", c):
                continue
            s = _words(cm.get_description(c))
            st[c] = s
            for w in s:
                inv.setdefault(w, []).append(c)
        _INDEX = (inv, st)
    return _INDEX


def candidates(name: str, k: int = 4, case: str = "") -> list:
    """Valid ICD-10-CM codes whose official description best matches the name: [(code, description)].
    Shown to the teacher as options; the teacher still chooses (we never assign a code ourselves)."""
    inv, st = _index()
    q = _words(name)
    if not q:
        return []
    orig = {w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("is", "us", "ss")) else w
            for w in re.findall(r"[a-z0-9]+", name.lower()) if len(w) >= 3 and w not in WSTOP}
    score = {}
    missing = {w for w in orig if w not in inv}           # e.g. 'hydatid': only its synonyms appear in the list
    full = {x for w in missing for x in EXPAND.get(w, [])}
    for w in q:
        for c in inv.get(w, []):
            score[c] = score.get(c, 0) + (1.0 if (w in orig or w in full) else 0.5)
    need = max(1.0, len(orig) / 2)              # at least half of the name's own words
    out = []
    for c in sorted(score, key=lambda c: (-score[c], len(st[c] - q), len(c))):
        if score[c] < need:
            break
        if case and ((c[0] == "P" and not NEWBORN.search(case)) or (c[0] == "O" and not PREG.search(case))):
            continue
        out.append((c, cm.get_description(c)))
        if len(out) >= k:
            break
    return out
