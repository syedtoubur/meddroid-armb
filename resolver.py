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


def check(name: str, code: str, case: str = ""):
    """case: the case text, used to reject perinatal (P) codes in non-newborns and obstetric (O) codes outside pregnancy."""
    code = (code or "").strip().upper()
    if not valid(code):
        return False, None, f"code {code!r} not in ICD-10-CM"
    if case and code[0] == "P" and not NEWBORN.search(case):
        return False, None, f"code {code} is a newborn (perinatal) code but the patient is not a newborn"
    if case and code[0] == "O" and not PREG.search(case):
        return False, None, f"code {code} is a pregnancy code but the case does not mention pregnancy"
    if _overlap(name, code):
        return True, code, "ok"
    parent = code[:3]
    if parent != code and valid(parent) and _overlap(name, parent):
        return True, code, "ok via parent " + parent
    return False, None, f"code {code} ({desc(code)[:60]}) does not match name {name!r}"


if __name__ == "__main__":
    for n, c in [("Tumor lysis syndrome", "E88.3"), ("Osteosarcoma", "C44.9"), ("Disseminated intravascular coagulation", "P60"),
                 ("Disseminated intravascular coagulation", "D65"), ("Pneumonia", "J18.9"), ("Sarcoidosis", "D86.9"),
                 ("Synovial sarcoma", "C49.9"), ("Hepatic masses", "K76.9")]:
        print(n, c, check(n, c, "A 55-year-old woman"))
