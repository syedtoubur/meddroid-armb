"""Official ICD-10-CM lookup: tabular list + alphabetical index + neoplasm table (CDC/NCHS 2027, public domain).

The data file icd10cm_2027.json is made by get_icd.py on Kaggle (private notebook meddroid-icd10cm-2027-official-index-cpu,
attached as an input). `resolver.py` knows only the code descriptions; everyday names such as chordoma, favus or
leiomyosarcoma are only in the index. The lookup only offers options: the teacher chooses.

    book = icdlook.book()
    book.options("Chordoma", case_text)    # [(code, official wording)], best first
    book.confirmed("Favus", "B35.0")       # True when the index or the list itself names it so
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re

import numpy as np

from resolver import NEWBORN, PREG

SKIP = {"of", "the", "a", "an", "in", "and", "with", "due", "to", "nec", "nos", "or", "by", "unspecified", "disease", "syndrome"}
BEHAVIOUR = [("secondary", "3"), ("in situ", "4"), ("benign", "5"), ("uncertain", "6"), ("unspecified behavior", "7"), ("malignant", "2")]


def key(s: str) -> list:
    s = str(s).lower().replace("’", "'").replace("'s", "").replace("tumour", "tumor").replace("haem", "hem").replace("aemia", "emia").replace("oedema", "edema")
    out = []
    for w in re.findall(r"[a-zà-ÿ0-9]+", s):
        if w not in SKIP:
            out.append(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("is", "us", "ss")) else w)
    return out


stem = lambda ws: {w[:6] for w in ws}  # noqa: E731


def find_file() -> str:
    p = os.environ.get("ICD_FILE") or next(iter(sorted(glob.glob("/kaggle/input/**/icd10cm_2027.json", recursive=True))), "")
    if not p or not os.path.exists(p):
        raise FileNotFoundError("icd10cm_2027.json: attach the notebook meddroid-icd10cm-2027-official-index-cpu (or set ICD_FILE)")
    return p


class Book:
    def __init__(self, path: str):
        from sklearn.feature_extraction.text import TfidfVectorizer
        j = json.load(open(path)); self.index = j["index"]
        self.title = {c: d for c, d, _ in j["tabular"] if re.match(r"^[A-Z]\d[0-9A-Z](\.|$)", c or "")}
        self.sites = [([x[0] for x in p[1:]], stem(key(" ".join(x[0] for x in p[1:]))), d) for p, d in j["neoplasm"] if d and len(p) > 1]
        self.main = collections.defaultdict(list)
        for i, (p, *_r) in enumerate(self.index):
            self.main[p[0][0].lower().split(",")[0].strip()].append(i)
        loose = {}                                 # "Neuroblastoma > unspecified site: C74.90" is the code of plain neuroblastoma
        for p, c, s, a in self.index:
            if len(p) > 1 and c and p[-1][0].lower() in ("unspecified site", "unspecified"):
                loose.setdefault(tuple(x[0] for x in p[:-1]), c)
        docs = {}
        def add(code, text, how):  # noqa: E306
            code = self.short(code)
            if code:
                docs.setdefault((code, text), how)
        for c, d, inc in j["tabular"]:
            if c in self.title and not (c[0] in "VWXY" or (c[0] == "Z" and len(c) > 3)):
                add(c, d, "list"); [add(c, t, "list") for t in inc]
        self.by_site = collections.defaultdict(set)      # tumour names whose code depends on the organ: name -> behaviour columns
        for p, c, s, a in self.index:
            names = [x[0] for x in p]
            if names[-1].lower() in ("unspecified site", "specified site"):
                names = names[:-1]
            ref = s or ("" if c else a if len(p) == 1 else "")
            text = " ".join(reversed(names))
            c = c or loose.get(tuple(x[0] for x in p), "")
            if c:
                add(c, text, "index")
            elif ref:
                for r in ref.split("|"):
                    code, col = self.follow(r.strip())
                    if code:
                        add(code, text, "index")
                    elif col:
                        self.by_site[frozenset(key(text))].add(col)
        self.docs = [(c, t, h) for (c, t), h in docs.items()]
        self.exact = collections.defaultdict(dict)
        for c, t, h in self.docs:
            self.exact[frozenset(key(t))].setdefault(c, t)
        self.tv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True, dtype=np.float32)
        self.m = self.tv.fit_transform([t for _, t, _ in self.docs]).T.tocsr()

    def short(self, code: str) -> str:
        """WHO length (letter, two digits, one decimal), which the judges use, and only codes that exist."""
        c = re.sub(r"[^A-Z0-9.]", "", str(code or "").upper().replace("-", "")).rstrip(".")
        c = c[:5]
        while c and c not in self.title:
            c = c[:-1].rstrip(".")
        return c if len(c) >= 3 else ""

    def follow(self, ref: str, depth: int = 0) -> tuple:
        """A 'see ...' line -> (code, ''), or ('', column) for a tumour whose code depends on the site."""
        ref = re.sub(r"\([^)]*\)", " ", ref)
        if ref.lower().startswith("neoplasm"):
            col = next((n for k, n in BEHAVIOUR if k in ref.lower()), "2")
            w = stem(key(re.sub(r"(?i)neoplasm|malignant|benign|uncertain|behavior|unspecified|secondary|in situ|by site", " ", ref)))
            hit = [d for _, s, d in self.sites if s == w]
            return (hit[0].get(col, ""), "") if w and hit else ("", col)
        parts = [x.strip().lower() for x in ref.split(",")]
        w, best = stem(key(" ".join(parts))), None
        for i in self.main.get(parts[0], []):
            p, c, s, _ = self.index[i]; pw = stem(key(" ".join(x[0] for x in p)))
            sc = len(pw & w) - .5 * len(pw - w)
            if (c or (s and depth < 2)) and (best is None or sc > best[0]):
                best = (sc, c, s)
        return ("", "") if not best else (best[1], "") if best[1] else self.follow(best[2].split("|")[0], depth + 1)

    def allowed(self, code: str, case: str) -> bool:
        return not case or not ((code[0] == "P" and not NEWBORN.search(case)) or (code[0] == "O" and not PREG.search(case)))

    def named(self, name: str, case: str = "") -> list:
        """Entries that name exactly this diagnosis; for a tumour coded by site, the sites the case mentions."""
        k = frozenset(key(name)); out = [(c, t) for c, t in self.exact.get(k, {}).items() if self.allowed(c, case)]
        cols = self.by_site.get(k)
        if cols and case:
            w = stem(key(case)); row = {}
            for names, s, d in self.sites:
                if s and s <= w:
                    for col in sorted(cols):
                        c = self.short(d.get(col, ""))
                        if c: row.setdefault(c, (len(s), f"{name}, {' '.join(reversed(names))}"))
            low = case.lower()
            seen = lambda t: sum(low.count(x) for x in key(t.split(", ", 1)[1]))  # noqa: E731
            out += [(c, t) for c, (_, t) in sorted(row.items(), key=lambda x: -seen(x[1][1]))][:5]
        return out

    def options(self, name: str, case: str = "", k: int = 8) -> list:
        out = dict(self.named(name, case))
        sc = np.asarray((self.tv.transform([name]) @ self.m).todense()).ravel()
        for i in np.argsort(-sc)[:120]:
            c, t, _ = self.docs[i]
            if len(out) >= k or sc[i] < .15:
                break
            if self.allowed(c, case):
                out.setdefault(c, t)
        return list(out.items())[:k]

    def label(self, code: str, text: str) -> str:
        """The official title, plus the index wording when it says something else."""
        t = self.title.get(code, text)
        return t if text.lower() == t.lower() else f"{t} (index: {text})"

    def confirmed(self, name: str, code: str, case: str = "") -> bool:
        c = str(code or "").strip().upper()
        return self.short(c) != "" and any(o == self.short(c) or o == c[:3] or c == o[:3] for o, _ in self.named(name, case))


_BOOK = None


def book() -> Book:
    global _BOOK
    if _BOOK is None:
        _BOOK = Book(find_file())
    return _BOOK
