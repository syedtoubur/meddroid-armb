# MedDroid-v9 Arm B: teacher-harness training data

Code for the MedDroid-v9 Hackathon (Kaggle) A/B experiment. MedGemma 27B (text, Q4_K_M GGUF) writes Second Opinion
answers for MedCaseReasoning **train** cases, using privileged information (confirmed diagnosis, clinicians'
alternatives, article excerpt). Deterministic checks accept or reject each answer, with at most 2 fix rounds. Saved
training pairs use only the plain official prompt from `meddroid_eval.py`.

| File | Role |
|---|---|
| `common.py` | case shape (same as `get_data.py`), diagnosis-name normalising, `diagnostic_reasoning` parser |
| `select_cases.py` | W1: picks the 400 train cases and the working-diagnosis scenarios (seed 42) |
| `resolver.py` | ICD-10-CM check (public-domain code list via `simple-icd-10-cm`) |
| `checks.py` | content checks (plan §5.1); same checks score every data set |
| `armb.py` | teacher prompts, fix loop, pair export |
| `run_generate.py` | Kaggle T4 x2 runner (llama.cpp server, checkpoint/resume, smoke mode) |
| `quality_report.py` | data-quality table for any pair file |
| `llamabin.py` | prebuilt llama.cpp CUDA download + llama-server helper |
| `train_stage1.py` | W6: Notebook A's Stage 1 recipe unchanged, dataset path parameterised, GGUF export + checks |
| `eval_val.py` / `metrics.py` | W7: official harness on 300 val cases (+60 wrong-anchor cases), all metrics |

Every runner has a smoke mode (`*_SMOKE=1`) that runs the whole path on a few cases and prints `FAIL:` lines; the full run only starts after a clean smoke run.

`meddroid_eval.py` (the official harness) comes from the competition dataset and is not copied here.

Credits: MedCaseReasoning (zou-lab, MIT); MedGemma (Google, HAI-DEF terms); price table and pipeline ideas from
`tatsuyanakno/meddroid-step1-build-json-data-v9`; llama.cpp setup from `xiaohuang610/meddroid-v9-grounded-sft-t4`.

## Plan changes after the pitfalls review (21 Dec)
1. Two-teacher pilot: MedGemma 27B vs MedGemma 2 26B-A4B (choose by checked answers per GPU hour + a read).
2. Unhinted first: the teacher answers without the key; kept if the confirmed diagnosis is in its top 3 and it passes
   the checks; otherwise the hinted (STaR-style) path.
3. Article-only 6-word phrases are blocked in every text field.
4. Likelihood cap depends on the case: 90 if it already holds a confirming result, else 70.
5. About 30% of cases use the hidden-case field layout (age, sex, cc, hx, ex, labs).
6. ICD: a wrong full code is shortened to the teacher's own 3-character category when that matches.
7. Word limits per field.
8. The exported GGUF must contain the Gemma chat template.
9. Decision rule fixed in advance (`compare.py`): top-5 with doctor-like matching, format gate 98%, McNemar test.
10. Open-model judge on disputed matches (`judge.py`).

## Harness step 1 (22 Dec, branch `harness`)
- **Lists:** five *different* diagnoses. `checks.same_disease` finds broader/narrower names (endometriosis / umbilical endometriosis) but keeps adenoma and
  carcinoma apart. Old entries that only repeat another one are taken out, and the question effects are renumbered.
- **Working-diagnosis check:** `"anchoring": null` when the doctor gave no working diagnosis (host answer, 4 Dec). The first data set filled it in.
- **Counters:** `metrics.py` reports repeated lists, different diagnoses per case and checks without a working diagnosis; `run_rewrite.py` stops with `FAIL:` if a
  training answer breaks either rule.
- **Free test:** `python test_harness.py records.json` (fake teacher; put `meddroid_eval.py` from the competition data set on the path).

## Harness step 2 (22 Dec, branch `harness`)
- **Targeted repair (`rewrite.repair`)**: the final checks return (part, diagnosis or flag number, reason). Only that part is rewritten, with the reason, in up to
  two rounds. An argument "against" or a red flag is rewritten, a code is picked from official entries, a refused entry is replaced, and a wrong working
  diagnosis that is ranked first changes places with the confirmed one. An outside reviewer can call the same function.
- **Report (`report.py`)**: kept / repaired / dropped, repeated error types with an example id, share of 5 diagnoses and of "none". The run stops when a limit is
  crossed (checked after 24 answers, then every 40). `report.json` is saved with the output.

## Official ICD data (22 Dec, branch `harness`)
- `get_icd.py` (Kaggle CPU) downloads the CDC/NCHS ICD-10-CM 2027 files (public domain) and writes `icd10cm_2027.json`: tabular list, alphabetical index, neoplasm
  table. Attach its notebook to the rewrite run. The data is only used to prepare training data; the submitted model does not use it.
- `icdlook.py` offers the closest official entries (WHO length, at most one decimal). `rewrite.settle_code` checks every old and new code: kept when the index
  names it, otherwise the teacher picks an entry, or a 3-character category when no full code fits. The same name gets the same code in the whole data set.
- An answer is dropped for its code only when not even a category fits the confirmed or working diagnosis.

## Harness step 3 (22 Dec, branch `harness`): independent reviewer
`reviewer.py`: Baichuan-M2-32B judges every red flag, every "none" and every reason about a working diagnosis, without seeing the confirmed diagnosis. The two models
take turns on T4 x2: teacher writes, reviewer refuses with a reason, teacher repairs only that part, reviewer reads again. Refused twice: a red flag is taken out,
anything else drops the answer. Before it is trusted it must refuse flags and reasons that belong to other patients (`REVIEWER CONTROLS`, at least 80%).
