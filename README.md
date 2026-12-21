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
