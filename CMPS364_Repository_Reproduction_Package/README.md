# Lebanese Arabizi to Arabic Script

**CMPS 364 · Advanced Machine Learning · American University of Beirut**  
**Ayman Kacan and Saad El Hassan**

This project compares models that transliterate isolated Lebanese Arabizi words into Arabic script. We evaluate rule-based, recurrent, Transformer, and zero-shot LLM methods on the same held-out Lebanese set. The ATAR-BiLSTM was the highest-scoring model we trained (40.57% exact match, 17.87% CER) and powers the local demo. Gemini scored 67.26% exact match and 9.84% CER on the saved zero-shot predictions. The benchmark uses single-reference word pairs. The demo accepts multiple words and transliterates each word independently.

## Repository contents

| Path | Contents |
| --- | --- |
| [`Demo/`](Demo/README.md) | React frontend, FastAPI backend, and local demo instructions |
| [`benchmarks/notebooks/`](benchmarks/notebooks/) | Data exploration, training, diagnostics, and evaluation notebooks |
| [`benchmarks/data_preparation/`](benchmarks/data_preparation/README.md) | Corpus construction, reviewed annotations, and split verification |
| [`benchmarks/analysis/`](benchmarks/analysis/) | Fixed-rule evaluation, zero-shot scoring, and [`all reported test results`](benchmarks/analysis/all_test_results.csv) |
| [`benchmarks/predictions/`](benchmarks/predictions/) | Saved zero-shot predictions and [the evaluation prompt](benchmarks/predictions/prompt.md) |

## Data

Download the public [m1-data](https://www.kaggle.com/datasets/aymankassan/m1-data) dataset or attach it as an input on Kaggle. The combined CSV has 21,242 rows. The Lebanese CSV has 2,250 training, 281 validation, and 281 test pairs. Run the benchmarks on the supplied splits. The [data preparation instructions](benchmarks/data_preparation/README.md) document how to rebuild them from Project RBZ, the reviewed word lists, and the original ATAR workbook.

| Frozen CSV | SHA-256 |
| --- | --- |
| `Lebanese_Arabizi_to_Arabic.csv` | `a9cea1797676542aa86715c49a202637f05970a1abf07a6739830219cd81a5c8` |
| `Jordanian_Lebanese_Arabizi_to_Arabic.csv` | `cb2a852f2920c3af1ce90270ae0e8b3e189f8c39c65af01e19a2841f18d080d2` |

## Reproduce the benchmark

Open a saved Kaggle run below to inspect its results, or import the corresponding source notebook. In Kaggle, attach `aymankassan/m1-data`, enable Internet for dependency and checkpoint downloads, and enable a GPU for the neural runs. Use the recorded Tesla T4 setup for comparable reruns. Preserve the notebook settings, run the cells in order, and inspect the metrics and prediction exports under `/kaggle/working/`. The version column identifies the saved Kaggle source checked for this release. EM and CER below are percentages on the frozen 281-pair Lebanese test set. Checkpoints and decoding settings are selected on validation.

| Experiment | Notebook source | Kaggle run | Version | Test EM / CER |
| --- | --- | --- | ---: | ---: |
| Fixed rules | [`fixed_rules.py`](benchmarks/analysis/fixed_rules.py) | — | — | 9.61 / 41.71 |
| ByT5 smoke check, 32 training pairs | [`m1-check`](benchmarks/notebooks/m1-check.ipynb) | [m1-check](https://www.kaggle.com/code/aymankassan/m1-check) | 2 | — |
| ByT5, Lebanese only | [`m1-lebanese-only`](benchmarks/notebooks/m1-lebanese-only.ipynb) | — | — | 0.00 / 83.57 |
| ByT5, pilot ATAR transfer | [`m1-pilot`](benchmarks/notebooks/m1-pilot.ipynb) | [m1-pilot](https://www.kaggle.com/code/aymankassan/m1-pilot) | 3 | 4.27 / 60.33 |
| ByT5, full ATAR transfer | [`m1-full`](benchmarks/notebooks/m1-full.ipynb) | [m1-full](https://www.kaggle.com/code/aymankassan/m1-full) | 1 | 33.45 / 24.30 |
| ByT5, tuning and test of the validation winner | [`m1-tuning`](benchmarks/notebooks/m1-tuning.ipynb) | [m1-tuning](https://www.kaggle.com/code/aymankassan/m1-tuning) | 1 | 38.43 / 20.82 |
| ATAR-LSTM and ATAR-BiLSTM | [`m2-atar-lstm-bilstm`](benchmarks/notebooks/m2-atar-lstm-bilstm.ipynb) | [m2-atar-lstm-bilstm](https://www.kaggle.com/code/aymankassan/m2-atar-lstm-bilstm) | 1 | 35.59 / 20.67 · 40.57 / 17.87 |
| AraT5-MSA, initial run | [`m3-arat5`](benchmarks/notebooks/m3-arat5.ipynb) | [m3-arat5](https://www.kaggle.com/code/aymankassan/m3-arat5) | 1 | 0.00 / 96.06 |
| AraT5-MSA, first diagnostic | [`m3-diagnosis`](benchmarks/notebooks/m3-diagnosis.ipynb) | [m3-diagnosis](https://www.kaggle.com/code/aymankassan/m3-diagnosis) | 1 | — |
| AraT5-MSA, follow-up diagnostic | [`m3-diagnosis-2`](benchmarks/notebooks/m3-diagnosis-2.ipynb) | — | — | — |
| AraT5-MSA, longer recovery | [`m3-arat5-after-diagnosis`](benchmarks/notebooks/m3-arat5-after-diagnosis.ipynb) | — | — | 0.00 / 94.85 |
| AraT5-MSA, segmentation and input controls | [`m3-arat5-diagnosis-after-2nd-fail`](benchmarks/notebooks/m3-arat5-diagnosis-after-2nd-fail.ipynb) | [m3-arat5-diagnosis-after-2nd-fail](https://www.kaggle.com/code/aymankassan/m3-arat5-diagnosis-after-2nd-fail) | 5 | — |
| Public ByT5 and raw-ATAR overlap audit | [`m4-public-byt5-benchmark`](benchmarks/notebooks/m4-public-byt5-benchmark.ipynb) | [m4-public-byt5-benchmark](https://www.kaggle.com/code/aymankassan/m4-public-byt5-benchmark) | 1 | 27.05 / 26.95 |
| AraT5v2, matched 2+2 epoch schedule | [`m5-arat5v2`](benchmarks/notebooks/m5-arat5v2.ipynb) | [m5-arat5v2](https://www.kaggle.com/code/aymankassan/m5-arat5v2) | 1 | 18.86 / 37.47 |
| ChatGPT, DeepSeek, and Gemini zero-shot | [`analyze.py`](benchmarks/analysis/analyze.py) | — | — | [Saved scores](benchmarks/analysis/llm_summary.csv) |

### Run dependencies and settings

- **M1:** Run the pilot and full notebooks with test scoring enabled, as saved. The check notebook uses `CHECK_STEPS = 256` on 32 training examples and reports a smoke-check score. For tuning, use the validation-selected two ATAR epochs, two Lebanese epochs, and four beams. `m1-tuning` exports `byt5_lexical_v1_tune/lebanese_test_predictions.csv`.
- **M2:** Train both recurrent variants. The selected BiLSTM uses ATAR epoch 8, Lebanese epoch 6, and four beams. Its predictions are under `atar_lstm_v1/atar_bilstm/lebanese_test_predictions.csv`.
- **M3:** The recovery notebook copy has `RUN_MODE = "validation"` and scores the selected checkpoint in its final cell. Diagnostic notebooks produce probe and control outputs.
- **M4:** Attach the saved versions of both `m1-tuning` and `m2-atar-lstm-bilstm` as notebook outputs, plus `m1-data`. The notebook finds and checks both prediction files or accepts explicit CSV paths in `BYT5_PREDICTIONS_CSV` and `BILSTM_PREDICTIONS_CSV`. Keep both comparators attached for the 177-pair raw-ATAR-disjoint comparison. See the [public checkpoint](https://huggingface.co/masterofaudio2077/byt5-small-arabizi-word) and [raw ATAR mirror](https://huggingface.co/datasets/arbml/Arabizi_Transliteration).
- **M5:** Use `SCORE_TEST = True` and `REQUIRE_ATAR_PROGRESS = False` as saved. The notebook resolves the model revision at launch. For an exact checkpoint match, set `MODEL_REVISION = "3c74d91ba69456bf63c4657e37b0af39faecb26d"` in the configuration cell.

### Recompute the fixed-rule and zero-shot scores locally

Extract the Kaggle dataset somewhere convenient, then point the commands to the Lebanese CSV. This example assumes the downloaded archive was extracted under `data/`.

```sh
python -m pip install -r requirements.txt
python benchmarks/analysis/fixed_rules.py --data "data/milestone 1 data/Lebanese_Arabizi_to_Arabic.csv"
python benchmarks/analysis/analyze.py --data "data/milestone 1 data/Lebanese_Arabizi_to_Arabic.csv" --predictions benchmarks/predictions
```

The fixed-rule command should return 27 exact matches out of 281. The zero-shot script aligns the saved predictions by ID, regenerates EM and CER and the subgroup and bootstrap analyses, and draws the recurrent validation curves from the logged metrics. It writes analysis CSVs beside the script and the plot under `benchmarks/figures/`. A fresh LLM query may produce different results. Scores apply Unicode NFC and trim outer whitespace. CER divides total character edit distance by the total number of reference characters.

## Required packages

| Workflow | Environment and packages |
| --- | --- |
| CPU scoring and corpus preparation | Python 3.12 and the pinned root [`requirements.txt`](requirements.txt) |
| Kaggle ByT5 training | Kaggle GPU runtime and notebook setup cell pins `transformers==4.48.3`, `accelerate==1.3.0`, `rapidfuzz==3.12.1` |
| Kaggle recurrent training | Kaggle GPU runtime with `torch==2.11.0+cu130`, as recorded by M2. PyTorch handles training and inference, and the notebook uses the runtime's pandas for CSVs. |
| Kaggle AraT5/AraT5v2 | Kaggle GPU runtime recorded `torch==2.11.0+cu130`. Setup cells pin `transformers==4.48.3`, `accelerate==1.3.0`, `rapidfuzz==3.12.1`, `sentencepiece==0.2.3`. |
| Kaggle public ByT5 | Separate Kaggle runtime with `transformers==5.16.1` and `rapidfuzz==3.12.1`, plus PyArrow from the setup cell and the Kaggle PyTorch and pandas runtime packages |
| CPU demo | Python 3.12 and [`Demo/backend/requirements-cpu.txt`](Demo/backend/requirements-cpu.txt). Use Node.js `^20.19.0` or `>=22.12.0` and `npm ci` with [`Demo/frontend/package-lock.json`](Demo/frontend/package-lock.json). |

The Kaggle notebooks contain their own package setup cells. Use separate sessions for the Transformer training notebooks and the public ByT5 comparison because their Transformers versions differ.

## Run the demo

Use the [M2 notebook output](https://www.kaggle.com/code/aymankassan/m2-atar-lstm-bilstm/output), version 1, for `atar_lstm_v1/atar_bilstm/lebanese/final/model.pt`. If the saved file is unavailable, rerun [M2](benchmarks/notebooks/m2-atar-lstm-bilstm.ipynb) and retrieve the artifact at the same relative output path. Copy the file to `Demo/models/bilstm/model.pt`. Then follow the [demo setup](Demo/README.md) to start the backend and frontend.

## Sources

The Lebanese word pairs draw on [Project RBZ](https://tahatobaili.github.io/project-rbz/). The transfer corpus and recurrent architecture build on [ATAR](https://doi.org/10.11591/ijece.v11i3.pp2327-2334) and its [released code](https://github.com/bashartalafha/Arabizi-Transliteration). Transformer baselines use [ByT5](https://aclanthology.org/2022.tacl-1.17/), [AraT5](https://aclanthology.org/2022.acl-long.47/), and [AraT5v2](https://aclanthology.org/2023.findings-emnlp.98/).
