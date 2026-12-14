# Rebuild the frozen corpora

The main experiments use the published [m1-data](https://www.kaggle.com/datasets/aymankassan/m1-data) CSVs. This directory also contains the original split-building and verification code. The scripts use seed `364` to construct the splits. The model notebooks use seed `42` for their experiments and ATAR subsampling.

1. Install the root [`requirements.txt`](../../requirements.txt) with Python 3.12.
2. Save `ar-rbz.txt` and `rbz-ar.txt` from [Project RBZ](https://tahatobaili.github.io/project-rbz/) in `benchmarks/data_preparation/sources/`.
3. Save the [ATAR workbook at the recorded commit](https://raw.githubusercontent.com/bashartalafha/Arabizi-Transliteration/4fc68afde58ec39f7681acb621ce31552e94e573/Arabizi-Arabic%20Parallel%20corpora.xlsx) as `benchmarks/data_preparation/sources/atar.xlsx`.
4. Use the reviewed negation and stop-word transliteration TSVs in [`annotations/`](annotations/). These are the team's annotations of Project RBZ entries, including records marked unresolved during filtering.

From the repository root, run:

```sh
python benchmarks/data_preparation/build_corpora.py
python benchmarks/data_preparation/verify_corpora.py
```

The scripts write both CSVs and the audit metadata under `benchmarks/data_preparation/generated/`. Compare the generated fingerprints against the values in the [root README](../../README.md#data). The split verifier checks leakage by ID, input, and spelling group. The [data exploration notebook](../notebooks/data-exploration.ipynb) summarizes coverage and provenance on the frozen files.
