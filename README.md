# FGCS2026 – LLM critics in cybersecurity risk assessment

Data and code for the article *(submitted to Future Generation Computer Systems)* on how far the disagreements of an LLM
critic in cybersecurity risk assessment can be trusted: repeatability, dependence on the model, anchoring on the analyst
values, request concurrency on a GPU and accuracy against seven experts. Code comments are in Slovak.

Archived version: https://doi.org/10.5281/zenodo.25768059

## Contents

| Folder | Content |
|---|---|
| `data/` | numerical ratings, no text of any risk record |
| `prompty/` | prompt templates (`visible`, `blind`, `control`), system messages for the ten topics, JSON schemas of the answer |
| `konfiguracie/` | run configurations: model revision, weight hashes, llama.cpp build, generation settings |
| `meranie/` | measurement scripts (SLURM, llama.cpp, control condition for two commercial models) |
| `analyza/` | `analyza.py` recomputes the tables and numbers from `data/`; results are in `analyza/vysledky/` |

## Reproducing the numbers

```bash
pip install -r requirements.txt
python3 analyza/analyza.py
```

## Data

`p_*` is likelihood, `d_*` is impact; `_pred` is before and `_po` after the control (grades 1–5, 0 = risk removed).
`mechanizmus`: what the control reduces (`znizuje_pravdepodobnost` likelihood, `znizuje_nasledok` impact, `znizuje_oboje` both,
`neznizuje` neither). `primeranost`: `primerane` adequate, `ciastocne` partly, `neprimerane` inadequate.

| File | One row |
|---|---|
| `rizika.csv` | one of 7,684 risks: topic, membership in the validation set (`overovacia`) and in its random half, analyst values |
| `konfiguracie.csv` | one of 24 configurations (ID01–ID24) |
| `behy.csv` | one run: configuration, condition, set; `prevzate_z_behu` marks validation runs taken from a full-set run |
| `hodnotenia.csv` | the answer of one run to one risk; `platna` = 0 is an invalid answer |
| `subeznost.csv` | one request of the concurrency test: serial and parallel answer, identical text yes/no, times |
| `referencia.csv` | one validation item: median, IQR and reference of the seven experts, mean pairwise disagreement |
| `overovacia_sada.csv` | validation risk: length of the description in words, documented asset value |

Risk identifiers are random and do not correspond to any internal identifier.

## What is not published

- **Texts of the risk records**, the requests that contain them and the raw answers of the models. The records were written by
  students who consented to the use of their data in research and not to publication.
- **Which risks share an author.** The article clusters the full-set intervals by author; the script therefore reproduces the point
  estimates of the full set, but not those intervals. Intervals on the validation set are reproduced.
- **Ratings of individual experts.** Only aggregated values are included, so the ICC and the variance components cannot be recomputed.

## Running the measurement on your own data

A measurement package is a folder with `config.json` (one file from `konfiguracie/`), `code/` (content of `meranie/`), `data/` and
`SHA256SUMS` of all these files. `data/` holds both JSON schemas and `poziadavky_<prompt>.jsonl.gz` (`v5` visible, `v5b` blind, `m5` control), one
request per line with `request_id`, `prompt`, `uloha` (topic, e.g. `uloha3`), `davka`, `risk_id`, `vyber_100`, `messages` and `text_sha256` (hash of the list of
message texts). Then run `bash code/setup.sh` and `sbatch code/job.sh <Run ID>`. API keys are read only from environment variables.

## License

- Code (`analyza/*.py`, `meranie/`, `requirements.txt`): MIT License, see `LICENSE`.
- Data, prompts, configurations and results (`data/`, `prompty/`, `konfiguracie/`, `analyza/vysledky/`): Creative Commons Attribution
  4.0 International (CC BY 4.0), see `LICENSE-DATA`.
