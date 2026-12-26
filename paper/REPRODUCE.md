# Reproducing the SSA2 paper

This package reproduces every number of `paper/main.tex` from the result files of the pre-registered runs, and describes how to
rerun those runs. Nothing in the paper's tables is typed by hand.

## 1. What is where

| path | content |
|---|---|
| `src/ssa2_db/` | the method: `real_store.py` (store, SSA selection, block cache, long-chunk prefill), `code_store.py` / `transform_code.py` (the cross-layer code, bit allocation, packing), `xkv_code.py` (our xKV implementation), `latent_store.py`, `latent_train.py` |
| `.local-tools/audit/` | local audits of the store and its paths (CPU); the kernels run the same audits in their smoke versions |
| `.local-tools/kaggle/compose_db*.py` | one composer per run: writes the Kaggle notebook and its `kernel-metadata.json` |
| `research/PREREG_DB*.md` | the pre-registration of each run (question, data, arms, decision rule, acceptance, cost), frozen before the GPU run |
| `paper/results/` | copies of the 14 result files used by the paper (2.8 MB) and `db64b_needles.json` |
| `paper/make_tables.py`, `paper/make_figures.py` | the paper's tables (`paper/tables/`) and figure (`paper/figures/`) from the result files |
| `paper/audit_claims.py` | checks every measured number of the text against the result files |
| `paper/CLAIMS.md` | the claim registry (in Russian): each number → result file; E-0xx refer to the internal research log |

## 2. Regenerate the paper from the result files (CPU, minutes)

Python 3.11+, `numpy`, `matplotlib`; a LaTeX distribution with `adjustbox`.

```
python paper/make_tables.py            # writes paper/tables/*.tex
python paper/make_tables.py --check    # fails if a committed table differs from the result files
python paper/make_figures.py           # writes paper/figures/length_7b.pdf
python paper/audit_claims.py           # 87 checks: every measured number of the text against the JSON
cd paper && pdflatex main.tex && pdflatex main.tex
```

The scripts read `logs/db_mvp/kaggle/<run>/` if present and fall back to `paper/results/<run>/`. Every generated table names the
sha256 of its source files in its header.

## 3. Provenance of every result

All runs are on Kaggle (NVIDIA T4; the accelerator "GPU T4 x2" has two cards; the 7B runs use both). Each result file records
the sha256 of the boot code and of every file of `src/ssa2_db` that the kernel ran (`boot_sha256`, `ssa2_db_files_sha256`), the
RULER commit and the haystack hash.

| paper | run | composer | kernel | pre-registration | result file (sha256, first 16) |
|---|---|---|---|---|---|
| Table 1–2, 1.5B; Table 3 1.5B step / cache / int4 | db58 | `compose_db58.py` | `ssa2-db-58-main-table-v1` | `PREREG_DB58.md` | `db58-20261221T112411Z` e232fa99c243c789 |
| §5.5 1.5B at 64K / 128K; Table 3 1.5B (shifts) | db59 | `compose_db59.py` | `ssa2-db-59-long-prompts-v1` | `PREREG_DB59.md` | `db59-20261222T015147Z` 4688bc3395062931 |
| Table 1–2, 3B; Table 3 3B | db60 | `compose_db60.py` | `ssa2-db-60-second-model-v1` | `PREREG_DB60.md` | `db60-20261223T021748Z` 0c1b8c90a5a637c6 |
| §5.2 xKV, 1.5B | db61a | `compose_db61.py --model 1.5b` | `ssa2-db-61a-xkv-qwen15b-v1` | `PREREG_DB61.md` | `db61a-20261223T081446Z` 74267ae7828347b6 |
| §5.2 xKV, 3B | db61b | `compose_db61.py --model 3b` | `ssa2-db-61b-xkv-qwen3b-v1` | `PREREG_DB61.md` | `db61b-20261223T090641Z` fb6dec169bedfd46 |
| Table xKV (by rank) | db61d | `compose_db61d.py` | `ssa2-db-61d-xkv-diag-qwen15b-v1` | `DIAG_DB61D.md` | `db61d-20261223T115620Z` fa562a6339336772 |
| Table xKV (int4) | db61e | `compose_db61e.py` | `ssa2-db-61e-xkv-int4-qwen15b-v1` | `DIAG_DB61D.md` (follow-up) | `db61e-20261223T141219Z` 23713e29f972c748 |
| Table 1–2, 7B; Table 3 7B | db62 | `compose_db62.py` | `ssa2-db-62-qwen7b-1m-v1` | `PREREG_DB62.md` | `db62-20261224T113706Z` 14b7f84f93b855f6 |
| prefill rule (C, T) | db63a, db63a2 | `compose_db63a.py`, `compose_db63a2.py` | `ssa2-db-63a-prefill-speed-v1`, `ssa2-db-63a2-prefill-speed-v1` | `PREREG_DB63A.md`, `PREREG_DB63A2.md` | (fit constants in `compose_db64.py`) |
| §5.5 7B at 64K | db63 | `compose_db63.py` | `ssa2-db-63-qwen7b-1m-length-v1` | `PREREG_DB63.md` | `db63-20261225T143107Z` a2d964cc11efbdff |
| §5.5 7B at 128K / 256K | db64a | `compose_db64.py --hay`, then `--part a` | `ssa2-db-64-haystack-v1`, `ssa2-db-64-qwen7b-long-a-v1` | `PREREG_DB64.md` | `db64-20261225T175205Z` cf0c41566ed1ea15 |
| §5.5 7B at 512K; needle depth | db64b | `compose_db64.py --part b` | `ssa2-db-64-qwen7b-long-b-v1` | `PREREG_DB64.md` | `db64-20261225T175327Z` be8d35ae0bb63042 |
| §5.5b beyond NIAH, 7B (Table beyond) | db65 | `compose_db65.py` | `ssa2-db-65-qwen7b-beyond-niah-v1` | `PREREG_DB65.md` | `db65-20261226T115923Z` 9a33640576c9f25e |
| §5.5c calibration text, 1.5B (Table calib) | db66 | `compose_db66.py` | `ssa2-db-66-pg19-calibration-v1` | `PREREG_DB66.md` | `db66-20261226T095440Z` 825e673762387cec |
| §5.4 whole-store decoding (older code) | db51 | `compose_db51.py` | `ssa2-db-51-real-store-v1` | `PREREG_DB51.md` | `db51-20261217T160439Z` 7ac7302ce97522fd |

Changes of plan made after seeing data are disclosed in the paper: the prefill rule (Sec. 2.5) and the reach of 256K after the
pre-registered length criterion failed at 512K (Sec. 5.5).

## 4. Rerunning a GPU run

1. Compose the smoke version (CPU, no quota): `python .local-tools/kaggle/compose_dbNN.py --smoke --owner <your Kaggle user>`.
   It runs on a tiny random model with the real tokenizer and checks the pipeline end to end, including the audits; its prompts
   are the real prompts of the GPU run.
2. Push it with the Kaggle CLI (`kaggle kernels push -p .local-tools/kaggle/dbNNsmoke`) and check `smoke_verdict` = OK in its
   result file.
3. Compose and push the GPU version (`--owner <your user>` without `--smoke`). Kernel sources named in `kernel-metadata.json`
   must exist under your account: db58–db61 attach the RULER essay file from an earlier kernel output, db64 attaches the
   haystack kernel (`compose_db64.py --hay --owner <your user>`, a CPU kernel, push it first).
4. Each kernel writes `dbNN_results.json`; its analysis cell applies the pre-registered rule and prints `FINAL VERDICT`.

Measured run time (`total_sec` of each result file, without the model download): db58 6.8 h, db59 9.2 h, db60 4.6 h,
db61a 3.8 h, db61b 5.7 h, db61d 1.9 h, db61e 1.2 h, db62 4.9 h, db63 8.9 h, db64a 8.0 h, db64b 8.5 h, db65 4.4 h, db66 2.6 h (db62–db65 on 2 × T4).
Kaggle gives 30 GPU hours per account per week.

Determinism: greedy decoding, fixed seeds for RULER and calibration; numbers can differ in the last digit across PyTorch / CUDA
versions. The kernels pin `transformers==4.57.1` (cell "pin") and record the PyTorch version.

## 5. Inputs and licenses

| input | source | license |
|---|---|---|
| Qwen2.5-1.5B | huggingface.co/Qwen/Qwen2.5-1.5B | Apache-2.0 |
| Qwen2.5-3B | huggingface.co/Qwen/Qwen2.5-3B | Qwen Research License (`qwen-research`), not Apache-2.0 |
| Qwen2.5-7B-Instruct-1M | huggingface.co/Qwen/Qwen2.5-7B-Instruct-1M | Apache-2.0 |
| RULER (commit db43f92) | github.com/NVIDIA/RULER | Apache-2.0 (code) |
| RULER haystack: Paul Graham essays (sha256 8d31e1b6…) | downloaded by RULER's script from paulgraham.com and the NIAH repository | no license stated; **not redistributed in `paper/`** |
| PG-19 (calibration text) | github.com/google-deepmind/pg19 | Apache-2.0 (the release) |
| SSA (block scoring rule) | github.com/jonsmirl/ssa | Apache-2.0 |

The result files in `paper/results/` hold scores, short model answers (≤ 300 characters), timings and hashes, not the prompts.
`db64b_needles.json` holds only needle distances, derived by `paper/derive_needles.py` from the saved prompts.

**Composed notebooks.** The notebooks themselves are not in the repository: the composers write them. Those of db59–db66
embed part of the RULER haystack at compose time, so that the kernels run without a download; the haystack is not
redistributed here.

**Redaction.** Kaggle account names in input paths of three result files (db58, db64a, db64b) are replaced by neutral labels
(`account-N`); the hashes above are those of the redacted files, and the tables are generated from them.

The code of this repository is licensed under the Apache License 2.0 (`LICENSE`). The license covers our code only, not the
models, datasets or the RULER haystack listed above.
