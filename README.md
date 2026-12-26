# SSA2: Read Only What You Select

Block-sparse decoding over a calibrated cross-layer KV code. SSA2 keeps the far tokens of a frozen language model in one
transform code shared by all layers (16× smaller than the exact keys and values, calibrated once per model, no training),
selects blocks with 8-bit post-RoPE summaries, and decodes only the selected blocks, with everything on one GPU.

Preprint: *SSA2: Read Only What You Select — Block-Sparse Decoding over a Calibrated Cross-Layer KV Code*, Akseleu Omirbay,
December 2026, v2 (`paper/`; arXiv link to follow).

## Results at a glance (RULER NIAH, pre-registered, 95% bootstrap intervals)

| model | setting | loss against the exact cache |
|---|---|---|
| Qwen2.5-1.5B | 32K, dense prefix, 160 prompts | +0.081 [0.037, 0.125] |
| Qwen2.5-3B | 32K, dense prefix, 96 prompts | −0.005 [−0.021, 0.010] |
| Qwen2.5-7B-Instruct-1M (2 × T4) | 32K, dense prefix, 96 prompts | +0.008 [−0.003, 0.018] |
| Qwen2.5-7B-Instruct-1M (2 × T4) | 64K, whole prompt through the store, 48 prompts | +0.062 [0.021, 0.120] |
| Qwen2.5-7B-Instruct-1M (2 × T4) | 32K, RULER beyond NIAH (vt, cwe, qa_1), 96 prompts | +0.022 [−0.012, 0.056] |

Limitations are stated in the paper: on 1.5B a calibration on PG-19 alone exceeds the bound (+0.115 [0.060, 0.177]), the
pre-registered length criterion fails at 512K, and the comparison with xKV is outside the range its paper claims.

## Layout

| path | content |
|---|---|
| `src/ssa2_db/` | the method (store, code, selection, prefill) |
| `.local-tools/audit/` | CPU audits of the store and its paths |
| `.local-tools/kaggle/` | composers of the Kaggle kernels of every run in the paper |
| `research/` | pre-registrations of the runs (in Russian), frozen before each GPU run |
| `paper/` | LaTeX source, generated tables and figure, result files, claim audit, reproduction guide |

## Reproduce

```
python paper/make_tables.py --check
python paper/make_figures.py
python paper/audit_claims.py
cd paper && pdflatex main.tex && pdflatex main.tex
```

See `paper/REPRODUCE.md` for the provenance of every number and for rerunning the GPU runs.

## License

Apache License 2.0 (`LICENSE`) for the code of this repository. Models, datasets and the RULER haystack keep their own terms
(`paper/REPRODUCE.md` §5).
