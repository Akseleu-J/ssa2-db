"""Shared pieces for the db28+ kernel composers (cells, preamble, metadata writer).

Kept import-light on purpose: the local smoke scripts import the composers and
exec their cell strings against a tiny model.
"""
import argparse
import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent
BOOT = (HERE.parent / "colab" / "bootstrap_cell.py").read_text(encoding="utf-8")


def _check_boot_fresh():
    """Refuse to compose with a stale bootstrap: every src/ssa2_db/*.py must be in the payload
    with identical bytes (db36 v1 failed on a missing per_query.py)."""
    import base64, gzip, json
    body = "".join(eval(ln.strip()) for ln in BOOT.split("PAYLOAD = (")[1].split("\n)")[0].splitlines() if ln.strip())
    payload = json.loads(body)
    src = HERE.parents[1] / "src" / "ssa2_db"
    stale = [p.name for p in sorted(src.glob("*.py"))
             if p.name not in payload or gzip.decompress(base64.b64decode(payload[p.name])) != p.read_bytes()]
    if stale:
        raise SystemExit(f"bootstrap_cell.py is stale for {stale}: run python .local-tools/colab/make_bootstrap.py")


_check_boot_fresh()
LADDER_FUNCS = re.search(r"LADDER_FUNCS = r'''(.*?)'''\.strip\(\)",
                         (HERE / "compose_ladder.py").read_text(encoding="utf-8"), re.S).group(1).strip()

# PG-19 test as parquet (no loading script, works with datasets>=4), pinned commit.
PG19_REPO = "emozilla/pg19-test"
PG19_REVISION = "c5e39bf32e33f9111323aa68d7d9000d22722035"

PIN = (
    "%pip uninstall -y transformers\n"
    '%pip install -q "transformers==4.57.1" "accelerate==1.10.1" "datasets==4.2.0"\n'
    "import transformers\n"
    'print("pinned transformers", transformers.__version__)'
)


def cell(cid, kind, source):
    base = {"id": cid, "cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        base["outputs"] = []
        base["execution_count"] = None
    return base


def preamble(kernel_name, out_json):
    return (r'''
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

root = Path.cwd()
if str(root / "src") not in sys.path:
    sys.path.insert(0, str(root / "src"))

import torch
import torch.nn.functional as F
import math, time, traceback, json, copy, glob, types, dataclasses

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
print("torch", torch.__version__, "| device", DEVICE)
RESULTS = {"kernel": "%s"}
OUT_JSON = Path("/kaggle/working/%s") if Path("/kaggle/working").exists() else Path("%s")


def save_results():
    OUT_JSON.write_text(json.dumps(RESULTS, indent=1, default=str))
''' % (kernel_name, out_json, out_json)).strip()


# Long, non-memorized text: PG-19 test books (pinned), fallback wikitext-103 test.
LONG_TEXT = r'''
def long_text_blocks(tok, length, n_blocks, skip=1024):
    """Up to n_blocks token blocks of `length`, one per PG-19 test book (front matter skipped)."""
    out, src = [], None
    try:
        from datasets import load_dataset
        pg = load_dataset("%s", split="test", revision="%s")
        src = "pg19-test@%s"
        for text in pg["text"]:
            ids = tok(text[: (length + skip) * 7])["input_ids"]
            if len(ids) >= length + skip:
                out.append(ids[skip: skip + length])
            if len(out) >= n_blocks:
                break
    except Exception:
        traceback.print_exc()
        out = []
    if len(out) < n_blocks:
        from datasets import load_dataset
        raw_t = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        ids = tok("\n".join(raw_t["text"]))["input_ids"]
        need = n_blocks - len(out)
        extra = [ids[i * length:(i + 1) * length] for i in range(min(need, len(ids) // length))]
        out += extra
        src = (src + "+" if src else "") + f"wikitext103-test x{len(extra)}"
    return torch.tensor(out, dtype=torch.long), src
''' % (PG19_REPO, PG19_REVISION, PG19_REVISION[:7])


def compose_args(default_slug, extra=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="account-1")
    ap.add_argument("--ckpt-dataset", default="", help="e.g. account-4/ssa2-db-ckpt (the owner account must read it)")
    ap.add_argument("--slug", default=default_slug)
    for args, kwargs in (extra or []):
        ap.add_argument(*args, **kwargs)
    return ap.parse_args()


def write_kernel(dir_name, cells, owner, slug, datasets, kernel_sources=(), enable_gpu=True):
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for c in cells:                                    # every code cell must at least compile
        if c.get("cell_type") == "code":
            src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            lines = ["pass  # " + l if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines()]
            compile(chr(10).join(lines), f"<{dir_name}:{c.get('id')}>", "exec")   # SyntaxError -> no kernel
    out = HERE / dir_name
    out.mkdir(exist_ok=True)
    (out / f"{dir_name}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": f"{dir_name}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true" if enable_gpu else "false",
        "enable_internet": "true",
        "dataset_sources": [d for d in datasets if d],
        "competition_sources": [],
        "kernel_sources": list(kernel_sources),
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{dir_name} composed: {meta['id']} | datasets: {meta['dataset_sources'] or 'none'}")
    return meta
