"""Needle positions of the 512K prompts of db64b (E-090), from the RULER prompts saved with the run.

The prompts themselves hold the RULER haystack (Paul Graham essays) and are not redistributed; this script writes only the
distance of every answer needle from the end of its prompt, in tokens (by character position, scaled to the prompt's token
count), and whether the answer contained it. Output: paper/results/db64b_needles.json (with the sha256 of each source file).

Usage: python paper/derive_needles.py      (needs logs/db_mvp/kaggle/<db64b folder>/ruler_data from the Kaggle run)
"""
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_tables as mt                                         # noqa: E402

d = mt.LOGS / mt.SOURCES["db64b"]
out = {"source": mt.SOURCES["db64b"], "results_sha256": mt.SHA["db64b"], "prompts": []}
for s in mt.R["db64b"]["samples"]:
    f = d / "ruler_data" / str(s["L"]) / s["task"] / "validation.jsonl"
    raw = f.read_bytes()
    row = [r for r in map(json.loads, raw.decode("utf-8").splitlines()) if r["index"] == s["index"]][0]
    assert row["outputs"] == s["refs"]
    text = row["input"]
    out["prompts"].append({"task": s["task"], "index": s["index"], "n_tokens": s["n_tokens"], "source_sha256": hashlib.sha256(raw).hexdigest(),
                           "needles": [{"distance_tokens": round((len(text) - text.find(r)) / len(text) * s["n_tokens"]),
                                        "found": r in s["ssa2"]["pred"]} for r in s["refs"]]})
p = mt.ROOT / "paper" / "results" / "db64b_needles.json"
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(p.relative_to(mt.ROOT), sum(len(x["needles"]) for x in out["prompts"]), "needles")
