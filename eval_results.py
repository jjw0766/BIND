"""Per-category chrF++ (BIND's own chrf_corpus, as in evaluate.ipynb), average over categories, mean latency.
usage: python eval_results.py results/xxx.csv [more.csv ...]"""
import sys

import pandas as pd

from src.metrics.ChrF import chrf_corpus

for f in sys.argv[1:]:
    df = pd.read_csv(f).fillna("")
    cats = sorted(set(df["category"]))
    scores = {c: chrf_corpus(df[df.category == c]["pred"].tolist(), df[df.category == c]["true"].tolist())["f1"] * (1 if chrf_corpus(["a"], ["a"])["f1"] > 1 else 100) for c in cats}
    print(f)
    print(" ".join(f"{c}={s:.2f}" for c, s in scores.items()), f"| avg={sum(scores.values()) / len(scores):.2f}",
          f"| exact={(df.pred == df.true).mean():.3f} | {df.times.mean():.4f} s/sent" if "times" in df else "")
