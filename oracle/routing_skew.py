#!/usr/bin/env python3
"""Routing skew (share of activations on the most-used experts, per layer) from the engine's --router-out files (int32 [S, layers, topk]).

Per layer: the share of all routed activations that go to the most-used 10% and 25% of experts
(uniform routing gives 10% and 25%), and how many experts cover 80% of activations. Also prose vs
code: the same shares, and how much of the code hot set (top 25%) is also in the prose hot set.
Usage: routing_skew.py --dir DIR [--experts 256] [--layers 40] [--topk 8] [--tsv OUT]
"""
import argparse
import json
import os

import numpy as np


def shares(counts):
    """counts: [L, E] -> top10, top25, n80 per layer."""
    E = counts.shape[1]
    s = -np.sort(-counts, axis=1)
    tot = s.sum(1, keepdims=True)
    cum = np.cumsum(s, axis=1) / tot
    k10, k25 = int(round(0.10 * E)), int(round(0.25 * E))
    n80 = (cum < 0.80).sum(1) + 1
    return cum[:, k10 - 1], cum[:, k25 - 1], n80, k10, k25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--tsv")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dir, "manifest.json")))
    L, E, K = a.layers, a.experts, a.topk
    counts = {"all": np.zeros((L, E), np.int64), "prose": np.zeros((L, E), np.int64), "code": np.zeros((L, E), np.int64)}
    ntok = {"all": 0, "prose": 0, "code": 0}
    for m in man:
        f = os.path.join(a.dir, m["name"] + ".router.i32")
        if not os.path.exists(f):
            print(f"missing {f}")
            continue
        r = np.fromfile(f, np.int32).reshape(-1, L, K)
        assert r.shape[0] == m["n"], (f, r.shape, m["n"])
        assert r.min() >= 0 and r.max() < E
        for l in range(L):
            c = np.bincount(r[:, l, :].ravel(), minlength=E)
            counts["all"][l] += c
            counts[m["kind"]][l] += c
        ntok["all"] += m["n"]
        ntok[m["kind"]] += m["n"]
    print(f"tokens: {ntok['all']} ({ntok['prose']} prose, {ntok['code']} code); {L} layers, {E} experts, top-{K}")
    res = {k: shares(v) for k, v in counts.items() if ntok[k]}
    t10, t25, n80, k10, k25 = res["all"]
    hot = lambda c: set(np.argsort(-c)[:k25])
    overlap = [len(hot(counts["prose"][l]) & hot(counts["code"][l])) / k25 for l in range(L)] if ntok["prose"] and ntok["code"] else [float("nan")] * L
    never = (counts["all"] == 0).sum(1)
    hdr = (f"layer\ttop10%({k10})\ttop25%({k25})\texperts_for_80%\tunused\tprose_top10%\tprose_top25%\tcode_top10%\tcode_top25%"
           f"\thot25_overlap_prose_code")
    lines = [hdr]
    for l in range(L):
        row = [l, f"{100 * t10[l]:.1f}", f"{100 * t25[l]:.1f}", int(n80[l]), int(never[l])]
        for k in ("prose", "code"):
            row += [f"{100 * res[k][0][l]:.1f}", f"{100 * res[k][1][l]:.1f}"] if k in res else ["", ""]
        row.append(f"{100 * overlap[l]:.0f}")
        lines.append("\t".join(map(str, row)))
    print("\n".join(lines))
    print(f"mean over layers: top 10% of experts take {100 * t10.mean():.1f}% of activations (min {100 * t10.min():.1f}, "
          f"max {100 * t10.max():.1f}); top 25% take {100 * t25.mean():.1f}% (min {100 * t25.min():.1f}, max "
          f"{100 * t25.max():.1f}); 80% of activations need {n80.mean():.0f} experts on average "
          f"({100 * n80.mean() / E:.0f}% of {E}); prose/code hot-set overlap {100 * np.nanmean(overlap):.0f}%")
    if a.tsv:
        open(a.tsv, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
