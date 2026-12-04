#!/usr/bin/env python3
"""Compare engine greedy decoding with the oracle's.

Usage: compare_greedy.py <oracle_prompt_dir> <engine_greedy.json> [--tokenizer FILE]
Reports the number of identical leading tokens; at the first divergence, both sides' top-2
logits (a near-tie shows as a small top-1 / top-2 gap on both sides).
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle")
    ap.add_argument("engine")
    ap.add_argument("--tokenizer")
    a = ap.parse_args()
    o = np.load(os.path.join(a.oracle, "greedy.npz"))
    e = json.load(open(a.engine))
    ref, got = [int(x) for x in o["ids"]], e["generated"]
    n = min(len(ref), len(got))
    same = next((i for i in range(n) if ref[i] != got[i]), n)
    name = os.path.basename(a.oracle.rstrip("/"))
    msg = f"{name:16s} {same}/{n} tokens identical"
    if same < n:
        ot, ov = o["top_ids"][same][:2], o["top_logits"][same][:2]
        et = e["top2"][same]
        msg += (f"; first divergence at step {same}: oracle top-2 {int(ot[0])} {ov[0]:.5f} / {int(ot[1])} {ov[1]:.5f}"
                f" (gap {ov[0] - ov[1]:.2e}), engine {et[0]} {et[1]:.5f} / {et[2]} {et[3]:.5f} (gap {et[1] - et[3]:.2e})")
    if same:  # logit agreement on the shared prefix
        d = [abs(float(o["top_logits"][i][0]) - e["top2"][i][1]) for i in range(same)]
        msg += f"; top-1 logit |diff| on the shared prefix: max {max(d):.2e}"
    print(msg)
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        print("  oracle:", repr(tok.decode(ref, skip_special_tokens=False)[:400]))
        if same < n:
            print("  engine:", repr(tok.decode(got, skip_special_tokens=False)[:400]))


if __name__ == "__main__":
    main()
