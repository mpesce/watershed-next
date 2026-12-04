#!/usr/bin/env python3
"""Prompts of an exact token length for time-to-first-token measurements: a chat turn (effort
off) asking for a summary of a slice of the bash manual, padded or cut so the whole prompt is N ids.
Usage: ttft_prompts.py --tokenizer tokenizer.json --out DIR [--lengths 500 2000 8000]
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import Builder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[500, 2000, 8000])
    a = ap.parse_args()
    b = Builder(a.tokenizer)
    man = subprocess.run("man bash | col -bx", shell=True, capture_output=True, text=True).stdout
    # Start well after the routing corpus's slice of the manual, so the two do not share text.
    body = man[len(man) // 2:]
    words = body.split(" ")
    os.makedirs(a.out, exist_ok=True)
    for n in a.lengths:
        lo, hi = 0, len(words)
        while lo < hi:  # most words whose prompt fits in n ids
            mid = (lo + hi + 1) // 2
            ids = b.build("off", [{"role": "user", "content": "Summarise this part of a manual in five bullet points:\n\n" +
                                   " ".join(words[:mid])}])
            lo, hi = (mid, hi) if len(ids) <= n else (lo, mid - 1)
        ids = b.build("off", [{"role": "user", "content": "Summarise this part of a manual in five bullet points:\n\n" +
                               " ".join(words[:lo])}])
        json.dump({"name": f"ttft_{n}", "ids": ids, "n": len(ids)}, open(os.path.join(a.out, f"ttft_{n}.json"), "w"))
        print(f"ttft_{n}: {len(ids)} ids")


if __name__ == "__main__":
    main()
