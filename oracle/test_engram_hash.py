#!/usr/bin/env python3
"""Engram hash test: row indices from the engine against mlx-lm's NGramEmbedding.

Builds NGramEmbedding from config.json alone (its 16 tables are replaced by a recorder, so
nothing is read or allocated), runs the reference hash on token sequences with EOS runs and
edge ids, in one call and in cached chunks, and compares with the engine's --engram-rows
output for the same chunking.

Usage: test_engram_hash.py --model DIR --engine PATH/qwen4_ref [--n 1000] [--seed 0]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import mlx.core as mx
import numpy as np

from mlx_lm.models.qwen4_exp.config import TextArgs
from mlx_lm.models.qwen4_exp.layers import NGramEmbedding


class RowRecorder:
    def __init__(self, store, h):
        self.store, self.h = store, h

    def __call__(self, rows):
        self.store[self.h] = np.array(rows).astype(np.int64)
        return mx.zeros((*rows.shape, 1))


class ChunkCache(list):
    """The slots NGramEmbedding uses: cache[3] is the token history."""
    lengths = None


def reference_rows(emb, ids, chunks):
    store = {}
    emb.ngram_embedding = [RowRecorder(store, h) for h in range(emb.ngram_heads)]
    out = []
    cache = ChunkCache([None] * 4) if chunks else None
    for c0, c1 in chunks or [(0, len(ids))]:
        emb(mx.array(ids[c0:c1])[None], cache)
        out.append(np.stack([store[h][0] for h in range(emb.ngram_heads)], axis=-1))
    return np.concatenate(out, axis=0)


def make_ids(n, vocab, eos, rng):
    ids = rng.integers(0, vocab, size=n)
    # EOS: single, doubled, and at the very start and end; edge ids 0 and vocab - 1.
    for p in rng.choice(n, size=n // 25, replace=False):
        ids[p] = eos
    for p in rng.choice(n - 1, size=n // 100, replace=False):
        ids[p] = ids[p + 1] = eos
    ids[0], ids[-1], ids[5], ids[6] = eos, eos, 0, vocab - 1
    return [int(x) for x in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.model, "config.json")))
    args = TextArgs.from_dict(cfg["text_config"])
    ple_index = 0
    emb = NGramEmbedding(args, ple_layer_index=ple_index)
    eos = emb.eos_token_id
    rng = np.random.default_rng(a.seed)
    ids = make_ids(a.n, args.vocab_size, eos, rng)

    whole = reference_rows(emb, ids, None)
    chunk = 37
    chunks = [(c, min(c + chunk, a.n)) for c in range(0, a.n, chunk)]
    cached = reference_rows(emb, ids, chunks)
    assert (whole == cached).all(), "reference: chunked and whole-sequence rows differ"
    sizes = np.array(emb.head_vocab_sizes)
    assert (whole >= 0).all() and (whole < sizes).all(), "reference row out of range"

    ok = True
    with tempfile.TemporaryDirectory() as td:
        pf = os.path.join(td, "ids.json")
        json.dump({"name": "engram_hash", "ids": ids}, open(pf, "w"))
        for ch in (a.n, chunk, 1):
            out = os.path.join(td, f"rows_{ch}.i64")
            subprocess.run([a.engine, "--model", a.model, "--prompt", pf, "--engram-rows", out,
                            "--chunk", str(ch)], check=True, stderr=subprocess.DEVNULL)
            got = np.fromfile(out, dtype=np.int64).reshape(whole.shape)
            bad = np.argwhere(got != whole)
            print(f"chunk {ch:5d}: {whole.size - len(bad)}/{whole.size} rows identical over {a.n} positions"
                  + (f"; first diff at (pos, head) {tuple(bad[0])}" if len(bad) else ""))
            ok &= not len(bad)
    n_eos = sum(1 for t in ids if t == eos)
    print(f"{a.n} n-grams, {n_eos} EOS tokens; reference whole == reference chunked: True")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
