#!/usr/bin/env python3
"""Compare an engine dump against an oracle dump, layer by layer.

Engine dump directory layout (written by the engine's --dump-dir option):
  <name>.f32        float32 [P, dim] for each hidden tensor named as in the oracle's hidden.npz,
                    rows in the order of the oracle's meta.json "positions"
  router_ids.i32    int32 [S, L*8]  (layer-major: layer l at cols l*8 .. l*8+7, sorted by weight)
  engram_rows.i64   int64 [S, 16]
  qsa_L{i}.i32      int32 [S, 512]  selected block ids sorted ascending, -1 padded
  logits_top.i32    int32 [S, 64]   and logits_top.f32 float32 [S, 64]; logits_lse.f32 [S]

Usage: compare.py <oracle_prompt_dir> <engine_dump_dir> [--threshold 0.999]
Prints per-tensor min / median cosine over positions, flags the first tensor in forward
order that falls below the threshold, and the top-1 logit agreement.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

ORDER = ["h_in", "ple", "attn_x", "attn_inject", "attn_out", "mlp_x", "mlp_inject", "moe_out", "h_out"]


def tensor_order(names):
    def key(n):
        if n == "emb":
            return (-1, 0)
        if n == "final":
            return (10**6, 0)
        m = re.match(r"L(\d+)\.(\w+)", n)
        return (int(m[1]), ORDER.index(m[2]))
    return sorted(names, key=key)


def cosine_rows(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.where(den > 0, num / np.maximum(den, 1e-300), 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle")
    ap.add_argument("engine")
    ap.add_argument("--threshold", type=float, default=0.999)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.oracle, "meta.json")))
    P = len(meta["positions"])
    hid = np.load(os.path.join(a.oracle, "hidden.npz"))
    first_fail = None
    rows = []
    for name in tensor_order(hid.files):
        f = os.path.join(a.engine, name + ".f32")
        if not os.path.exists(f):
            continue
        ref = hid[name].astype(np.float32)
        got = np.fromfile(f, dtype=np.float32)
        if got.size != ref.size:
            print(f"{name}: size mismatch engine {got.size} vs oracle {ref.shape}")
            first_fail = first_fail or name
            continue
        got = got.reshape(ref.shape)
        c = cosine_rows(ref, got)
        rel = np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-30)
        worst = int(np.argmin(c))
        rows.append((name, c.min(), np.median(c), rel, meta["positions"][worst]))
        if c.min() < a.threshold and first_fail is None:
            first_fail = name
    for name, cmin, cmed, rel, wpos in rows:
        flag = "  <-- below threshold" if cmin < a.threshold else ""
        if a.verbose or flag or name.endswith(("h_out", "final", "emb")):
            print(f"{name:18s} cos min {cmin:.6f} med {cmed:.6f}  rel.err {rel:.2e}  worst pos {wpos}{flag}")
    print(f"compared {len(rows)} tensors over {P} positions; first below {a.threshold}: {first_fail}")

    # Router agreement
    rf = os.path.join(a.engine, "router_ids.i32")
    if os.path.exists(rf):
        r = np.load(os.path.join(a.oracle, "router.npz"))
        S = meta["n"]
        got = np.fromfile(rf, dtype=np.int32).reshape(S, -1, 8)
        agree = []
        for l in range(got.shape[1]):
            ref = r[f"L{l}.ids"].astype(np.int32)
            same = np.array([set(x) == set(y) for x, y in zip(ref, got[:, l])])
            agree.append(same.mean())
        agree = np.array(agree)
        print(f"router: same expert set at {agree.mean() * 100:.2f}% of (token, layer); worst layer {agree.argmin()} at {agree.min() * 100:.2f}%")

    ef = os.path.join(a.engine, "engram_rows.i64")
    if os.path.exists(ef) and os.path.exists(os.path.join(a.oracle, "engram.npz")):
        ref = np.load(os.path.join(a.oracle, "engram.npz"))["rows"]
        got = np.fromfile(ef, dtype=np.int64).reshape(ref.shape)
        bad = np.argwhere(ref != got)
        print(f"engram rows: {ref.size - len(bad)}/{ref.size} identical" + (f"; first diff at (pos, head) {tuple(bad[0])}" if len(bad) else ""))

    qf = os.path.join(a.oracle, "qsa.npz")
    if os.path.exists(qf):
        q = np.load(qf)
        for k in sorted([k for k in q.files if k.endswith(".blocks")], key=lambda s: int(s[1:].split(".")[0])):
            i = k.split(".")[0]
            f = os.path.join(a.engine, f"qsa_{i}.i32")
            if not os.path.exists(f):
                continue
            ref = q[k]
            got = np.fromfile(f, dtype=np.int32).reshape(ref.shape)
            diff = np.array([set(x) != set(y) for x, y in zip(ref, got)])
            ties = q[i + ".kth"] == q[i + ".next"]
            print(f"QSA {i}: {diff.sum()} of {len(diff)} queries differ; of those, {(diff & ties).sum()} have an exact score tie at the boundary")

    lf = os.path.join(a.engine, "logits_top.i32")
    if os.path.exists(lf):
        lg = np.load(os.path.join(a.oracle, "logits.npz"))
        ref = lg["top_ids"][:, 0]
        got = np.fromfile(lf, dtype=np.int32).reshape(-1, 64)[:, 0]
        n = min(len(ref), len(got))
        same = ref[:n] == got[:n]
        print(f"top-1 logits: {same.sum()}/{n} = {same.mean() * 100:.2f}% same" + ("" if same.all() else f"; first diff at position {int(np.argmin(same))}"))
        # Log-probability of the oracle's top-1 token under both, where the engine also has it in its top 64.
        gt = np.fromfile(lf, dtype=np.int32).reshape(-1, 64)[:n]
        gv = np.fromfile(os.path.join(a.engine, "logits_top.f32"), dtype=np.float32).reshape(-1, 64)[:n]
        glse = np.fromfile(os.path.join(a.engine, "logits_lse.f32"), dtype=np.float32)[:n]
        rlp = lg["top_logits"][:n, 0] - lg["lse"][:n]
        hit = gt == ref[:n, None]
        has = hit.any(1)
        glp = np.where(has, (gv * hit).sum(1) - glse, np.nan)
        d = np.abs(glp - rlp)[has]
        print(f"top-1 log-prob |engine - oracle|: max {d.max():.2e}, mean {d.mean():.2e} over {has.sum()} positions;"
              f" |lse diff| max {np.abs(glse - lg['lse'][:n]).max():.2e}")


if __name__ == "__main__":
    main()
