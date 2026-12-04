#!/usr/bin/env python3
"""Qwen4-35B-A3B oracle: mlx-lm's qwen4_exp model (main + PR #2140) on the unsloth MLX
4-bit weights, with two changes that do not touch the math:

* The 16 engram tables (11.5 GB) and the routed experts (19.5 GB) stay on disk. They are
  read per call from the safetensors files (numpy memmap) and fed to the same MLX ops
  (mx.dequantize / mx.gather_qmm) that the resident modules would use.
* Activations run in float32 by default: every floating parameter (norm weights, quant
  scales and biases, router, conv) is cast to float32. bf16 -> f32 is exact, so the
  weights are unchanged; only the arithmetic precision differs. --dtype bfloat16 keeps
  the checkpoint dtype.

Subcommands:
  prefill  run each prompt in one forward pass (no cache) and dump per-layer and
           sub-layer tensors, QSA selections, engram rows and top-k logits.
  greedy   prefill with the cache, then greedy-decode N tokens; dump ids and top-k logits.

Layer indexing in the dumps: layer i is model.layers[i] (0-based, 40 layers). Layer 1
holds the engram (PLE). QSA layers are 3, 7, ..., 39. See DUMP_FORMAT below.
"""
import argparse
import glob
import json
import math
import os
import struct
import sys
import time

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from mlx_lm.layers import moe as _moe
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.common import swiglu
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.qwen4_exp import layers as QL
from mlx_lm.utils import load_model

DUMP_FORMAT = """
Per prompt directory <out>/<name>/:
  meta.json            ids, dump positions, dtype, shapes
  hidden.npz           (positions P = meta['positions'])
    emb               [P, 2048]   token embedding (before tiling to 4 streams)
    L{i}.h_in         [P, 8192]   4 streams entering layer i (stream s = cols s*2048:(s+1)*2048)
    L{i}.ple          [P, 8192]   (i == 1 only) engram output added to the streams
    L{i}.attn_x       [P, 2048]   attention-side gated mix (the token mixer's input)
    L{i}.attn_inject  [P, 4]      per-stream scale for the mixer output
    L{i}.attn_out     [P, 2048]   GatedDeltaNet / QSA output (after out_proj / o_proj)
    L{i}.mlp_x        [P, 2048]   MLP-side gated mix (router and experts' input)
    L{i}.mlp_inject   [P, 4]
    L{i}.moe_out      [P, 2048]   MoE output (routed + gated shared expert)
    L{i}.h_out        [P, 8192]   streams leaving layer i
    final             [P, 2048]   hyper_connection_mixer output (lm_head input)
  router.npz           L{i}.ids [S, 8] int16 (sorted by weight, descending), L{i}.w [S, 8] f32
  engram.npz           rows [S, 16] int64: row index into each head's table (heads 0-7: 2-gram, 8-15: 3-gram)
  qsa.npz              (only when S > 2048) L{i}.blocks [S, 512] int32 selected block ids,
                       -1 where fewer than 512 blocks are eligible (sorted ascending);
                       L{i}.kth [S] f32 lowest selected score, L{i}.next [S] f32 best unselected
  logits.npz           top_ids [S, 64] int32, top_logits [S, 64] f32, lse [S] f32
"""

TOPK_LOGITS = 64

# ---------------------------------------------------------------------------
# Safetensors on disk


class Tensors:
    def __init__(self, model_dir):
        self.meta = {}
        for f in sorted(glob.glob(os.path.join(model_dir, "model-*.safetensors"))):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            for k, v in hdr.items():
                if k != "__metadata__":
                    self.meta[k] = (f, 8 + n + v["data_offsets"][0], v["dtype"], tuple(v["shape"]))

    def memmap(self, name):
        f, off, dt, shape = self.meta[name]
        npdt = {"U32": np.uint32, "BF16": np.uint16, "F32": np.float32, "F16": np.float16}[dt]
        return np.memmap(f, dtype=npdt, mode="r", offset=off, shape=shape)


def _bf16(a):
    return mx.array(np.ascontiguousarray(a)).view(mx.bfloat16)


class DiskQEmbedding(nn.Module):
    """A quantized embedding table read row by row from disk (same math as
    nn.QuantizedEmbedding: dequantize the gathered rows)."""

    def __init__(self, T, prefix, head, dtype, bits, group_size, recorder):
        super().__init__()
        self._w = T.memmap(prefix + ".weight")
        self._s = T.memmap(prefix + ".scales")
        self._b = T.memmap(prefix + ".biases")
        self._dtype, self._bits, self._gs = dtype, bits, group_size
        self._head, self._rec = head, recorder

    def __call__(self, rows):
        r = np.array(rows).astype(np.int64)
        flat = r.reshape(-1)
        w = mx.array(np.ascontiguousarray(self._w[flat]))
        s, b = _bf16(self._s[flat]), _bf16(self._b[flat])
        if self._dtype != mx.bfloat16:
            s, b = s.astype(self._dtype), b.astype(self._dtype)
        out = mx.dequantize(w, s, b, group_size=self._gs, bits=self._bits)
        self._rec.engram_rows(self._head, r)
        return out.reshape(*r.shape, -1)


class DiskSwitchGLU(nn.Module):
    """SwitchGLU with the expert stacks read from disk, only for the experts used in
    this call. Same ops as mlx_lm.layers.moe.SwitchGLU / QuantizedSwitchLinear."""

    PROJS = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, T, prefix, dtype, bits, group_size, stats):
        super().__init__()
        self._mm = {p: tuple(T.memmap(f"{prefix}.{p}.{n}") for n in ("weight", "scales", "biases"))
                    for p in self.PROJS}
        self._dtype, self._bits, self._gs, self._stats = dtype, bits, group_size, stats

    def _load(self, p, uniq):
        w, s, b = self._mm[p]
        W = mx.array(np.ascontiguousarray(w[uniq]))
        S, B = _bf16(s[uniq]), _bf16(b[uniq])
        if self._dtype != mx.bfloat16:
            S, B = S.astype(self._dtype), B.astype(self._dtype)
        self._stats["expert_bytes"] += len(uniq) * (W.nbytes // len(uniq) + 2 * S.size // len(uniq) * 2)
        return W, S, B

    def __call__(self, x, indices):
        idx_np = np.array(indices)
        uniq = np.unique(idx_np)
        remap = mx.array(np.searchsorted(uniq, idx_np).astype(np.uint32))
        P = {p: self._load(p, uniq) for p in self.PROJS}

        def mm(x, p, idx, sort):
            W, S, B = P[p]
            return mx.gather_qmm(x, W, S, B, rhs_indices=idx, transpose=True,
                                 group_size=self._gs, bits=self._bits[p], sorted_indices=sort)

        x = mx.expand_dims(x, (-2, -3))
        do_sort = remap.size >= 64
        idx, inv = remap, None
        if do_sort:
            x, idx, inv = _moe._gather_sort(x, remap)
        x_up = mm(x, "up_proj", idx, do_sort)
        x_gate = mm(x, "gate_proj", idx, do_sort)
        x = mm(swiglu(x_gate, x_up), "down_proj", idx, do_sort)
        if do_sort:
            x = _moe._scatter_unsort(x, inv, remap.shape)
        return x.squeeze(-2)


# ---------------------------------------------------------------------------
# Recording


class Recorder:
    def __init__(self):
        self.active = False
        self.positions = None
        self.hidden, self.router, self.qsa = {}, {}, {}
        self.engram = {}
        self.layer = None

    def take(self, name, a):
        if not self.active:
            return
        a = a[0, self.positions] if a.ndim == 3 else a[self.positions]
        self.hidden[name] = np.array(a.astype(mx.float32))

    def engram_rows(self, head, rows):
        if self.active:
            self.engram[head] = rows[0]

    def router_ids(self, layer, idx, w):
        if not self.active:
            return
        idx, w = np.array(idx[0]), np.array(w[0].astype(mx.float32))
        order = np.argsort(-w, axis=-1, kind="stable")
        self.router[f"L{layer}.ids"] = np.take_along_axis(idx, order, -1).astype(np.int16)
        self.router[f"L{layer}.w"] = np.take_along_axis(w, order, -1)


REC = Recorder()

_orig_indexer_call = QL.QSAIndexer.__call__


def _indexer_call(self, x, cache=None):
    out = _orig_indexer_call(self, x, cache)
    if REC.active and out is not None and cache is None:
        _record_qsa(self, x, out)
    return out


QL.QSAIndexer.__call__ = _indexer_call


def _record_qsa(ix, x, out):
    """Selected block ids, plus the score margin at the top-k boundary (no-cache path:
    the same formulas as QSAIndexer.__call__)."""
    tok, valid = out
    B, S, _ = x.shape
    r, k = ix.compress_ratio, ix.block_topk
    qk = ix.index_qk_proj(x)
    split = ix.n_heads * ix.head_dim
    q = qk[..., :split].reshape(B, S, ix.n_heads, ix.head_dim)
    raw_k = qk[..., split:].reshape(B, S, ix.head_dim)
    n_blocks = S // r
    blocks = raw_k[:, : n_blocks * r].reshape(B, n_blocks, r, ix.head_dim)
    bk = blocks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
    bk = ix.block_rope(ix.k_layernorm(bk))
    q = ix.q_layernorm(q).transpose(0, 2, 1, 3)
    q = ix.rope(q, offset=0).astype(mx.float32)
    n_complete = (1 + mx.arange(S)) // r
    kths, nexts = [], []
    for s0 in range(0, S, 512):
        sc = q[:, :, s0:s0 + 512] @ bk[:, None].astype(mx.float32).swapaxes(-1, -2)
        sc = mx.maximum(sc, 0).sum(axis=1) / math.sqrt(ix.head_dim)
        sc = mx.where(mx.arange(n_blocks) < n_complete[s0:s0 + 512, None], sc, -mx.inf)
        srt = mx.sort(sc, axis=-1)[0]  # ascending
        kk = min(k, n_blocks)
        kths.append(np.array(srt[:, n_blocks - kk]))
        nexts.append(np.array(srt[:, n_blocks - kk - 1]) if n_blocks > kk else np.full((srt.shape[0],), -np.inf, np.float32))
    picked = np.array(valid[0])  # [S, (k+1)*r]
    ids = np.array(tok[0])[:, : k * r : r] // r
    pick_any = picked[:, : k * r].reshape(S, k, r).any(-1)
    # A picked block can have all positions masked only if it is the -inf filler.
    ids = np.where(pick_any, ids, -1)
    ids.sort(axis=-1)
    i = REC.layer
    REC.qsa[f"L{i}.blocks"] = ids.astype(np.int32)
    REC.qsa[f"L{i}.kth"] = np.concatenate(kths)
    REC.qsa[f"L{i}.next"] = np.concatenate(nexts)


# ---------------------------------------------------------------------------
# Forward pass with recording (same steps as Qwen4ExpModel / DecoderLayer / SparseMoeBlock)


def moe_forward(mlp, x, layer):
    logits = mlp.gate(x.astype(mx.float32))
    idx = mx.argpartition(-logits, mlp.top_k - 1, axis=-1)[..., : mlp.top_k]
    idx = mx.stop_gradient(idx)
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    REC.router_ids(layer, idx, w)
    out = (mlp.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
    return out + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)


def layer_forward(layer, i, h, mask, conv_mask, cache, ids):
    REC.layer = i
    REC.take(f"L{i}.h_in", h)
    if layer.ple is not None:
        p = layer.ple(h, ids, cache, mask=conv_mask)
        REC.take(f"L{i}.ple", p)
        h = h + p
    x, inject = layer.attn_hyper_connection(h)
    REC.take(f"L{i}.attn_x", x)
    REC.take(f"L{i}.attn_inject", inject)
    if layer.layer_type == "linear_attention":
        x = layer.linear_attn(x, conv_mask, cache)
    else:
        x = layer.self_attn(x, mask, cache)
    REC.take(f"L{i}.attn_out", x)
    h = QL._inject(h, x, inject)
    x, inject = layer.mlp_hyper_connection(h)
    REC.take(f"L{i}.mlp_x", x)
    REC.take(f"L{i}.mlp_inject", inject)
    x = moe_forward(layer.mlp, x, i)
    REC.take(f"L{i}.moe_out", x)
    h = QL._inject(h, x, inject)
    REC.take(f"L{i}.h_out", h)
    mx.eval(h)
    return h


def model_forward(model, ids, cache=None):
    m = model.model
    h = m.embed_tokens(ids)
    if cache is None:
        cache = [None] * len(m.layers)
    attn_cache = cache[m.first_attention]
    mask = create_attention_mask(h, cache=attn_cache[0] if attn_cache is not None else None)
    conv_mask = create_ssm_mask(h, cache=cache[m.first_linear])
    REC.take("emb", h)
    h = mx.tile(h, (1, 1, m.hc))
    for i, (layer, c) in enumerate(zip(m.layers, cache, strict=True)):
        h = layer_forward(layer, i, h, mask, conv_mask, c, ids)
    out = m.hyper_connection_mixer(h)
    REC.take("final", out)
    return out


def topk_logits(model, out, chunk=256):
    """Top-k logits and log-sum-exp per position, without materialising [S, vocab]."""
    S = out.shape[1]
    ids, vals, lses = [], [], []
    for s0 in range(0, S, chunk):
        lg = model.lm_head(out[:, s0:s0 + chunk]).astype(mx.float32)[0]
        top = mx.argpartition(-lg, TOPK_LOGITS - 1, axis=-1)[:, :TOPK_LOGITS]
        tv = mx.take_along_axis(lg, top, axis=-1)
        order = mx.argsort(-tv, axis=-1)
        ids.append(np.array(mx.take_along_axis(top, order, -1)).astype(np.int32))
        vals.append(np.array(mx.take_along_axis(tv, order, -1)))
        lses.append(np.array(mx.logsumexp(lg, axis=-1)))
    return np.concatenate(ids), np.concatenate(vals), np.concatenate(lses)


# ---------------------------------------------------------------------------
# Loading


def load(model_dir, dtype):
    T = Tensors(model_dir)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    q = cfg["quantization"]
    model, _ = load_model(__import__("pathlib").Path(model_dir), lazy=True, strict=True)
    stats = {"expert_bytes": 0}
    for i, layer in enumerate(model.model.layers):
        pre = f"model.layers.{i}.mlp.switch_mlp"
        bits = {p: q.get(f"{pre}.{p}", {}).get("bits", q["bits"]) for p in DiskSwitchGLU.PROJS}
        layer.mlp.switch_mlp = DiskSwitchGLU(T, pre, dtype, bits, q["group_size"], stats)
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            for h in range(len(emb.ngram_embedding)):
                name = f"model.layers.{i}.ple.ple_embedding.ngram_embedding.{h}"
                qq = q.get(name, {"bits": q["bits"], "group_size": q["group_size"]})
                emb.ngram_embedding[h] = DiskQEmbedding(T, name, h, dtype, qq["bits"], qq["group_size"], REC)
    if dtype != mx.bfloat16:
        model.update(tree_map(lambda p: p.astype(dtype) if mx.issubdtype(p.dtype, mx.floating) else p,
                              model.parameters()))
    mx.eval(model.parameters())
    n_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    print(f"resident parameters: {n_bytes / 1e9:.2f} GB ({dtype})", file=sys.stderr)
    return model, stats


def default_positions(S):
    if S <= 512:
        return np.arange(S)
    pos = set(range(64)) | set(range(0, S, 16)) | set(range(S - 64, S))
    pos |= {p for p in range(2040, 2060) if p < S}
    return np.array(sorted(pos))


def run_prefill(model, stats, prompt, out_dir, dump_dtype):
    ids = mx.array(prompt["ids"])[None]
    S = ids.shape[1]
    REC.__init__()
    REC.active, REC.positions = True, mx.array(default_positions(S))
    t0 = time.time()
    out = model_forward(model, ids)
    top_ids, top_vals, lse = topk_logits(model, out)
    dt = time.time() - t0
    REC.active = False
    d = os.path.join(out_dir, prompt["name"])
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "hidden.npz"), **{k: v.astype(dump_dtype) for k, v in REC.hidden.items()})
    np.savez(os.path.join(d, "router.npz"), **REC.router)
    if REC.engram:
        np.savez(os.path.join(d, "engram.npz"), rows=np.stack([REC.engram[h] for h in sorted(REC.engram)], -1))
    if REC.qsa:
        np.savez(os.path.join(d, "qsa.npz"), **REC.qsa)
    np.savez(os.path.join(d, "logits.npz"), top_ids=top_ids, top_logits=top_vals, lse=lse)
    meta = {"name": prompt["name"], "ids": prompt["ids"], "n": S,
            "positions": REC.positions.tolist(), "hidden_dtype": str(np.dtype(dump_dtype)),
            "seconds": dt, "expert_bytes_read": stats["expert_bytes"], "format": DUMP_FORMAT}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    print(f"{prompt['name']:16s} S={S:5d}  {dt:6.1f}s  argmax[-1]={top_ids[-1, 0]}", file=sys.stderr)


def run_greedy(model, prompt, out_dir, n_new):
    REC.__init__()
    ids = mx.array(prompt["ids"])[None]
    cache = model.make_cache()
    t0 = time.time()
    # Only the last position's logits: [S, vocab] in float32 would be gigabytes.
    out = model.lm_head(model.model(ids, cache=cache)[:, -1:]).astype(mx.float32)
    gen, tops, tvals = [], [], []
    for _ in range(n_new):
        lg = out[0, -1]
        top = mx.argsort(-lg)[:TOPK_LOGITS]
        tops.append(np.array(top).astype(np.int32))
        tvals.append(np.array(lg[top]))
        nxt = int(top[0])
        gen.append(nxt)
        out = model(mx.array([[nxt]]), cache=cache).astype(mx.float32)
        mx.eval(out)
    dt = time.time() - t0
    d = os.path.join(out_dir, prompt["name"])
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "greedy.npz"), ids=np.array(gen, np.int32),
             top_ids=np.stack(tops), top_logits=np.stack(tvals))
    json.dump({"prompt": prompt["name"], "n_new": n_new, "generated": gen, "seconds": dt},
              open(os.path.join(d, "greedy.json"), "w"))
    print(f"{prompt['name']:16s} greedy {n_new} tokens in {dt:.1f}s", file=sys.stderr)
    return gen


def run_chunked(model, prompt, out_dir, chunk):
    """mlx-lm's own cached forward pass, chunk by chunk; logits only. The oracle against itself
    with a different summation order (oracle self-consistency)."""
    ids = prompt["ids"]
    cache = model.make_cache()
    t0 = time.time()
    tops, vals, lses = [], [], []
    for s0 in range(0, len(ids), chunk):
        h = model.model(mx.array(ids[s0:s0 + chunk])[None], cache=cache)
        mx.eval(h, [c.state for c in cache])
        t, v, l = topk_logits(model, h)
        tops.append(t), vals.append(v), lses.append(l)
    d = os.path.join(out_dir, prompt["name"])
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "logits.npz"), top_ids=np.concatenate(tops), top_logits=np.concatenate(vals),
             lse=np.concatenate(lses))
    print(f"{prompt['name']:16s} chunked ({chunk}) prefill in {time.time() - t0:.1f}s", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prefill", "greedy", "chunked"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", nargs="+", required=True, help="prompt json files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--dump-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()
    dtype = getattr(mx, a.dtype)
    model, stats = load(a.model, dtype)
    for pf in a.prompts:
        prompt = json.load(open(pf))
        if a.cmd == "prefill":
            run_prefill(model, stats, prompt, a.out, np.dtype(a.dump_dtype))
        elif a.cmd == "chunked":
            run_chunked(model, prompt, a.out, a.chunk)
        else:
            run_greedy(model, prompt, a.out, a.tokens)


if __name__ == "__main__":
    main()
