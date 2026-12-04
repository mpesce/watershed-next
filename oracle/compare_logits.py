#!/usr/bin/env python3
"""Top-1 agreement between two logits.npz files (e.g. oracle whole-prompt vs oracle chunked)."""
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
x, y = a["top_ids"][:, 0], b["top_ids"][:, 0]
n = min(len(x), len(y))
same = x[:n] == y[:n]
lp = np.abs((a["top_logits"][:n, 0] - a["lse"][:n]) - (b["top_logits"][:n, 0] - b["lse"][:n]))
print(f"top-1: {same.sum()}/{n} = {same.mean() * 100:.2f}% same" + ("" if same.all() else f"; first diff at {int(np.argmin(same))}")
      + f"; top-1 log-prob |diff| (each side's own top-1) max {lp.max():.2e} mean {lp.mean():.2e}")
