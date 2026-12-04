#!/usr/bin/env python3
"""Oracle router.npz -> int32 [S, layers, 8] for the engine's --force-router."""
import sys
import numpy as np
r = np.load(sys.argv[1])
L = len([k for k in r.files if k.endswith(".ids")])
np.stack([r[f"L{l}.ids"].astype(np.int32) for l in range(L)], axis=1).tofile(sys.argv[2])
