#!/usr/bin/env python3
"""Oracle qsa.npz -> qsa_L{i}.i32 files (int32 [S, 512]) in a directory, for --force-qsa."""
import os
import sys
import numpy as np
q = np.load(sys.argv[1])
os.makedirs(sys.argv[2], exist_ok=True)
for k in q.files:
    if k.endswith(".blocks"):
        np.sort(q[k].astype(np.int32), axis=1).tofile(os.path.join(sys.argv[2], f"qsa_{k.split('.')[0]}.i32"))
