#!/usr/bin/env python3
"""Fetch safetensors headers over HTTP range requests (no weight download).

Usage: st_headers.py <hf_repo> <index.json> <out.json>
Writes {tensor_name: {"file", "dtype", "shape", "data_offsets", "header_len"}}.
"""
import json
import struct
import sys
import urllib.request


def fetch_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                               "User-Agent": "st-header-reader"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    repo, index_path, out_path = sys.argv[1:4]
    wm = json.load(open(index_path))["weight_map"]
    files = sorted(set(wm.values()))
    out = {}
    for f in files:
        url = f"https://huggingface.co/{repo}/resolve/main/{f}"
        n = struct.unpack("<Q", fetch_range(url, 0, 7))[0]
        hdr = json.loads(fetch_range(url, 8, 8 + n - 1))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            v["file"] = f
            v["header_len"] = n
            out[k] = v
        print(f, "tensors:", len(hdr) - ("__metadata__" in hdr), file=sys.stderr)
    json.dump(out, open(out_path, "w"), indent=0)


if __name__ == "__main__":
    main()
