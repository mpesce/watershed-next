"""Fetch one tensor from a Hugging Face safetensors file with an HTTP range request."""
import json
import urllib.request

import numpy as np

_DT = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I64": np.int64,
       "U32": np.uint32, "I32": np.int32, "U8": np.uint8}


def fetch(repo, headers_json, name):
    h = json.load(open(headers_json))[name]
    start = 8 + h["header_len"] + h["data_offsets"][0]
    end = 8 + h["header_len"] + h["data_offsets"][1] - 1
    url = f"https://huggingface.co/{repo}/resolve/main/{h['file']}"
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                               "User-Agent": "st-tensor-reader"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    a = np.frombuffer(raw, dtype=_DT[h["dtype"]]).reshape(h["shape"])
    if h["dtype"] == "BF16":
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return a
