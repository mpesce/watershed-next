# oracle: the parity harness

These are the scripts used to check the engine against a reference running the same weights. The reference is mlx-lm's Qwen4 model (`qwen4_exp`) on the Unsloth MLX 4-bit build, in float32.

Requirements:

- Python 3.12 and NumPy.
- [`tokenizers`](https://pypi.org/project/tokenizers/) for the tokenizer and chat tests.
- For `qwen4_oracle.py`, [MLX](https://github.com/ml-explore/mlx) and an mlx-lm with Qwen4 support. It was developed against mlx-lm main @ 3c5fda5 plus PR #2140; use a release that includes Qwen4 if there is one.

The reference keeps the engram tables and routed experts on disk, reading them per call from the safetensors files. That keeps its memory use within a 32 GB Mac.

Run every script with `--help` for its arguments; all paths are arguments.

| Script | What it does |
| --- | --- |
| `prompts.py` | Builds the prompt set as token ids (never as rendered strings). |
| `qwen4_oracle.py` | The reference: per-layer hidden states, logits, routing and QSA block selections for a prompt, plus greedy decoding. |
| `compare.py` | Compares an engine dump (`Engine/qwen4_ref --dump`) with a reference dump, layer by layer: cosine similarity and top-1 agreement. |
| `compare_logits.py` | Top-1 agreement between two logits files, for example the reference against itself with different chunking. |
| `compare_greedy.py` | Engine greedy decoding against the reference's. |
| `router_to_i32.py`, `qsa_to_i32.py` | Turn the reference's expert and QSA block choices into files for the engine's `--force-router` / `--force-qsa`. They separate real errors from near-ties during bisection. |
| `test_tokenizer.py` | The C tokenizer (`Engine/qwen4_tok_test`) against Hugging Face `tokenizers`. |
| `test_chat_encode.py` | The C chat encoder against Qwen's `encoding_qwen4.py`, which ships with the model. |
| `test_engram_hash.py` | Engram row indices from the engine against mlx-lm's. |
| `test_generation.py` | Generation through the engine CLI: thinking on and off, tool-call round trip, loop detection. |
| `test_structured.py` | Valid-JSON and valid-tool-call rates over 50 prompts. |
| `ttft_prompts.py` | Prompts of an exact token length, for time-to-first-token measurements. |
| `routing_skew.py` | Per-layer share of expert activations on the most-used 10% and 25% of experts, from `--router-out` files. |
| `st_headers.py`, `st_fetch.py` | Read safetensors headers, or a single tensor, from Hugging Face with HTTP range requests. |

A typical check on one prompt:

```bash
python prompts.py MODEL/tokenizer.json prompts/                                   # prompts/chat.json, ...
python qwen4_oracle.py prefill --model MODEL --prompts prompts/chat.json --out ref  # writes ref/chat/
../Engine/qwen4_ref --model MODEL --gpu --prompt prompts/chat.json \
    --positions ref/chat/meta.json --dump eng/chat
python compare.py ref/chat eng/chat
```
