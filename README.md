# watershed-next

An OpenAI-compatible server for **Qwen4-35B-A3B** that runs on an Apple Silicon Mac or an iPhone, with a memory footprint of about 2.5 GB.

The model is 34 GB at 4-bit. Each token uses only 8 of the 256 experts in each of the 40 layers. So the engine keeps the always-used weights mapped and reads the routed experts from flash as each token needs them, leaving caching to the operating system's page cache. The engine is written in C, Objective-C and Metal; the server and app are in Swift. Nothing runs in Python at inference time.

- **Mac:** a command-line server (`watershed-next-cli`).
- **iPhone:** an app with a status screen and no chat UI. Put it on a local network and point any OpenAI client at it.

Status: experimental, text only. It is tested on an M2 Max (32 GB), an M4 MacBook Air (24 GB) and an iPhone 18 Pro (12 GB).

## Performance

Decode speed is for 500 tokens after a short chat prompt (300 on the iPhone), 4-bit weights, greedy decoding. "Keep-warm" holds the GPU clock up during a request: see [How it works](#how-it-works).

| Device | Decode | Decode, keep-warm | Time to first token, 500 / 2,000 / 8,000 tokens | Peak footprint |
| --- | --- | --- | --- | --- |
| M2 Max, 32 GB | 16.9 tok/s | 27.6 tok/s | 1.4 / 3.5 / 14.9 s | 2.2-2.5 GB |
| M4 MacBook Air, 24 GB (other apps open) | 6.5-6.8 tok/s | 9.0-9.3 tok/s | 7.3 / 14.8 / 61.5 s | 2.2-2.5 GB |
| iPhone 18 Pro, 12 GB | 4.1 tok/s (hot) | 7.7 tok/s (cool), 6.4 tok/s (hot) | 7,625 tokens in 91 s (hot) | 2.6 GB |

- **Context:** 8K on the iPhone and 16K on the Mac by default. On the iPhone, a 7,625-token prompt plus 500 generated tokens ran with 3.8 GB of headroom under the 6.4 GB app limit.
- **The Air:** stayed at 6.1-6.8 tok/s through 10 minutes of continuous generation.
- **llama.cpp comparison:** on the M2 Max, llama.cpp with the whole model resident (UD-Q4_K_XL, 27 GB in RAM) decodes at 52 tok/s. This engine is slower when the whole model fits in memory. Its point is that it doesn't need to.

## Correctness

The engine was checked against a reference running the same weights: mlx-lm's Qwen4 model, in float32. The harness is in [`oracle/`](oracle/).

- **Hidden states:** per-layer cosine similarity is at least 0.999 at every layer on chat, code and Japanese prompts. Where a prompt falls short, the first divergence is a near-tie in expert routing.
- **Top-1 token:** chat 37/37, code 51/51, Japanese 35/35, tool call 234/239.
- **Long prompts:** on a 6,313-token prompt, the engine agrees with the reference on 89-91% of positions. The reference agrees with itself on 90.3% when the prompt is split into chunks differently.
- **Greedy decoding:** 200 tokens identical to the reference on chat, code and Japanese, and identical through the end of the tool call.
- **Mac vs iPhone:** four greedy requests through the API produced token-identical output on the Mac and the iPhone.
- **Tokenizer:** identical to Hugging Face `tokenizers` on 20,000+ strings, including random Unicode and special-token text.
- **Chat template:** the encoder matches Qwen's `encoding_qwen4.py` on 11 conversations, covering tools, reasoning effort and roles.

## Requirements

- An Apple Silicon Mac, macOS 15 or later. Built with Xcode 27.2 and Swift 6.4.
- The weights: [`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit), 34 GB. The engine reads `config.json`, `tokenizer.json` and `model-*.safetensors` from that folder as downloaded, with no conversion step.
- For the iPhone: iOS 18 or later, [XcodeGen](https://github.com/yonaskolb/XcodeGen), and about 35 GB free on the phone. Only the iPhone 18 Pro (12 GB) has been tested.

```bash
hf download unsloth/Qwen4-35B-A3B-MLX-4bit --local-dir models/Qwen4-35B-A3B-MLX-4bit
```

## Mac

```bash
cd Packages/WatershedNextCore
swift build -c release
.build/release/watershed-next-cli --model ../../models/Qwen4-35B-A3B-MLX-4bit
```

The server listens on port 33335. Useful options:

- `--keep-warm`: much faster decoding, at about 20% more energy per token.
- `--context N`: up to 16384.
- `--api-key KEY`
- `--prompt "..."`: answer one prompt and exit.

```bash
curl http://localhost:33335/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Why is the sky blue?"}],
  "reasoning_effort": "low"
}'
```

`scripts/check_api.py` runs a set of checks against a running server:

- tool call and tool result round trip
- prompt cache
- streaming
- thinking on and off
- error handling

## iPhone

1. In `project.yml`, set `DEVELOPMENT_TEAM` to your team and `PRODUCT_BUNDLE_IDENTIFIER` to an ID of your own. Then generate the project and build to a connected phone:

   ```bash
   xcodegen generate
   xcodebuild -project watershed-next.xcodeproj -scheme watershed-next -configuration Release \
     -destination 'id=<DEVICE-ID>' -allowProvisioningUpdates build
   xcrun devicectl device install app --device <DEVICE-ID> \
     build/Build/Products/Release-iphoneos/watershed-next.app
   ```

   The project uses `build/` as its derived-data folder only if you pass `-derivedDataPath build`. Otherwise, find the `.app` under Xcode's DerivedData.

2. Copy the model into the app's Documents folder over USB. It takes about 16 minutes at 35 MB/s:

   ```bash
   BUNDLE_ID=<your bundle id> scripts/copy_model_to_iphone.sh <DEVICE-ID> models/Qwen4-35B-A3B-MLX-4bit
   ```

3. Open the app. It shows its addresses, for example `http://192.168.1.20:33335/v1`. Use one as the base URL from any device on the same network, or on the phone's Personal Hotspot.

Notes:

- **Foreground only:** iOS doesn't let background apps use the GPU, so the app serves only while it is in the foreground. "Keep screen awake" is on by default.
- **Memory entitlement:** the app uses `increased-memory-limit`, which a free (personal) developer team can grant. A free team can't grant `extended-virtual-addressing`, so on iOS the engine maps only the always-used tensors (about 3 GB) and reads every expert with `pread`.
- **Free signing:** signing with a free team expires after 7 days. Reinstalling keeps the model, but deleting the app deletes it.
- **Launch arguments** for testing go after the bundle ID in `xcrun devicectl device process launch`:
  - `-contextLength N`
  - `-prefillChunk N`
  - `-keepWarm NO`
  - `-promptCache NO`
  - `-profile YES`

## API

| Endpoint | |
| --- | --- |
| `POST /v1/chat/completions` | Streaming (SSE) and non-streaming |
| `GET /v1/models` | |
| `GET /health` | Status, context length, memory, thermal state |

Chat completion parameters:

- **Thinking:** `reasoning_effort` (`none` / `low` / `medium` / `high` / `xhigh`), or `chat_template_kwargs.enable_thinking`. The default effort is `high`. Reasoning comes back in `reasoning_content`, separate from `content`.
- **Tools:** `tools`, `tool_choice` (`auto` / `none`), and `tool` role messages. Tool calls come back as OpenAI `tool_calls`, parsed by the same rules as Qwen's own parser.
- **Sampling:** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop` and `max_tokens`. Defaults follow the model card: thinking 1.0 / 0.95 / top-k 20; no thinking 0.7 / 0.8 / top-k 20 with presence penalty 1.5.
- **Prompt cache:** when a request extends the previous conversation, only the new tokens are prefilled. `usage.prompt_tokens_details.cached_tokens` reports the reuse.

The server is text only and takes one request at a time; other requests wait in a queue.

## How it works

Qwen4-35B-A3B has 40 layers. Each layer group is three Gated DeltaNet layers and one sparse-attention (QSA) layer, and every layer has a mixture of experts with 256 routed experts, 8 routed plus 1 shared per token. The rest of the architecture:

- **Gated residual:** a 4-stream residual with learned gates.
- **Engram:** an n-gram embedding table of 160 million rows. It stays on flash, and each token reads 16 rows of it.

Per token:

- The dense weights (attention, DeltaNet, router, shared expert, embeddings) are memory-mapped and used in place by Metal through no-copy buffers.
- For each layer, the GPU computes the router logits. The CPU picks the top 8 experts and fetches their weights from the safetensors files in parallel. On the Mac it copies pages already in memory straight from the file mapping and reads the rest with `pread`; on the iPhone every fetch is a `pread`. Then the GPU runs the experts. Fetches that hit the page cache take about 0.1-0.3 ms; reads from flash, 1-2 ms.
- There is no custom cache. The page cache decides what stays in memory.

The GPU waits on the CPU 40 times per token, and the GPU's power management responds to those gaps by lowering its clock. Keep-warm runs a light GPU loop during a request so the clock stays up. On the iPhone, where it's on by default, it raises decode from 4.1 to 6.4 tok/s.

| Folder | What it is |
| --- | --- |
| `Engine/` | The engine. Headers: `qwen4_ref.h` (model, CPU reference), `qwen4_gpu.h` (Metal path), `qwen4_bpe.h` and `qwen4_tokenizer.h` (tokenizer), `qwen4_chat.h` (chat template). Kernels: `qwen4_kernels.metal`. Also `qwen4_cli.m`, a command-line tool for parity dumps, greedy decoding and measurements (`make` builds `qwen4_ref`). |
| `Packages/WatershedNextCore/` | Swift package: the C interface (`CQwen4`), the HTTP server, OpenAI types, tool-call parsing, the engine actor, and the Mac command-line server. |
| `App/`, `project.yml` | The iOS app. |
| `oracle/` | The parity harness: the reference model, prompt sets, comparisons and tests. |
| `scripts/` | API checks, server-to-server comparison, and the model copy to the iPhone. |

## Credits

- The expert-streaming approach comes from [Flash-MoE](https://github.com/danveloper/flash-moe) and its iOS port by [Alexintosh](https://github.com/Alexintosh/flash-moe), which ran Qwen3.5-35B-A3B on an iPhone. This engine is a separate implementation for Qwen4's architecture and contains no Flash-MoE code.
- Apple's "LLM in a Flash" paper.
- The HTTP server and app structure come from [Watershed](https://github.com/mpesce/watershed).
- The reference math follows [mlx-lm](https://github.com/ml-explore/mlx-lm)'s Qwen4 implementation.
- Model: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, Apache-2.0. 4-bit build by [Unsloth](https://huggingface.co/unsloth).

## License

MIT. See [LICENSE](LICENSE). The model weights are under their own licence (Apache-2.0).
