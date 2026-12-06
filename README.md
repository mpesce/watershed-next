# watershed-next

An OpenAI-compatible server for **Qwen4-35B-A3B** that runs on an Apple Silicon Mac, an iPhone or an iPad. On a Mac it needs about 2.5 GB of memory. On the iPhone it also fills most of the app's memory allowance with recently used experts, for about 10 tok/s from a cool start. On a device with 8 GB, such as an iPad Pro with M2, it runs but slowly: about 3 tok/s, because too little of the model fits in memory and most experts come from flash.

The model is 34 GB at 4-bit. Each token uses only 8 of the 256 experts in each of the 40 layers. So the engine keeps the always-used weights mapped and reads the routed experts from flash as each token needs them. On the Mac it leaves caching to the operating system's page cache. On the iPhone it keeps recently used experts in a pool in the app's own memory. The engine is written in C, Objective-C and Metal; the server and app are in Swift. Nothing runs in Python at inference time.

- **Mac:** a command-line server (`watershed-next-cli`).
- **iPhone and iPad:** an app with a status screen and no chat UI. Put it on a local network and point any OpenAI client at it.

Status: experimental, text only. It is tested on an M2 Max (32 GB), an M4 MacBook Air (24 GB), an iPhone 18 Pro (12 GB) and an iPad Pro 11-inch with M2 (8 GB).

## Performance

Decode speed is for 500 tokens after a short chat prompt (300 on the iPhone), 4-bit weights, greedy decoding. "Keep-warm" holds the GPU clock up during a request: see [How it works](#how-it-works).

| Device | Decode | Decode, keep-warm | Time to first token, 500 / 2,000 / 8,000 tokens | Peak footprint |
| --- | --- | --- | --- | --- |
| M2 Max, 32 GB | 16.9 tok/s | 27.6 tok/s | 1.4 / 3.5 / 14.9 s | 2.2-2.5 GB |
| M4 MacBook Air, 24 GB (other apps open) | 6.5-6.8 tok/s | 9.0-9.3 tok/s | 7.3 / 14.8 / 61.5 s | 2.2-2.5 GB |
| M4 MacBook Air, 24 GB, 96K context, 1.5 GB expert pool | not measured | 13.9 tok/s | 87,983 tokens in 848 s | 5.9 GB |
| iPhone 18 Pro, 12 GB | not measured | 10.1 tok/s (cool start), 8.9 tok/s (second request) | 15,984 tokens in 173 s, 29,984 in 360 s | 5.4 GB |
| iPad Pro 11-inch (M2), 8 GB, 16K context, no expert pool | not measured | about 3 tok/s (2.7-3.6) | 3,580 tokens in 89 s | 1.9 GB |

- **Context:** by default 32K on the iPhone, and 16K on the Mac and on devices with less than 10 GB of RAM. On the iPhone, a fact hidden in a 29,984-token prompt was found, with the footprint about 1 GB under the 6.4 GB app limit. Reading a prompt that long takes 6 minutes, so in practice a long context builds up over turns through the prompt cache.
- **iPhone expert pool:** the default gives experts all the memory left after loading, less 1 GB: 3.0 GB at 32K context. About 75% of expert bytes are then used in place, and flash reads fall from 608 MB to about 150 MB per token. Without it (the previous release), the iPhone decoded at 7.7 tok/s cool and 6.4 hot, in 2.6 GB. The pool makes the app the largest process on the phone, so iOS ends background processes to make room.
- **Cooling:** decode speed depends on temperature. Over 10 minutes of continuous generation from a cool start, in heat-wave ambient, the phone gave 11.4 tok/s in the first minute and settled at about 7.5 tok/s from minute 4. It works best atop a block of ice (a tea towel in between, for the condensation): 11.6 tok/s at first, settling at about 8. We don't recommend this as a deployment strategy. 🤷 The other iPhone figures above were measured on the block.
- **8 GB devices are slow: about 3 tok/s.** On an iPad Pro with M2 and 8 GB, iPadOS allowed the app all 8 GB, backed by swap. So the iPhone settings passed the memory check, then thrashed: the always-used weights were pushed out of memory and decode fell below 1 tok/s. On devices with less than 10 GB of RAM the app now defaults to 16K context, no expert pool and 1,024-token prefill batches, and the iPad decodes at about 3 tok/s in 1.9 GB. Its GPU needs about 50 ms a token, close to the Air; the rest is waiting for experts. Only about half of them are found in memory, and each read from its flash takes 4-8 ms, against 1-2 ms on the iPhone. A 1 GB pool gained nothing, and a 2 GB pool about 10% while iPadOS ended its own services for memory. Context size made no measurable difference between 8K and 32K. The iPad, too, was measured on the ice block.
- **The Air:** with default settings and other apps open, it stayed at 6.1-6.8 tok/s through 10 minutes of continuous generation. With other apps closed and `--context 98304 --kv-half --keep-warm --expert-pool-mb 1500`, it decodes at 13.9 tok/s, against 12.5 without the pool, in 5.9 GB of app memory. A fact hidden in an 87,983-token prompt was found; reading it took 14 minutes. A bigger pool is slower on a Mac: 3 GB gave 13.3 tok/s, because the pool takes memory macOS would otherwise use to cache experts.
- **llama.cpp comparison:** on the M2 Max, llama.cpp with the whole model resident (UD-Q4_K_XL, 27 GB in RAM) decodes at 52 tok/s. This engine is slower when the whole model fits in memory. Its point is that it doesn't need to.

## Correctness

The engine was checked against a reference running the same weights: mlx-lm's Qwen4 model, in float32. The harness is in [`oracle/`](oracle/).

- **Hidden states:** per-layer cosine similarity is at least 0.999 at every layer on chat, code and Japanese prompts. Where a prompt falls short, the first divergence is a near-tie in expert routing.
- **Top-1 token:** chat 37/37, code 51/51, Japanese 35/35, tool call 234/239.
- **Long prompts:** on a 6,313-token prompt, the engine agrees with the reference on 89-91% of positions. The reference agrees with itself on 90.3% when the prompt is split into chunks differently.
- **Greedy decoding:** 200 tokens identical to the reference on chat, code and Japanese, and identical through the end of the tool call.
- **Mac vs iPhone:** four greedy requests of up to 200 tokens through the API produced token-identical output on the Mac and the iPhone. A longer, 300-token generation split at a near-tie ("pasted" against "inserted") after about 200 tokens. The previous release splits at the same token, so this comes from the two GPUs, not from a change.
- **16-bit attention cache on the iPhone:** to leave more memory for experts, the iPhone keeps the attention cache in 16-bit by default. Against the 32-bit reference it picks the same top token at 361 of 362 positions, but greedy output matches for fewer tokens: 200, 187, 71 and 74 of 200 on chat, code, Japanese and tool call. That misses this section's thresholds. For comparison, mlx-lm running the same weights in its native bfloat16 matches the reference for 23, 29, 30 and 56 tokens. The Mac stays at 32-bit by default, with the results above.
- **Tokenizer:** identical to Hugging Face `tokenizers` on 20,000+ strings, including random Unicode and special-token text.
- **Chat template:** the encoder matches Qwen's `encoding_qwen4.py` on 11 conversations, covering tools, reasoning effort and roles.

## Requirements

- An Apple Silicon Mac, macOS 15 or later. Built with Xcode 27.2 and Swift 6.4.
- The weights: [`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit), 34 GB. The engine reads `config.json`, `tokenizer.json` and `model-*.safetensors` from that folder as downloaded, with no conversion step.
- For the iPhone or iPad: iOS or iPadOS 18 or later, [XcodeGen](https://github.com/yonaskolb/XcodeGen), and about 35 GB free on the device. Tested on an iPhone 18 Pro (12 GB) and an iPad Pro 11-inch with M2 (8 GB).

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
- `--context N`: up to 32768.
- `--expert-pool-mb N`: keep N MB of recently used experts in memory and use them in place. On a Mac, misses still go through the page cache, so a modest pool works best: 1500 on a 24 GB Air.
- `--io-threads N`: expert reads in flight.
- `--kv-half`: the 16-bit attention cache (the iPhone default).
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
- **Memory check:** before loading, the app works out how much memory the chosen context needs and compares it with what iOS allows the app. At the default 32K it needs about 3.8 GB, against 6.3 GB available on the iPhone 18 Pro. If a device has too little, the app shows a message instead of being shut down by iOS partway through loading. iPadOS may allow an app as much memory as the device has, backed by swap, so on an iPad the check passes easily; the smaller defaults for devices under 10 GB keep it out of swap.
- **Free signing:** signing with a free team expires after 7 days. Reinstalling keeps the model, but deleting the app deletes it.
- **Launch arguments** for testing go after the bundle ID and a `--` in `xcrun devicectl device process launch` (without the `--`, devicectl takes them as its own options):
  - `-contextLength N`
  - `-prefillChunk N`
  - `-keepWarm NO`
  - `-promptCache NO`
  - `-profile YES`
  - `-expertPoolMB N`: `0` turns the pool off; the default is `auto`, or off on a device with less than 10 GB of RAM. A negative number can't be passed: iOS reads a value starting with `-` as the next argument.
  - `-ioThreads N`
  - `-kvHalf NO`: the 32-bit attention cache.
  - `-benchMatmul YES`: time Metal 4 tensor-op matrix multiplies before loading (diagnostics).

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
- On the Mac, by default, there is no custom cache: the page cache decides what stays in memory. The optional pool (`--expert-pool-mb`) keeps recently used experts in place, and misses are still read through the page cache.
- On the iPhone, the expert pool is a fixed block of app memory holding recently used experts. The GPU reads an expert where it sits, with no copy. A miss is read straight into a free slot, bypassing the page cache, so nothing is held twice. During a long prompt, new experts go in at the old end of the pool, so prefill doesn't flush the experts decode needs. A custom expert cache was reported to slow down an earlier iPhone port of Qwen3.5. This one avoids the copies and the double caching, and measured 30-40% faster than leaving it to the page cache.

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
