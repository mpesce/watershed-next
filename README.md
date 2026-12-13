# watershed-next

An OpenAI-compatible server for **Qwen4-35B-A3B** that runs on an Apple Silicon Mac, an iPhone or an iPad. On a Mac it needs about 2.5 GB of memory. On the iPhone it also fills most of the app's memory allowance with recently used experts, for about 10 tok/s from a cool start. On a device with 8 GB, such as an iPad Pro with M2, it runs but slowly: about 3 tok/s, because too little of the model fits in memory and most experts come from flash.

The model is 34 GB at 4-bit. Each token uses only 8 of the 256 experts in each of the 40 layers. So the engine keeps the always-used weights mapped and reads the routed experts from flash as each token needs them. On the Mac it leaves caching to the operating system's page cache. On the iPhone it keeps recently used experts in a pool in the app's own memory. The engine is written in C, Objective-C and Metal; the server and app are in Swift. Nothing runs in Python at inference time.

- **Mac:** a command-line server (`watershed-next-cli`).
- **iPhone and iPad:** an app with a status screen and no chat UI. Put it on a local network and point any OpenAI client at it.

Status: experimental, text only. It is tested on an M2 Max (32 GB), an M4 MacBook Air (24 GB), an iPhone 18 Pro (12 GB) and an iPad Pro 11-inch with M2 (8 GB).

## Performance

Decode speed is for 500 tokens after a short chat prompt (300 on the iPhone), 4-bit weights, greedy decoding. "Keep-warm" holds the GPU clock up during a request: see [Keeping the GPU clock up](#keeping-the-gpu-clock-up-keep-warm).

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
- The weights: [`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit) at revision `f8a50650`, 34 GB. The engine reads `config.json`, `tokenizer.json` and `model-*.safetensors` from that folder as downloaded, with no conversion step.
- **Download that revision.** On 7 December 2026 Unsloth re-saved the repo in a new layout: the same quantized weights, but with new tensor names, some tensors split, and some norm weights stored 1.0 lower. The engine doesn't read that layout yet, and stops at load with `tensor ... not found`. The command below fetches the last revision before that, and skips the vision tower, which the engine doesn't use.
- For the iPhone or iPad: iOS or iPadOS 18 or later, [XcodeGen](https://github.com/yonaskolb/XcodeGen), and about 35 GB free on the device. Tested on an iPhone 18 Pro (12 GB) and an iPad Pro 11-inch with M2 (8 GB).

```bash
hf download unsloth/Qwen4-35B-A3B-MLX-4bit --revision f8a506500fc92edbc677b9155bf561745b85d942 \
  --exclude "model-vision.safetensors" --local-dir models/Qwen4-35B-A3B-MLX-4bit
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

The model is 34 GB, but a token touches only a small part of it. About 3 GB is used for every token: the attention and DeltaNet layers, the routers, the shared experts and the output head. The other 31 GB holds the routed experts and the engram table, and a token uses only a few slices of it. So the engine keeps the 3 GB in memory and reads the slices it needs from flash, token by token. Nothing is converted or repacked: it reads the safetensors files exactly as Unsloth publishes them.

### What's in the 34 GB

| Part | Size | Used per token | Where it lives |
| --- | --- | --- | --- |
| Routed experts: 40 layers × 256 experts, gate and up projections at 4-bit, down at 5-bit | 19.5 GB | 8 experts per layer: 320 experts, 608 MB | Flash, read on demand |
| Engram table: 16 hashed n-gram tables of about 10 million rows each, 4-bit | 11.5 GB | 16 rows, under 2 KB | Flash, never loaded whole |
| Everything else: attention and DeltaNet, routers (16-bit), shared experts, gated-residual weights, embedding and output head, mostly 8-bit | 3.0 GB | All of it, except the embedding (one row) | Memory-mapped and used in place by the GPU |

### The model

Qwen4-35B-A3B has a hidden size of 2,048 and 40 layers, in ten groups of three Gated DeltaNet layers followed by one QSA (sparse attention) layer. Every layer has a mixture of experts after it: a router picks 8 of 256 experts for each token, and one shared expert always runs. Each expert is a small SwiGLU network, 2,048 → 512 → 2,048, about 1.9 MB at this quantisation. Four parts are less usual:

- **Gated residual (hyper-connections).** A token carries four streams of 2,048 values instead of one, all starting as copies of its embedding. Before each attention and expert block, each stream is RMS-normalised. A small low-rank network (rank 256) gates every value of every stream, and the gated average of the four becomes the block's input. The block's output is added back to each stream with that stream's own scale, between 0 and 2, which the same small network computes for each token. After the last layer, a final mix turns the four streams into one for the output head. This per-stream normalisation takes the place of the usual layer norms before attention and the experts.
- **Gated DeltaNet**, 30 of the 40 layers. This is linear attention. Instead of a cache that grows with the context, each layer keeps a fixed state: a 128 × 128 matrix for each of its 32 heads, updated once per token, plus a short convolution. That's about 2 MB per layer, whatever the context length.
- **QSA**, the other 10 layers. Each keeps a key-value cache (2 heads of 256 values per token) and a small indexer, with one 128-value key per token and an averaged key for every block of 4 tokens. Up to 2,048 tokens of context, attention covers everything. Beyond that, each new token scores every block with the indexer and attends only to its top 512 blocks (2,048 tokens), plus the last few tokens not yet in a full block. Attention therefore costs about the same per token at 8K or 100K tokens of context. What grows is the indexer scoring, one dot product per block. The output is gated with a sigmoid.
- **Engram.** In the second layer, the model looks up the last two and the last three tokens in 16 tables, 8 for each. A hash of the token ids (multiplies and XORs, modulo a prime-sized table) picks one 128-value row from each table. The 16 rows make one 2,048-value embedding. That embedding is projected, compared with each stream to decide how much of it that stream takes, passed through a short convolution that carries over from token to token, and added to all four streams. The engine reads the 16 rows with `pread` (48 small reads per token), so the 11.5 GB table never needs to be in memory.

Only the QSA caches grow with the context: about 28 KB per token with the 16-bit cache, or 48 KB at 32-bit, including the indexer keys.

### One token, step by step

```mermaid
sequenceDiagram
    participant CPU
    participant GPU
    participant Flash
    CPU->>Flash: read the 16 engram rows
    CPU->>GPU: one command buffer for all 40 layers
    loop each of the 40 layers
        GPU->>GPU: mix the 4 streams, DeltaNet or QSA, router scores
        GPU-->>CPU: signal, scores ready
        CPU->>CPU: pick the top 8 of 256 experts
        CPU->>Flash: read the experts not already in memory
        CPU-->>GPU: signal, experts ready
        GPU->>GPU: shared expert and 8 experts, add back to the streams
    end
    GPU-->>CPU: 248,320 logits
    CPU->>CPU: sample the next token
```

1. **On the CPU:** look up the token's embedding row, hash its n-grams and read the 16 engram rows.
2. **Encode once:** all 40 layers are encoded into a single Metal command buffer and submitted. Each layer's work on the GPU is the stream mix, then DeltaNet or QSA, then a second mix, then the router's 256 scores.
3. **Hand-off:** at each layer's router, the command buffer pauses on a shared event. The CPU, waiting on that event, takes the top 8 scores, softmaxes them into weights, and makes sure all 8 experts are in GPU-visible memory. An expert is nine slices at fixed offsets in the safetensors files: weights, scales and biases for each of its three matrices. Missing experts are read in parallel on a pool of I/O threads (16 on iOS). Then the CPU signals, and the GPU carries on.
4. **Experts on the GPU:** the shared expert and the 8 routed experts run straight from where their weights sit, in a pool slot or the staging buffer, with no further copy. Their outputs are summed by router weight, and the result goes back into each stream with that stream's scale.
5. **Output:** after layer 40, the four streams are mixed into one, the output head computes 248,320 logits, and the CPU samples.

That makes 40 round trips between GPU and CPU per token. A layer can't start until its experts have arrived, and which experts it needs isn't known until the layer before it has finished. So the slowest read in each layer adds directly to the token's time. That's why read latency matters more than bandwidth: forty waits of 1-2 ms on the iPhone, or of 4-8 ms on the 8 GB iPad.

### Where the experts come from

- **Mac:** all 34 GB of shards are memory-mapped. For each expert, the engine checks with `mincore` whether its pages are already in memory. If they are, it copies the expert, in about 0.1-0.3 ms. If not, it reads it with `pread`, in 1-2 ms. With 24-32 GB of RAM, macOS's page cache ends up holding most of the experts a conversation uses, so there's no custom cache by default. The optional pool (`--expert-pool-mb`) keeps recently used experts where the GPU can use them in place, and still reads misses through the page cache. Keep it modest: a large pool takes memory the page cache would otherwise use for experts, which was slower on the Air.
- **iPhone (12 GB):** iOS gives an app far less address space. Mapping all 34 GB would need the `extended-virtual-addressing` entitlement, which a free developer team can't grant. So only the 3 GB of always-used tensors is mapped, and experts are kept in an **expert pool**: one Metal buffer of expert-sized slots, up to Metal's 4 GB buffer limit. The GPU reads experts straight from their slots. The current layer's experts are pinned. A miss is read with `F_NOCACHE` into the least recently used slot, so the page cache doesn't keep a second copy. During prefill, new experts go into the oldest slots and stay there, so a long prompt doesn't push out the experts decode keeps using. At 32K context the pool gets 3 GB, about 75% of expert bytes are found in it, and flash reads fall from 608 MB to about 150 MB per token.
- **8 GB devices:** there's no room for a pool alongside the 3 GB of weights the GPU reads every token, so experts come through the page cache. About half are found in memory (see [Performance](#performance)).

### Reading a prompt (prefill)

A prompt is processed in chunks of up to 2,048 tokens (1,024 on devices under 10 GB). For each layer, the CPU groups the chunk's tokens by expert, so each expert is read once and applied to all of its tokens in one matrix multiply. A 2,048-token chunk makes 16,384 routing choices per layer across 256 experts, so it reads nearly every expert in the model, about 19 GB. That's why larger chunks read prompts faster, and why a long context is cheaper to build up over a conversation than to paste in at once.

### The prompt cache

A DeltaNet layer's state can't be rewound to an earlier position the way a key-value cache can. So the engine keeps **snapshots** of all the recurrent state, about 66 MB each: the DeltaNet states and the engram's convolution state. The QSA caches are indexed by position, so rewinding them only means moving the position back. There are three snapshots:

- **End of the prompt**, before the generation prompt. The next turn of the same conversation picks up from here.
- **After the last generated token.** An agent that sends the previous answer back verbatim, such as a tool call, skips re-reading it.
- **End of the first message**, the system prompt and tool definitions. A new conversation with the same preamble starts from here.

A request restores the longest snapshot it extends, and `cached_tokens` in the response reports how much was reused.

### Keeping the GPU clock up (keep-warm)

Between hand-offs the GPU sits idle for a moment, 40 times per token. Its power management reads those gaps as low load and lowers the clock. Keep-warm runs a tiny kernel back to back on a second Metal queue while a request runs, so the clock stays up. On the M2 Max it raises decode from about 17 to 27 tok/s, for about 20% more energy per token. It's on by default on iOS and opt-in on the Mac (`--keep-warm`).

### Memory on iOS

iOS ends an app that goes past its memory limit, without warning, and the engine zero-fills each buffer as it allocates it, so an oversized context would end the app partway through loading. So before allocating anything, the engine adds up what the requested context needs and compares it with what iOS allows the app (`os_proc_available_memory()`). That covers the caches and working buffers, the smallest expert pool, the snapshots and 1 GB of headroom. If the context doesn't fit, loading stops with a message. On the iPhone 18 Pro, 32K needs about 3.8 GB of the 6.3 GB available, and the automatic pool then takes everything left after loading, less the headroom: about 3 GB. iPadOS can allow an app as much memory as the device has, backed by swap, so devices under 10 GB of RAM use smaller defaults that keep the weights out of swap.

### Numerics

- **Weights stay quantised in memory:** 4-, 5- and 8-bit, in groups of 64 with a scale and bias per group, as MLX stores them. The Metal kernels dequantise them on the fly, inside the matrix multiplies.
- **Arithmetic is float32**, apart from the 16-bit attention cache on iOS. The kernels are compiled with IEEE-safe math so the GPU path can be checked against the CPU reference.
- **The engine is small:** 27 Metal kernel functions in about 950 lines (the matrix multiplies are instantiated for 4-, 5- and 8-bit), the Metal pipeline in about 1,400 lines of C and Objective-C, and a CPU reference of the whole model (`qwen4_ref.h`, about 1,300 lines). The parity results under [Correctness](#correctness) come from comparing these with each other and with mlx-lm.

### Tokens in, text out

- **Tokenizer:** the engine's own byte-level BPE, loaded straight from `tokenizer.json`.
- **Chat template:** follows Qwen's `encoding_qwen4.py`, but builds the prompt directly as token ids, one segment at a time. Message text that happens to look like a control token, such as `<think>`, stays text. The prompt is never rendered to a string and tokenized again.
- **Server:** Swift, an HTTP/1.1 server on Network.framework speaking the OpenAI chat API, with streaming over server-sent events. Thinking goes into `reasoning_content`, and tool calls are parsed by the same rules as Qwen's parser. The engine runs one request at a time on its own thread, and other requests queue.

### Things that didn't help

- **Running the shared expert during the hand-off**, to overlap it with the expert reads: decode fell from 25 to 18 tok/s.
- **A large expert pool on a Mac:** 3 GB was slower than 1.5 GB on the Air, because it takes memory the page cache uses for experts.
- **The automatic pool on an 8 GB iPad:** it filled the RAM, pushed the always-used weights out, and decode fell below 1 tok/s.

### The code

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
