# Local model runtime

This page explains how bibr runs models on your own machine: the model servers
it starts, how they share a GPU, which model revisions it pins, speculative
decoding, its ONNX models, and how to try a retrained model. It is reference
material for tuning or debugging a local setup. For the settings most people
need, see [Configuration](configuration.md). For which model runs on which
card, see [Choosing an extraction model](extraction-models.md).

## Managed local servers

The local OCR backends and `--llm local` start their model server as a child
process that listens on `127.0.0.1` at a fixed port. The vLLM and llama.cpp
servers get a new random API key at every launch. bibr passes the key through
the server's environment, not its command line, so other users on the machine
cannot call them. Rapid-MLX, vllm-mlx and MLX-VLM servers run without a key.
`OCR_API_KEY` goes only to an OCR endpoint you configure (`--ocr-url` or
`OCR_BASE_URL`), never to a server that bibr manages.

If the port already has a server that lists the requested model, bibr reuses
it and logs a warning that it did not start that server. A reused server
receives your documents, so stop any server there that you did not start
yourself. Two pipelines in one Python process, such as an open `bibr.Chewer`
and a `bibr.chew()` call, share the vLLM or llama.cpp server that the first one
started; it stops when the pipeline that started it closes. bibr does not share
a server that rejects its unauthenticated probe with HTTP 401 and was not
started by this process, which is usually a server that another bibr process
started with its own key. Stop that server or configure a free port.

The Rapid-MLX OCR backends (`glm-rapid-mlx`, `paddle-rapid-mlx`) restart their
server every `OCR_RAPID_MLX_RECYCLE_AFTER` regions (default 80). This releases
memory that Rapid-MLX's vision cache would otherwise leak. bibr can restart only
a server it started, so these backends refuse a server that is already running
on their port, including one that another pipeline in the same process started.
`paddle-mlx-vlm` shares its port and model with `paddle-rapid-mlx`, so it
refuses a Rapid-MLX or vllm-mlx server it finds there too; an MLX-VLM server is
still reused. To fix this, stop that server, move the port
(`OCR_RAPID_MLX_PORT`, or `OCR_PADDLE_MLX_PORT` for the Paddle backends), or set
`OCR_RAPID_MLX_RECYCLE_AFTER=0` so that the Rapid-MLX backends reuse the server
without restarts. Each refusal is logged as a warning that names the port. The
automatic `local` chain reports only which candidates failed, and then tries
the next one.

Each server writes its stderr to a private log file in the system temp
directory, and bibr logs the path when the server starts. A Rapid-MLX server
keeps a single log file for the whole run, across all of its restarts.

The managed llama.cpp servers default to full GPU offload, flash attention,
and `q8_0` KV-cache quantization. OCR uses one parallel slot. The LLM can use
two slots with a unified KV cache and n-gram speculative decoding when the
installed server supports those flags, otherwise it uses one slot. Override
individual flags with
`OCR_LLAMA_CPP_EXTRA_ARGS` / `LLM_LLAMA_CPP_EXTRA_ARGS` (user flags replace the
matching defaults). On older GPUs (Pascal / GTX 10-series) PyTorch may fall
back to CPU for layout/NER while llama.cpp still uses the GPU — that is
expected; install a CUDA build of `llama-server` and skip the `gpu` extra.

The managed llama.cpp server starts the LLM with thinking off
(`--reasoning off`, or `--reasoning-budget 0` on older builds, plus
`--chat-template-kwargs '{"enable_thinking": false}'`) when the installed
build supports it, and `bibr setup` also writes
`LLM_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'` for the fine-tuned models. Rapid-MLX
has a separate `LLM_RAPID_MLX_MODEL` default (`qwen3.5-4b-4bit`) when no local
model was explicitly configured.

`bibr chew`, `bibr batch` and `bibr mcp` stop the managed servers they started
when the command ends, including on Ctrl-C, SIGTERM (`kill`, `docker stop`,
`timeout`, an MCP host stopping `bibr mcp`) and SIGHUP (a closed terminal or SSH
session). A `bibr chew` or `bibr mcp` stopped by a signal exits with 128 plus its
number (143 for SIGTERM) and `bibr batch` exits 130 as after Ctrl-C; in a systemd
unit, set `SuccessExitStatus=130 143` so that `systemctl stop` counts as a clean
stop.

## GPU memory on a shared card

### How the shares are sized

A managed vLLM LLM server and the managed
`paddle-vllm` OCR server each reserve a share of GPU memory. The LLM server
takes at most 0.85 of the card (see below); PaddleOCR-VL takes about 5 GB, so
0.16 of a 32 GB card, 0.21 of 24 GB and 0.32 of 16 GB. A vLLM server starts
only when its whole share is free, and the rest of the card holds bibr's
layout, sentence and reference models, which stay on the GPU between chunks
when `onnxruntime-gpu` is installed. Unless the two shares leave at least 6 GB
of the card for those models, bibr stops the server that is running before
starting the other: in a batch, each chunk's OCR stops the LLM server and that
chunk's LLM stage starts it again. With the LLM at 0.85 the shares fit only on
cards of about 80 GB. So when you have not set the LLM's share, bibr lowers its
cap to the largest that fits beside PaddleOCR-VL and those 6 GB (0.65 of a
32 GB card, 0.76 of 48 GB), and both servers stay up for the run. It does so
only where the LLM would then start with at least 1 GiB more than its minimum
budget: on a 32 GB card the 4B student needs about 24.4 GiB free when the run
starts. A 24 GB card would leave it about 11.4 GiB, so there, and on smaller
cards, the two servers keep taking turns. They also do with a share you set
that does not fit, in the aggressive memory mode, and for a model with no
minimum budget (one bibr's registry does not list, without
`LLM_LOCAL_MIN_VRAM_GB`). The shares are sized from the card that `CUDA_VISIBLE_DEVICES`
exposes; when bibr cannot tell which card that is (cards of different sizes
numbered in CUDA's default fastest-first order), PaddleOCR-VL keeps 0.92 and
the servers take turns. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` or select the card
by UUID to avoid that.

The LLM server works out its share each time it starts, from the GPU memory
free at that moment. It takes at most 0.85 of the card, and less when the card
is busier: the share leaves room for vLLM's brief extra use while it starts
(0.75 GiB for the 4B student's builds, 1 GiB for the 2B) and for bibr's
models. That room is 6 GB less what bibr's models already hold, and at least
1 GB: about 0.71 of a free 24 GB card and 0.78 of a free 32 GB card. When that
does not leave the model its minimum budget (11.0 GiB for the 4B student,
6.0 GiB for its W4A16 build, 6.25 GiB for the 2B; more with
[speculative decoding](#speculative-decoding-on-vllm)), a server that takes
turns with PaddleOCR-VL drops to the minimum while bibr's models keep at least
1 GB, since it starts again beside them in the next chunk. A server that stays
up for the run (with cloud OCR, an OCR server at `--ocr-url` or GLM-OCR, or
beside a managed PaddleOCR-VL server under the lower cap above) keeps
that room: it usually starts in the first chunk, before bibr's models have
grown to the 5 GB or so they reach in a batch. Beside its PaddleOCR-VL server
on an RTX 5090 the 4B student started at 0.61 of the card, a 19.2 GiB budget.
So on a 24 GB card that also
runs a PaddleOCR-VL server at `--ocr-url` (about 5.4 GB), the 4B student just
fits (it needs 17.25 GiB, and about 17.7 are free) with an 11.3 GiB budget,
below MTP's minimum; with a desktop on the card as well it does not, and its
W4A16 build does. When the share does not fit, the start fails at once with an
error that says how much memory was free and how much it needs, that chunk's
papers fail, and the next chunk tries again. Set `LLM_LOCAL_MEM_FRACTION` to start the
LLM server at exactly that share instead. `--gpu-memory-utilization` in
`LLM_VLLM_EXTRA_ARGS` sets the share too, but bibr does not take it into account when it
judges whether the OCR server fits beside the LLM.

### Checks before each chunk

The LLM server starts after a chunk's OCR, and OCR only adds to what bibr
holds. So while the LLM server is down, bibr checks before each chunk's OCR
whether the memory free then could start it. When it could not, the chunk's
papers fail with the same error before any OCR runs, and the check is made
again before the next chunk, which goes ahead once enough memory is free. A
server already listening on the LLM server's port (`LLM_VLLM_PORT`) is never
checked: the start reuses one that serves the model, such as one another
pipeline in the same process started, without asking for memory.

### Minimum budgets

The minimum comes from bibr's model registry, which lists the published
builds with the smallest budget each was measured to start with: a first
start, before vLLM has filled its compile cache, that served one
32,768-token request on an RTX 3090, rounded up to a quarter GiB. The 4B
student's builds were measured with vLLM 0.32.0 at 64 sequences, the 2B with
vLLM 0.31.0 at 128. On vLLM 0.31 a later start reused the cache and needed
about 1 GiB less. The minimum is a budget, not a card size: on the swap path a
start also needs vLLM's extra use while it starts (0.75 GiB at 64 sequences,
1 GiB at 128) and 1 GiB for bibr's models free beside it, so the W4A16 build
needs 7.75 GiB free and the 4B student 12.75 GiB. A server that stays up needs
6 GiB less what bibr's models hold in place of that 1 GiB: 12.25 and 17.25 GiB
while they hold 0.5 GiB. A model the registry does not list, such as a local
path, has no minimum, so a start that cannot fit is launched and fails inside
vLLM. Set `LLM_LOCAL_MIN_VRAM_GB` to give it one. For a model the registry
lists, the setting can raise the minimum but not lower it: a lower value is
ignored and bibr logs a warning once, so a value left over from a local build
cannot start the 4B student below its 11.0 GiB. For a local copy of the 4B
student's W4A16 build, the minimum is 6.0 GiB with vLLM 0.32 and at most 64
sequences (more with 128, since vLLM keeps a cache block for each sequence):

```bash
LLM_LOCAL_MODEL=/path/to/bibr-extract-qwen35-4b-W4A16
LLM_LOCAL_MIN_VRAM_GB=6.0
LLM_VLLM_EXTRA_ARGS='--language-model-only --generation-config vllm --max-model-len 32768 --max-num-seqs 64'
LLM_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
```

### Memory modes on small cards

The memory figures in [Choosing an extraction model](extraction-models.md) are
model-fit estimates, not total pipeline memory guarantees. Setup
matches a card that reports up to 0.25 GiB under a size (an RTX 5070 reports
12,227 MiB) to that size, for the model and for the memory mode; PaddleOCR-VL's
8 GB minimum has no such slack. On a Linux card below 10 GB that could run
PaddleOCR-VL, setup sets `OCR_BACKEND=glm-llama`, so OCR and the LLM both run
on llama.cpp and take turns on the card; without setup, the automatic OCR
chain does the same whenever the LLM runs on llama.cpp. Cards below 12 GB
whose LLM server bibr manages get the aggressive memory mode
(`PIPELINE_MEMORY_MODE=aggressive`, 3 papers a chunk), which unloads bibr's
own models before each start of the LLM; with a cloud or remote LLM, only
cards of 8 GB or less do, and not even those when nothing in the run can load
onto the card (an install without a CUDA onnxruntime or torch that reads the text
layer, uses cloud OCR, or gets `--ocr-url` for the run; `OCR_BASE_URL` does not count). A managed llama.cpp LLM server stops before each
start of GLM-OCR on llama.cpp in the aggressive mode, and in the others only
when the memory free cannot also hold GLM-OCR (2.25 GiB) and 1 GiB for bibr's
models. In the balanced mode, when the memory free cannot
start the managed vLLM LLM server, bibr first releases the same models (and a
resident OCR server) and refuses the start only if it is still short.

## Pinned model revisions

Each build of bibr's 4B student in the registry is pinned to a commit on the
Hugging Face Hub ([the list](extraction-models.md#builds-and-revisions)).
vLLM gets the commit as `--revision`. `llama-server -hf` and the MLX servers
(vllm-mlx, Rapid-MLX) always download a repository's `main`, so for the GGUF
and MLX builds bibr downloads the pinned files into the Hugging Face cache
itself (`HF_HUB_CACHE`, or `HF_HOME/hub`; for Rapid-MLX,
`RAPID_MLX_HF_HUB_CACHE` or `RAPID_MLX_HF_HOME/hub` when set) and starts the
server on the local copy, still under the model's Hub id. A build already in
the cache starts with no request to the Hub, so offline runs work once it has
been downloaded. Offline without it, the start stops with the `hf download`
command that fetches it. Another commit of the same repository in the cache,
such as its `main`, does not count: `bibr chew --dry-run` says
`will download revision 3b0dd4b8` until the pinned one is there.

The builds of the 4B's previous revision (bf16 `9199424d`) are on each
repository's `pointer-v1` branch, and those of the one before it (`6ab47a4e`)
on `main`. Branches can move, so the commands below name each build's commit.
To run the previous revision, keep `LLM_LOCAL_MODEL` as setup wrote it and
override the revision, or point `LLM_LOCAL_MODEL` at a local copy:

```bash
# vLLM: the last --revision wins over the registry's.
LLM_VLLM_EXTRA_ARGS='--revision 9199424d4bd200feb247e26e4a860b63da73cbaf'   # bf16
LLM_VLLM_EXTRA_ARGS='--revision a32f20485181574d849cfb32f8eac1f266c4143d'   # W4A16

# llama.cpp: a local .gguf file is loaded with -m
hf download scienceverse/bibr-extract-qwen35-4b-GGUF bibr-extract-qwen35-4b-Q8_0.gguf --revision 0aa228e8c908512ad5e5e13fa55e7e7d3180c7d3
LLM_LOCAL_MODEL=/path/to/bibr-extract-qwen35-4b-Q8_0.gguf

# MLX: a local model directory
hf download scienceverse/bibr-extract-qwen35-4b-mlx-8bit --revision 432b8cd80ea920919ef26c48401473c6d8c8a3e1 --local-dir ./bibr-4b-mlx-9199424d
LLM_LOCAL_MODEL=./bibr-4b-mlx-9199424d
```

The revision before it (`6ab47a4e`) is bf16 `6ab47a4e4e8b1b76c1ab234aec66f360683ff9fc`,
W4A16 `a2af8f6e90e6481251af9eb07d02c034c30e3446`, GGUF
`8f5cb6f80329f800f17f3b25dd40be131068f872` and MLX
`16bf58c9e4f453176cdabf3cfe64665c92a006c3`, the same way.

On vllm-mlx, bibr serves a local MLX directory as a text model, as it does the
pinned build: vllm-mlx alone would take the `image_token_id` in its
`config.json` for a vision model and fail to load it.

A local path is not a registry model, so bibr applies none of the registry's
memory floors or launch arguments to it; the vLLM `--revision` route keeps
them. The 4B's FP8-Dynamic build
(`scienceverse/bibr-extract-qwen35-4b-FP8-Dynamic`, pass rate 0.945 on 550 papers against the bf16 build's 0.947, RTX 5090) is
not in the registry either, so setup does not offer it and it has no measured
memory floor. To try it on vLLM, set `LLM_LOCAL_MODEL` to that id and take
`LLM_VLLM_EXTRA_ARGS` and `LLM_CHAT_TEMPLATE_KWARGS` from the local W4A16
example in [Minimum budgets](#minimum-budgets), with `--revision df315f29f04464cf3ce0a8331c285e30a1ad6e85`
added to the extra args. That example's `LLM_LOCAL_MIN_VRAM_GB=6.0` was
measured for the W4A16 build, not this one.

## Speculative decoding on vLLM

`LLM_VLLM_SPEC_DECODE` sets speculative decoding for the managed vLLM LLM
server. It applies to the published builds of the 4B student, which bibr's
registry lists with the configs below; other models, local paths included,
start without it unless `LLM_VLLM_EXTRA_ARGS` passes a `--speculative-config`,
which always replaces bibr's choice.

| Value | What the server starts with |
|---|---|
| `auto` (default) | MTP (3 tokens drafted by the model's own multi-token-prediction layers) when the server stays up for the whole run and its budget is at least MTP's minimum: 12.0 GiB for the 4B student, 7.25 GiB for its W4A16 build. Otherwise none. Below the minimum the server starts without MTP; `auto` never refuses a start. |
| `none` | no speculative decoding |
| `mtp` | MTP at every start, including starts that take turns with PaddleOCR-VL. The start needs MTP's minimum: on the swap path 13.75 GiB free for the 4B student and 9 GiB for the W4A16 build; a server that stays up for the run needs 18.25 and 13.5 GiB while bibr's models hold 0.5 GiB. |
| `dflash` | DFlash (11 tokens drafted by [`scienceverse/bibr-extract-qwen35-4b-dflash`](https://huggingface.co/scienceverse/bibr-extract-qwen35-4b-dflash), bibr's 1.27 GB Apache-2.0 domain-adapted drafter pinned to revision `77e7c6aa`), for both 4B student vLLM builds, with warm vLLM 0.35.0 minimums of 14.25 GiB (bf16) and 9.5 GiB (W4A16). Other models start without it, with a warning. |

The server stays up for the run when no managed PaddleOCR-VL server takes
turns with it: with cloud OCR, an OCR server at `OCR_BASE_URL`, OCR on
llama.cpp, or the automatic OCR on a card where both servers
[stay up together](#how-the-shares-are-sized) (32 GB or more for the 4B
student). With the automatic OCR on a card of up to 24 GB, PaddleOCR-VL and
the LLM take turns, the LLM restarting every chunk, and `auto` leaves MTP off.
Both MTP and DFlash add `--no-async-scheduling`, which every measured run
used.

What was measured, with vLLM 0.32.0 at 64 sequences:

- **One LLM server for the run** (the 252 development papers, OCR read from a
  cache, the server at 0.85 of the card): with MTP the 4B student passed 218
  against 219 without it on an RTX 3090 and 218 against 218 on an RTX 5090;
  its LLM stage took 0.80x and 0.74x as long, and papers an hour rose 5.7%
  and 12.1%. With DFlash: 220 against 219 and 217 against 218, the LLM stage
  0.72x and 0.64x as long, papers an hour +8.1% and +15.8%, but about half the
  KV cache capacity (159,251 against 310,108 tokens at 0.85 of an RTX 3090).
  These runs served the previous revision's bf16 build (`9199424d`). The
  revision before it had a W4A16 build (`a2af8f6e`) that passed 218/252 with
  MTP, as without it on vLLM 0.31.
- **The current revision, one LLM server for the run** (bibr starting it on an
  RTX 5090 beside an OCR server, 1,226 papers, MTP on by `auto`): the bf16
  build accepted 0.960 of the drafted tokens against 0.975 for the previous
  revision on the same papers (3.83 and 3.89 tokens a step), and wrote about
  7% fewer tokens. The W4A16 build, with MTP on the same way, accepted 0.963 and passed as many papers as the bf16 build (0.920). DFlash was not run with the current revision.
- **The default plan on 12 and 16 GB cards** (the previous revision's W4A16
  build taking turns with PaddleOCR-VL, 48 papers, emulated cards beside a
  0.5 GiB desktop): MTP passed 40 and 39 of 48 against 39 and 40 without it,
  but each LLM start took 51 s instead of 37 s, and papers an hour fell 5.0%
  and 8.6%. On the 12 GB card three of its six starts fitted only after bibr
  released its own models. This is why `auto` leaves MTP off there.
- **The default plan on an RTX 5090** (the bf16 build beside PaddleOCR-VL,
  120 born-digital papers of 1,890 pages, no Crossref, bibr starting both
  servers itself): with both servers up for the run the LLM server started at
  0.61 and 0.60 of the card with MTP on, and the run took 713 s in chunks of 8 and
  693 s as one chunk of 120 (606 and 624 papers an hour). bibr 0.9.1, where
  the two took turns at 0.85 without MTP, took 1,616 s and 818 s on the same
  card in the same session (267 and 529 papers an hour); 15 LLM starts in
  place of one account for most of the difference in chunks of 8. All four
  runs wrote 120 papers and 6,813 references. These runs measured speed, not
  accuracy. The card's memory in use peaked at 30.4 of 31.8 GiB in chunks of 8.
- **Domain-adapted DFlash drafter**
  (`scienceverse/bibr-extract-qwen35-4b-dflash`, `k=11`, vLLM 0.35.0 on an
  A100-SXM4-40GB, 200 unseen held-out requests at concurrency 16 with XGrammar
  JSON schema mode, measured against the `tranche3-v2` 4B builds `162de02a` /
  `e4e1f835`): 10.56 of 12 tokens accepted per step (86.9% accept across all 11
  draft slots), reaching 2,025 tok/s on the bf16 build (+46.2% over MTP `k=3`,
  2.40x baseline; 97.0% exact JSON match) and 1,859 tok/s on the W4A16 build
  (+36.6% over MTP `k=3`, 1.82x baseline; 96.5% exact JSON match). Warm vLLM
  0.35.0 floors for a 30.8K-token prompt at 64 sequences were 14.25 GiB (bf16)
  and 9.50 GiB (W4A16).
- Speculative decoding has not been measured on 24 GB cards in the swap plan,
  on the 2B student, or with the domain-adapted DFlash drafter against the
  pinned `v2.4-kb-soup` 4B builds (`1c86b805` / `5769d8c4`) on full
  `bibr-jats-eval` scoring and RTX 3090 cold-start floor probes.

## bibr's ONNX models

The [configuration guide](configuration.md#local-model-runtime) covers
`ML_RUNTIME` and lists the published bundles and their pinned revisions. This
section has the details.

### Loading a bundle

A bundle resolves from a local directory containing `onnx/`, or holding
`bibr_onnx.json` and `model.onnx` itself (point the model's existing
`*_MODEL_ID` / `NER_PARSER_CKPT` setting at it), or from the Hub at the pinned
revision, offline-tolerant through the Hub cache. A value shaped like a
Hub id (`org/name`) is always fetched from the Hub, even when a directory of
that name exists in the working directory; write a local directory as a path —
absolute, or starting with `./`, `../` or `~`. Layout is the one model
whose PyTorch weights live in a third-party repo, so its ONNX artifact has its
own pair of settings, `LAYOUT_ONNX_MODEL_ID` and `LAYOUT_ONNX_REVISION`.

### Default models and earlier versions

The paper-classifier pin is the v2 multilingual hierarchical model
(`jhu-clsp/mmBERT-small`), which replaced both the PyTorch weights and the ONNX
bundle; set
`ML_PAPER_CLASSIFIER_REVISION=600ef07f7e03a6d20e15da9bb28c6ed5b3eb45d3` to keep
the v1 MiniLM model of 0.9.0 to 0.9.3 or
`ML_PAPER_CLASSIFIER_REVISION=6046171b3198a255acb1f07f81a586a32f399ac4` to keep
0.8.0's. The reference-parser pin
is the v8 parser (mmBERT-small encoder), published as an ONNX bundle alone: it
runs on ONNX Runtime whatever `ML_RUNTIME` says, as the front-matter tagger
does, and needs no custom code. Set
`NER_PARSER_CKPT=scienceverse/bibr-parser-v5-1-ultrabert` and
`NER_PARSER_REVISION=97b06cc7dd6511bdd53f8855c93a29020231d215` to keep the
0.8.0 parser (UltraBERT-150M), which also has a PyTorch form; its repo carries
the encoder's `config.json`, modeling code and tokenizer, so the PyTorch runtime
loads them from the same pinned commit with `trust_remote_code` and cannot load
it at `NER_PARSER_REVISION=main`.

The geometry line tagger, the text reference segmenter and the statement
tagger are defaults since 0.9. Each one turns off with its setting set to
null (`REF_GEOM_TAGGER_MODEL_ID=null`, `REF_TEXT_SEG_MODEL_ID=null`, which
brings back the CRF segmenter, and `ML_STATEMENT_TAGGER_MODEL_ID=null`), which
reads a paper as 0.8.0 did at that step. As shipped defaults, a model that
cannot be loaded (the Hub out of reach with nothing cached, for instance) does
not stop a run: the paper goes on without it, as described below, and the
log says so. `NER_PARSER_ENCODER` (and
`NER_PARSER_ENCODER_REVISION`) override the encoder for a checkpoint that does
not ship one; an encoder with its own modeling code runs it only from a local
directory or a commit SHA. The section-classifier pin is the v7
multilingual model (`scienceverse/bibr-section-classifier-v7-mmbert-small`). To keep
the MiniLM model of 0.7.1 to 0.9.3, set both
`ML_SECTION_CLASSIFIER_MODEL_ID=scienceverse/bibr-section-classifier` and
`ML_SECTION_CLASSIFIER_REVISION=cf7c2d8530f8b596ccb0a4c67c1db82537121100`.

### Execution providers

With `bibr[gpu]`, these models use the same CUDA → CPU provider order as
the sentence segmenter, except the geometry line tagger, which always runs on the
CPU. `--device cpu` (in the Python API also `device="cuda:1"`) applies to the layout
model, the front-matter tagger, and the formula and table specialists. The
classifiers, the reference parser and the statement tagger have settings of their own
(such as `NER_DEVICE` and `ML_SECTION_CLASSIFIER_DEVICE`), and the sentence segmenter
has `SEGMENTER_USE_GPU`. To choose one GPU for every ONNX model, set
`CUDA_VISIBLE_DEVICES=1`; to keep them all on the CPU, set `CUDA_VISIBLE_DEVICES=""`.

On [Apple Silicon](#apple-silicon), supported models can use MLX on Metal
even when routed to the CPU. To compare with the CPU provider alone, set
`BIBR_MLX=0` and use the default ONNX Runtime backend. Core ML is opt-in
because it can compute in FP16. Select it for a model with `NER_DEVICE=mps`
or `ML_SECTION_CLASSIFIER_DEVICE=mps`. Layout skips Core ML.

### The serve image

`Dockerfile.serve` builds the image without PyTorch and sets `ML_RUNTIME=onnx`. With
`--build-arg ML_STACK=torch` it installs PyTorch, for `torch.compile` on the layout
model in particular, and sets `ML_RUNTIME=torch`.

## Running a candidate model

To compare a retrained model with the shipped one, point the shipped model's
own setting at the candidate and run the same papers twice, once without the
setting and once with it. No other setting changes:

| Model | Setting | Candidate format |
|---|---|---|
| Reference parser | `NER_PARSER_CKPT` | ONNX bundle directory (`model: ner_parser`) |
| Geometry reference segmenter | `REF_GEOM_SEG_MODEL_ID` | `geom_segmenter.json` manifest (with its `.npz`), or the directory holding them; `scripts/export_gbm_bundle.py` converts a `.joblib` bundle |
| Geometry line tagger | `REF_GEOM_TAGGER_MODEL_ID` | directory with `gate.json` and `tagger.onnx` + `tagger.json` (beside it or in `onnx/`), or a Hub repo id |
| CRF reference segmenter | `NER_SEG_CKPT` | checkpoint file (`torch` extra) |
| Text reference segmenter (replaces the CRF) | `REF_TEXT_SEG_MODEL_ID` | directory with `segmenter.json`, `model.onnx` and `tokenizer.json` (in it or in `onnx/`), or a Hub repo id |
| Front-role classifier | `ML_FRONT_ROLE_MODEL_ID` | `front_role.json` manifest (with its `.npz`), or the directory holding them; `scripts/export_gbm_bundle.py` converts a `.joblib` bundle |
| Front-matter tagger | `ML_FRONT_TAGGER_MODEL_ID` | ONNX bundle directory |
| Statement tagger (adds a source) | `ML_STATEMENT_TAGGER_MODEL_ID` | ONNX bundle directory (`model: statement_tagger`), or a Hub repo id |
| Section classifier | `ML_SECTION_CLASSIFIER_MODEL_ID` | ONNX bundle directory (`model: section_classifier`) |
| Paper classifier | `ML_PAPER_CLASSIFIER_MODEL_ID` | ONNX bundle directory (`model: paper_classifier`) |

A setting is an *override* when its value, or its revision, differs from the
shipped default. That includes a mirror of a shipped model, an offline copy
of it, and the shipped repo at another revision such as `main`: all of these
are recorded as overrides, and all of them load and run as before. Four rules
apply to overrides only. A run on the shipped models extracts what it did
before; its exports differ in two ways that have nothing to do with these
rules: they name the models the run was set to load in
`extraction.settings.models`, and the text reading joins more of the URLs and
DOIs that a line break split:

- **A model that cannot be loaded stops the run.** Whatever the reason (the
  path is missing; the Hub has no such repo, revision or file; the Hub cannot
  be reached and the files are not in the local Hub cache; a file is
  unreadable or of the wrong kind; the bundle fails its contract check or does
  not run on a sample input; the `torch` extra that `NER_SEG_CKPT` needs is
  not installed), the run stops with an error naming the setting and the
  reason, instead of going on without the model, so a comparison never
  measures the shipped path, or no model, under the candidate's name. `bibr
  chew` exits with status 1. `bibr batch` exits non-zero with `run_info.json`
  `reason` `model_override_failed`, and marks the papers it was running
  `model_override_failed` (a resumed run takes them again) rather than failed,
  so no paper is recorded as `extraction_failed` or `parse_failed` for it. A
  `bibr batch --serve-url` run stops the same way when the server answers
  `model_override_failed`.
- **An error at inference is recorded, and a repeated one stops the run.**
  When a loaded override raises on one paper, the paper takes that tier's
  error path (the path the code takes when that model raises: a failing text
  segmenter, for instance, sends the paper on to the split on printed
  reference markers, not to the CRF a run without the override would use),
  and its export carries a `MODEL_OVERRIDE_INFERENCE_FAILED` processing
  warning naming the setting.
  When the same overridden model raises on three papers in a row on which it
  ran (a paper it is not asked about neither counts nor ends the row; one it
  runs on without an error ends it), the run stops as for a model that cannot
  be loaded. The papers written with the
  fallback before the stop are named in the run's summary and in
  `run_info.json` under `override_fallbacks`, and a resumed `bibr batch` runs
  them again without `--retry-failed`, so once the model is repaired their
  exports hold its answers (a paper that keeps falling back waits for
  `--retry-failed` after three runs). The summary counts the papers the stop
  left unfinished as `not finished`, not as failed. `bibr serve` keeps one
  count per overridden model for the life of the process, across requests:
  the request of the third paper in a row the model raised on answers `500`
  with `error_code` `model_override_failed`, and so does every later one it
  raises on, until a paper it runs on without an error ends the row.
- **Checked first.** `bibr chew` and `bibr batch` check model overrides before
  the first paper, whatever the input (PDF, DOCX, XML or HTML). `bibr chew
  --dry-run` checks the paths and settings of local overrides and downloads nothing.
  `bibr batch --dry-run` and real runs load every override the run will use (given
  its mode, `--no-llm`, `--refs` and `--ref-seg`), local or Hub. Every overridden ONNX model (the reference parser, the
  text segmenter, the geometry tagger, the front-matter tagger, the section
  and paper classifiers and the statement tagger) is also run at the preflight
  and whenever the run loads it on inputs built as a paper's are (its
  tokenizer, its feature layout, the tokenizer's last id), in the shapes the
  run sends it: the longest window and a short one, and, for the models that
  take a batch, a batch of several and a batch of one. An export fixed to one
  batch size or one length fails there. Each output shape is checked against
  the labels or tags its manifest lists (for the parser and the tagger, also
  the size of the CRF's scores); a model that fails the probe has not loaded.
  A shipped default is not probed. A problem stops the run with one line per
  setting. A setting for a model the run does not ask (the classifiers, the
  statement tagger and the reference models under `--no-llm`, the geometry
  models without `--ref-seg geom`, any reference model under `--refs off`) is
  neither checked nor loaded: the run warns once at the start, naming the
  setting and why, and records it as `not used in this run`.
  `bibr serve` checks the files of every local-path override at startup. A section or
  paper classifier that does not load, local or Hub, keeps the worker from starting.
  bibr loads the other overrides when the worker starts or when a request first needs
  them; one that fails then answers `500` with `error_code` `model_override_failed`.
- **Recorded per run.** Each loaded override logs the sha256 of every file it
  read, and `bibr batch` writes one record per override to `run_info.json`
  under `model_overrides`: setting, value, revision (null for a local model),
  `loaded` (`true` with each file's path, size and sha256, or `false` with a
  short `reason` such as `not used in this run` or `torch extra not
  installed`). The key is absent
  for a run on the shipped models. Every export, from `bibr chew`, `bibr
  batch` or `bibr serve`, also names the models its run was set to load in
  `extraction.settings.models`: the setting, the Hub repo id and revision, and
  `override`; for a local model, instead of the path, a short name (the
  directory's own name and `@` the first 12 hex digits of a hash over its
  files, `local-model@...` when that name is a home directory or the user
  name) and the sha256 of each file, so an export shared with others does not
  show how the producing machine is laid out or who ran it.

`REF_GEOM_TAGGER_MODEL_ID` adds a tier to the geometry segmentation rather than
replacing one; the shipped tagger that cannot be loaded leaves the paper to the
shipped geometry segmenter. It takes a local directory or a Hub repo id (with
`REF_GEOM_TAGGER_REVISION`; `gate.json` at the top, `tagger.onnx` and
`tagger.json` in `onnx/`); a Hub-shaped id is never read from the working
directory, so write a local copy as a path (`./org/name`). With
`REF_SEG_STRATEGY=geom` the tagger is asked first, and its answer is taken when
its calibrated paper confidence reaches the threshold in its `gate.json` and
the geometry tier's own checks (alignment yield, segment count against the
layout's reference onsets) pass. An answer it takes is final, with one exception: if
one of its segments looks like several references in one (at least 900 characters,
four times the median length, three different years), the reference line stream
replaces it where that gives more references. Otherwise, including an error on one paper,
the shipped geometry segmenter and the rest of the cascade run exactly as
without the tagger: a declined answer has no effect on the references. It is
not invisible, though: with `--diagnostics`, the export's reference diagnostics list each
attempt, declined or not, in `reference_yield.attempts` as `geom_tagger`, with its
reason (`final`, `low_confidence_or_empty`, `tagger_error`, ...), confidence
and counts in `reason_flags`; a declined attempt carries no spans or credible
starts. An error (`tagger_error`) also adds a `MODEL_OVERRIDE_INFERENCE_FAILED`
warning to the paper, and errors on three papers in a row stop the run. The
tagger reads the same 29 line features as the shipped geometry segmenter, in
sorted name order, and needs only ONNX Runtime; loading it runs the graph on
the features of two short reference sections of different lengths and checks
that it returns two logits per line.

`REF_TEXT_SEG_MODEL_ID` replaces a tier: the CRF segmenter, the last resort of
every segmentation strategy (and the whole of `REF_SEG_STRATEGY=crf`). While it
is set the CRF is not loaded, unless the shipped segmenter cannot be loaded, in
which case the CRF runs in its place. Setting `NER_SEG_CKPT` away from its
default needs `REF_TEXT_SEG_MODEL_ID=null`; with both set the run stops. It takes a local directory or a Hub repo id (with
`REF_TEXT_SEG_REVISION`; `segmenter.json`, `model.onnx` and `tokenizer.json`
in `onnx/`) and needs only ONNX Runtime and `tokenizers`, not the `torch`
extra. The model tags each token of the reference-section text, the same text
the CRF reads, as outside a reference (`O`), opening one (`B-REF`) or inside
one (`I-REF`), in windows and with the stride its `segmenter.json` names; a
token read by two windows keeps the answer of the window it sits furthest
from the edge of. A reference opens at every `B-REF` token and at the first
character of the text, and runs to the next one. Its answer goes through the
same receipt as the CRF's. Unlike the CRF, it answers for a reference
list found by its heading whenever the list is not blank, and does not
decline to the next tier (the split on printed reference markers): when it
finds no reference start at all, the whole list comes back as one reference,
with `no_reference_start` in its `reason_flags` and a `REF_SEG_NOT_SPLIT`
warning on the paper, so one unsplit block is not read as a parsed list. A
list that was only guessed from the layout (`REF_SECTION_INFERRED`) and holds
no reference start is declined instead, with
`inferred_list_without_reference_start` in the receipt: the text is not
exported as a reference, the marker split runs, and the citations in the
paper's notes can stand in for the list. With `--diagnostics`, the export's reference
diagnostics list it as `text_tagger`, with its token and window counts, the
references it opened, an uncalibrated `expected_entry_precision` and the
lowest opening probability in `reason_flags`. When an override cannot be loaded, the Hub being out
of reach included, the run stops. An error on one paper is
a `segmentation_error` with a `REF_SEG_CRF_ERROR` warning, as for the CRF, and
a `MODEL_OVERRIDE_INFERENCE_FAILED` warning; errors on three papers in a row
stop the run. The preflight checks the files, the manifest and the tokenizer; `bibr
chew --dry-run` stops there. Loading an override also runs the graph on a full window
of tokenised reference text and on a short one, and checks that it returns three
label scores per token.

`ML_STATEMENT_TAGGER_MODEL_ID` adds a source to statement resolution. It takes a local directory or a Hub repo id (with
`ML_STATEMENT_TAGGER_REVISION`; `bibr_onnx.json`, `model.onnx` and
`tokenizer.json` in `onnx/`) and needs only ONNX Runtime and `tokenizers`.
The model reads the paper's paragraphs in order, each section heading a block
of its own and the reference list left out, each block paired with the first
200 characters of the block before it, and gives each block a probability per
statement type; a block is of a type at or above that type's threshold in
`bibr_onnx.json`, and neighbouring blocks of a type join into one statement.
Where it finds a funding, competing interests, ethics or data availability
statement, that field takes the tagger's statements (all of them, in reading
order, each cut at the next statement label in its rows) instead of the
rules'. From the introduction, methods or results an ethics statement takes only
the sentences about the approval or consent and those between them, and a
funding statement takes only the sentences about funding from the
acknowledgments. Text that is not in English is not cut. For funding, competing
interests and ethics, a block with an e-mail address or a numbered affiliation
and no word of the field is not taken as a statement. Introduction, methods or
results text without such a word is left out where another statement is found. So
is a "Disclosure" that says only that the funder had no role, or that the account
is honest, where another section is headed by conflicts of interest. A field it
finds nothing for keeps the rules' value, and so does a field whose statements
it reads exactly as the rules did (whitespace aside).
Otherwise the field's source in `extraction.fields` is `statement_tagger`.
When the paper has no acknowledgments or author contributions section and
the tagger finds one, its paragraphs become that section: a section all of
whose rows it tagged is retyped, unless its printed heading is one bibr's
heading lookup reads as a body section (an introduction, methods, results,
discussion or appendix heading; the section then stays as it is, and its
rows still give the statement fields their values), otherwise the rows move
to a new section right after the one they were in, headed by the label they
open with ("Acknowledgements:") or else by a synthetic heading;
`classification_source` is `statement_tagger` either way. Each field or section it supplied adds a
`STATEMENT_TAGGER` warning. A `--no-llm` run does not use it. When the shipped
tagger cannot be loaded, the paper keeps the rules' statements; a bundle that
replaces it is an override, and when that cannot be loaded, the Hub being out
of reach included, the run stops. The preflight of an override
(and `bibr serve` at startup, for a local directory) opens the bundle and runs
the graph on a batch of three blocks that fills the manifest's `max_length`
and holds the tokenizer's last id, and on one short block, checking that it
returns one finite probability per type: a graph with fewer positions than
`max_length`, a vocabulary smaller than the tokenizer's, or an export fixed to
one batch size or one length is refused there. An error on one paper leaves that paper with the rules' statements
and, for an override, a `MODEL_OVERRIDE_INFERENCE_FAILED` warning; errors of an
override on three papers in a row stop the run.

## Optional native acceleration

From a bibr source checkout, build the optional Cython extensions with a
C compiler and Python development headers. The following command builds the
extensions in a temporary environment and runs Standard with them enabled.

```bash
uv run --extra serve --with ./native bibr serve --standard --ocr text-layer
```

Add `--extra metal` on Apple Silicon or `--extra openvino` to try the CPU
layout backend below. For an existing environment, run
`python -m pip install ./native` from the checkout. The regular bibr wheel
works without the extensions. They are a separate build from source.

The extensions read character boxes and font object identities in bulk
through the current PDFium library (`_bibr_pdfium`), run the two bicubic
resize passes and normalization for the V4 CPU preprocessor (`_bibr_resize`),
decode Viterbi paths for the front-matter and reference models (`_bibr_crf`),
walk compact `bibr-gbm/1` tree ensembles (`_bibr_gbm`), and run Unigram
Viterbi and BPE merges over memory-mapped tokenizer tables (`_bibr_tokenizer`).
They use the existing models, thresholds, and text repair rules, and match the
pure-Python and NumPy paths bit-for-bit. Unsupported PDFium bindings fall back
to the Python reader, and `BIBR_NATIVE=0` disables all five accelerators at
startup. `bibr doctor` and `bibr serve` startup logs report which accelerators
are active. The `bibr serve` container image compiles and includes
`bibr-native` automatically. CUDA preprocessing stays on the GPU. These steps
can be a small fraction of a complete extraction, so measure whole papers on
your target machine.

PDF inspection still runs on the CPU when the models use CUDA or Metal.
In an existing CUDA environment, install `./native` into the same environment
as the GPU runtime and restart the server. Each `bibr serve` process has its
own PDFium worker pool. If several servers share one machine, try
`BIBR_PDFIUM_POOL_WORKERS=2` per server and check memory use under load.
For example, three servers with that setting run six PDFium workers.
The workers collect cyclic garbage less often during extraction. This
leaves the main application's garbage collection settings unchanged.

## Apple Silicon

Install the `metal` extra with a native arm64 Python to run Standard on the
Mac GPU. The locked MLX wheels require macOS 14 or later. The following
commands start a server for PDFs with a text layer.

```bash
uv tool install --python 3.13 'bibr[metal,serve]'
bibr serve --standard --ocr text-layer
```

With the default ONNX model bundles, bibr automatically uses MLX for supported
layout, ModernBERT and sentence segmentation models. Look for MLX in the
startup log. The first run converts and caches weights locally. Set
`BIBR_MLX=0` before startup to compare with ONNX Runtime. The `local-mlx`
extra is for serving generative models and is optional for Standard.

Long ModernBERT inputs use overlapping windows for local attention. Global
layers still attend to the whole sequence. The layout decoder uses a Metal
kernel for bilinear sampling with zero padding. Both paths keep float32
arithmetic. For an 8 GB Mac, try `BIBR_PDFIUM_POOL_WORKERS=1` and two
concurrent requests per server. The MLX buffer cache defaults to 64 MiB on
these machines. If memory pressure stays low, compare with
`BIBR_MLX_CACHE_LIMIT_MB=256` to allow more buffer reuse.

## CPU layout inference

For CPU inference, leave `LAYOUT_BATCH_SIZE` unset or set it to `1`. This lets
bibr work on independent pages in parallel. Carrying over a larger CUDA
batch size can slow CPU inference. On a machine with a CUDA wheel, set
`CUDA_VISIBLE_DEVICES=""` before startup to select CPU execution and CPU
thread settings from the start. If you previously relied on the CUDA
provider failing over to CPU, recheck sentence boundaries and extracted
fields. Selecting CPU up front also selects the CPU graph optimizations.

ONNX Runtime is the default CPU engine. To try OpenVINO for layout alone,
install the `openvino` extra and set `BIBR_OPENVINO_LAYOUT` in the environment.

```bash
uv tool install --python 3.13 'bibr[openvino,serve]'
CUDA_VISIBLE_DEVICES="" BIBR_OPENVINO_LAYOUT=fp32 bibr serve --standard --ocr text-layer
```

| `BIBR_OPENVINO_LAYOUT` | Behavior |
|---|---|
| Unset or `off` | Use the usual backend selection. |
| `fp32` | Compile the original layout graph for one page in float32. |
| `bf16` | Experimental reduced precision. Requires OpenVINO CPU support for BF16. |

The two explicit modes take precedence over MLX and prebuilt INT8 layout
graphs on the CPU path. They leave CUDA and language model selection alone.
OpenVINO uses up to two independently compiled single-stream detectors,
each with the CPU thread budget below. This isolates concurrent requests
at the cost of extra startup time and memory.
An unavailable runtime or unsupported precision raises an error at startup.

Test on the target CPU first. The same static layout graph ran faster on
a Ryzen 7 9800X3D and slower on a Core i7-13700H in local tests.
Compare representative extractions before switching engines. Even float32
can move a box across a detection threshold. BF16 can change reading order,
text, tables and metadata. Compare throughput at the same request concurrency
and exclude model loading and warmup from steady-state measurements.

## INT8 text models on a CPU

On a CPU the sentence splitter, the reference parser, the front-matter and
statement taggers and the section and paper classifiers run with INT8
weights. ONNX Runtime's fast INT8 kernels clip large sums on x86 processors
without VNNI instructions (AMD before Zen 4 and many Intel processors before
2021). bibr checks for that when it opens the first model and uses exact
kernels there. Such a processor gives the same results as one with VNNI, apart
from the last digits of a few confidence values, and needs more CPU time.

Processors with AVX-512 can still differ from others in a few sentences and
references. Their floating-point kernels give other last digits, and rounding
to INT8 magnifies the difference. Compare two versions of bibr on the same
machine.

The layout model uses FP32 by default. `BIBR_LAYOUT_CPU_INT8=1` runs part
of the pinned model in INT8 on a CPU. bibr checks the model's SHA-256 even
when a cache link points to it. The two settings use separate graph and OCR
cache entries. INT8 can move regions and change text and tables. Compare
representative extractions before you use it.

## Optimized model graphs

bibr optimizes each model once for the processor it runs on and keeps the
result in `~/.cache/bibr/ort_opt`, about 3 GB for Standard mode.
A graph has its weights in a file of their own. bibr maps that file instead of
copying it, which saves 0.6 to 0.8 GB of memory in each process.

`BIBR_ORT_CACHE_DIR` names another folder. If your home directory is on a
network drive, take one on a local disk, because bibr reads the weights from
it as long as it runs. You can delete the folder while bibr is not running; the
next start writes it again. Whenever bibr writes a graph, it removes those that
nobody has used for 30 days.

## CPU threads

bibr sizes CPU thread pools using the available logical CPUs, accounting for
affinity masks and cgroup quotas. Idle ONNX Runtime workers block by default.

| Setting | Default | Meaning |
|---|---|---|
| `ML_ONNX_THREADS` | `0` | Intra-op threads per CPU session. Automatic mode uses up to four threads for most models and up to six for a large single pass such as the front-matter tagger. |
| `ML_ONNX_SPINNING` | `false` | `true` restores ONNX Runtime's spin-wait. |

Sessions can overlap while bibr works on multiple pages or papers. When
running several `bibr batch` processes, pin each one to its share of the
machine with `taskset` or set `ML_ONNX_THREADS` explicitly.

## CPU memory arenas

onnxruntime gives each CPU session a memory arena that, left unshrunk, keeps the largest
allocation the session has made for as long as the session lives. Every model sees inputs
of many sizes in a batch, so unshrunk arenas caused long batches to grow from paper to
paper. bibr enables the CPU arena together with per-run shrinkage
(`memory.enable_memory_arena_shrinkage=cpu:0`), so buffers are reused inside a forward
pass and unused blocks return to the OS after each run:

| Setting | Default | Meaning |
|---|---|---|
| `ML_ONNX_CPU_ARENA` | `true` | Keep onnxruntime's CPU memory arena on bibr's CPU ONNX sessions. Set to `false` to disable the arena completely. Layout and the sentence segmenter run without one either way: their arenas alone held gigabytes. So do the section classifier, the table specialist and the tree models. |
| `ML_ONNX_CPU_ARENA_SHRINK` | `true` | Shrink the CPU arena after each `session.run()` call. Set to `false` to keep blocks allocated across calls. |

Neither setting changes a result, only where tensors are allocated. CUDA sessions are not
touched; they have their own arena, which bibr shrinks after every run.

## Sentence splitter calls

The sentence splitter (wtpsplit) pads every text of a call to the longest text in it. How bibr
groups a paper's paragraphs into calls therefore decides how much of the model's work is padding:

| Setting | Default | Meaning |
|---|---|---|
| `SEGMENTER_CPU_SUB_BATCH_SIZE` | `1` | Texts per call on a CPU session. With `1` each text is split on its own. |
| `SEGMENTER_SUB_BATCH_SIZE` | `32` | Texts per call on a CUDA session, shortest first so a call holds texts of similar length. Also the most texts `bibr serve` gathers into one splitter batch, unless the splitter runs on the CPU: then `SEGMENTER_CPU_SUB_BATCH_SIZE` counts. |

On a CPU the padding costs more than batching saves. On 20 born-digital papers (1,080
paragraphs) the splitter took 41 s on four cores with one text per call, 52 s in groups of 8
and 91 s in groups of 32, which is what bibr used up to 0.9.2; on two cores it took 63, 82 and
143 s. End to end, a cold `bibr chew` (standard mode) of one paper on four cores went from 14.6 to
12.6 s for a 6-page paper, from 20.0 to 16.2 s for a 10-page one and from 25.0 to 22.9 s for a
19-page one. Only a run of very short texts on many threads is a little slower one at a time:
212 texts under 120 characters took 1.7 s on 20 threads, against 1.5 s in groups of 32.

A text split on its own also gets sentences that depend on that text alone. In a group, a
break's score moves a little with the texts beside it (about 0.002), so a break whose score sits
at the threshold can come out differently when the texts around a paragraph change: after a
change elsewhere in the paper, or beside another request's texts on `bibr serve`. That still
holds on CUDA, where the texts stay grouped. For the same reason `SEGMENTER_CPU_SUB_BATCH_SIZE` is not a pure
speed setting: a value above `1` can move such a break. On the 20 papers one text per call
returned the same sentences as groups of 32 for every paragraph, and groups of 8 moved two
breaks.

On an RTX 5090, reducing the CUDA batch size from 32 to 24 saved about 7%
of the token positions but changed sentence boundaries in six of 8,437
paragraphs reconstructed from 60 papers. Groups of 16 changed five and
needed 554 model calls, up from 299. When tuning this setting, compare
the actual sentence boundaries as well as the runtime.

## Layout model generation

bibr's default layout model is PP-DocLayoutV4, and it can still run
PP-DocLayoutV3. V4 keeps V3's 25 region labels but predicts a quadrilateral per
region (bibr uses the rectangle enclosing it) and decodes reading order from a
successor head as well as V3's relative-order head. PaddlePaddle released its
weights on 3 December 2026 (`PaddlePaddle/PP-DocLayoutV4_safetensors`,
Apache-2.0) as the layout model of PaddleOCR-VL-1.8. To run V3 on ONNX, set
`LAYOUT_ONNX_REVISION=2bcb16a65f5128fd9e61ac6c503204721cf01ce0`. To run it on PyTorch
(with the `torch` extra), set `ML_RUNTIME=torch`,
`LAYOUT_MODEL_ID=PaddlePaddle/PP-DocLayoutV3_safetensors` and
`LAYOUT_MODEL_REVISION=97d101e6db2642e162a1d05392d1b0231c91033e`.

Each runtime selects the generation on its own:

- **ONNX** (the default runtime): the bundle's `bibr_onnx.json` names the
  architecture it was exported from, and that picks the pre- and
  post-processing. The default bundle is a V4 export;
  `python scripts/export_onnx_layout.py --out <dir> --model-id
  PaddlePaddle/PP-DocLayoutV4_safetensors --revision <sha>` writes one and checks it against transformers (5.25 or later,
  in the environment that runs the export; the bundle itself runs on the core
  install).
- **PyTorch**: `LAYOUT_MODEL_ID` and `LAYOUT_MODEL_REVISION` name the V4
  checkpoint by default. It needs transformers 5.25 or later. bibr does not check the
  version: an older one cannot load the checkpoint, or prepares the page in another way
  than the released weights expect.

The released checkpoint also predicts the page's geometry: its roll, shear and
perspective. bibr does not use that output: it does not rotate or straighten pages.

Under the ONNX runtime `LAYOUT_MODEL_ID` and `LAYOUT_MODEL_REVISION` are not
used. bibr logs a warning when `LAYOUT_MODEL_ID` names another repository than the one
the bundle was exported from. bibr refuses a V4 bundle or checkpoint whose label
list differs from the one it maps, or a V4 bundle that declares none, since
every downstream rule keys on the label names. The OCR disk cache keys on all
four layout settings and on `ML_RUNTIME`, so switching either never replays
cached regions of the other model.
