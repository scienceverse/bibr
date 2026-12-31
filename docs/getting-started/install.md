# Installation

Most people need one command. First install
[uv](https://docs.astral.sh/uv/getting-started/installation/), as its page says, and open a
new terminal. Then run:

```bash
uv tool install --python 3.13 bibr
```

bibr needs about 6 GB of disk space and 8 GB of memory, and no graphics card. Go on with the
[quickstart](quickstart.md). The rest of this page is for other cases: a
[Python project](#install-from-pypi), pip or conda, [systems that do not
work](#systems-that-do-not-work), [extras](#extras), [updating](#updating) and
[removing bibr](#uninstalling).

To try the sample before installing anything,
[open the Hugging Face Space](https://huggingface.co/spaces/thesanogoeffect/bibr).
For Google Drive batches, [open the Colab notebook](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb).
Use non-confidential files on hosted services.

## Requirements

| What | Needed? | Notes |
|---|---|---|
| A 64-bit system | Yes | Windows 10 or 11, macOS 13 or later, or Linux with glibc 2.28 or later (Debian 10, Ubuntu 20.04, RHEL 8 and newer). See [what does not work](#systems-that-do-not-work). |
| Python 3.11 (3.11.5 or later), 3.12, 3.13 or 3.14 | Yes | The default is Python 3.13. The uv commands below fetch it automatically. |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Recommended | The commands on this site use it. Without uv, `python -m pip install bibr` in a Python 3.11.5–3.14 environment installs the same package. |
| Disk space | Yes | About 6 GB free on a CPU. The models that every PDF needs are about 1.9 GB to download, and those that only some papers need (for tables, formulas and some reference lists) about 0.6 GB more; `bibr models` lists them. The Python packages take about 0.55 GB, and bibr writes optimised copies of the model graphs to `~/.cache/bibr/ort_opt` (about 2.7 GB after the first run, 3 GB later; `BIBR_ORT_CACHE_DIR` moves the folder). NVIDIA and Apple Silicon machines keep other files. |
| Memory | Yes | 8 GB recommended. In tests, a run on the sample peaked at about 3 GB (4.7 GB on the first run, which writes the graph copies), and a batch of 60 papers ran in 4.7 GB under an 8 GB limit. |
| An NVIDIA GPU or Apple Silicon | Optional | Standard runs on the CPU and can use CUDA or Metal for acceleration. Local LLM and OCR serving in bibr XL have their own GPU requirements. |

!!! note "Check the Python version before installing with pip"
    On Python versions earlier than 3.11.5 or on 3.15 and later, pip may fail
    or select an older release. The early placeholder 0.0.2 has no `bibr`
    command. The uv commands below avoid this by pinning Python 3.13.

    The Python that comes with macOS is 3.9, and has no `pip` command. Use uv
    there; it brings a Python of its own.

### Systems that do not work

Some packages that bibr needs do not exist for these systems, so the installation stops
with an error:

- Windows on ARM.
- Alpine and other Linux systems without glibc. In a container, use an image such as
  `python:3.13-slim`.
- macOS 12 with Python 3.13 or later. Use `--python 3.12` in the commands below.
- Python 3.14 on a Mac with an Intel processor, or on macOS 13. Python 3.13 works there.

## Install from PyPI

First install [uv](https://docs.astral.sh/uv/getting-started/installation/), with one
command from its page, and open a new terminal. uv is a small program that installs
Python programs, together with the Python they need, and keeps them apart from everything
else on your computer.

**Command-line tool (recommended).** Installs `bibr` in an isolated environment and puts
the `bibr` command on your `PATH`, so you can run `bibr chew` from any folder:

```bash
uv tool install --python 3.13 bibr
bibr doctor
```

If your shell says `bibr: command not found`, run `uv tool update-shell` once and open a
new terminal. It adds the folder with the `bibr` command to your `PATH`, the list of
folders in which a terminal looks for programs.

**Python project / library.** If you want to `import bibr` in a Python project:

```bash
uv init --bare --pin-python --python 3.13 paper-extraction
cd paper-extraction
uv add bibr
uv run bibr doctor
```

For an existing uv project, run `uv add bibr` in that project (and run CLI commands with
`uv run bibr ...`). In an existing Python 3.11.5–3.14 environment, `python -m pip install
bibr` installs the same package; then run `bibr` directly.

**Conda.** Make an environment for bibr. In one you already use, pip can replace its
numpy and pandas with newer versions, and other programs there may need the old ones.

```bash
conda create --name bibr python=3.13
conda activate bibr
python -m pip install bibr
```

This installs core bibr: the `bibr` command, the Python library, native DOCX, JATS,
HTML and ePub parsing, LLM extraction through any OpenAI-compatible endpoint (OpenAI,
Ollama, a local model server, or Groq with `LLM_PROVIDER=openai` and
`LLM_BASE_URL=https://api.groq.com/openai/v1`), and bibr's own trained models (layout
detection, sentence splitting, the section and paper classifiers, the front-matter
and reference models). None of them needs PyTorch: the neural models run through
**ONNX Runtime**, a small library that only runs trained models. Core has no `torch`, no
`transformers` and no OpenCV, so it installs quickly and stays small in containers.

The models download from Hugging Face the first time a run needs them, at pinned
revisions; there is nothing to configure. `bibr models` lists them, with their sizes and
which ones are on your computer, and `bibr models download` fetches them all at once, for
example before you [work without internet](../guides/offline.md).
[Local model runtime](../guides/model-runtime.md) explains the ONNX and PyTorch runtimes.

The Google and Anthropic SDKs are extras: `google` for `LLM_PROVIDER=google`
(the default cloud provider in XL mode without a `.env`) and the `gemini` OCR backend,
`anthropic` for `LLM_PROVIDER=anthropic` and the `anthropic` OCR backend. `bibr setup`
installs the one the provider you choose needs. A run whose LLM needs a missing one
stops before any work and names the extra, and so do `bibr doctor` and `--dry-run`.
For the `gemini` and `anthropic` OCR backends they check only the API key; a missing
extra is reported when the first page needs OCR.

There is no setup step: by default, bibr runs in standard mode (local models, no LLM,
no API key). `bibr setup` is optional and sets up bibr XL (OCR + LLM); see the
[Quickstart](quickstart.md#5-optional-bibr-xl-ocr-llm).

## Extras

Extras add optional dependencies. Installed as a uv tool, include every extra you want in
one command: `uv tool install --python 3.13 'bibr[<extra>]'` (several:
`uv tool install --python 3.13 'bibr[demo,mcp]'`; `bibr setup` merges your existing
extras automatically). In a uv project, add one with `uv add 'bibr[<extra>]'`; with pip,
`python -m pip install 'bibr[<extra>]'`; in a source checkout, `uv sync --extra <extra>`.

| Extra | Adds | When you need it |
|---|---|---|
| `torch` | `transformers`, `torch`, `torchvision`, `pytorch-crf`, `opencv-python-headless`, `sentencepiece` | The PyTorch runtime for bibr's local models. Core already runs them through ONNX Runtime; add this for training parity, Apple MPS, `torch.compile` on the serve layout model, the older CRF reference segmenter (`REF_SEG_STRATEGY=crf` with `REF_TEXT_SEG_MODEL_ID=null`), and as the fallback runtime if an ONNX bundle cannot be resolved. |
| `ml` | `bibr[torch]` | Older name for `torch`; it means the same thing. |
| `local` | `bibr[local-mlx]` (`vllm-mlx` on Apple Silicon) | Local LLM serving on Apple Silicon via `vllm-mlx` (alias for `local-mlx`). Apple Silicon OCR uses `rapid-mlx`, `mlx-vlm`, or `llama.cpp` instead (`vllm-mlx` OCR is disabled). On Linux with an NVIDIA GPU, local serving comes from the `vllm` extra. |
| `local-mlx` | `vllm-mlx` (macOS, Apple Silicon only) | Managed `vllm-mlx` local-LLM backend on Apple Silicon (`local` is an alias for this extra). |
| `vllm` | `vllm==0.35.0`, `openai>=2.54.0,<3` (Linux x86_64, Python <3.14) | The *managed* local vLLM server bibr starts for `--llm local` on Linux/CUDA, and the `paddle-vllm` GPU OCR backend. |
| `gpu` | `onnxruntime-gpu[cuda,cudnn]` (Linux/Windows) | Runs bibr's ONNX models (layout, sentence splitting, the classifiers, the reference parser) on an NVIDIA GPU. It needs one more command after installing; see [GPU ONNX Runtime](#gpu-onnx-runtime). |
| `metal` | `mlx` on Apple Silicon | Runs supported Standard models on the Mac GPU. See [Apple Silicon](../guides/model-runtime.md#apple-silicon). |
| `openvino` | `openvino`, `nncf` | Optional [CPU layout acceleration](../guides/model-runtime.md#cpu-layout-inference). |
| `serve` | `fastapi`, `uvicorn[standard]`, `python-multipart` | The `bibr serve` HTTP API. Without it, `bibr serve` exits with an install hint. |
| `cache` | `redis>=5.0.0` | Redis-backed response caching for `bibr serve`; set `REDIS_URL` to enable it. |
| `demo` | `gradio>=6.34.0` | The web demo, `bibr demo`. See [Web demo](../guides/demo.md). |
| `google` | `google-genai>=1.0.0`, `jsonref>=1.1.0` | Google Gemini: `LLM_PROVIDER=google` (the provider an XL run without a `.env` uses) and `OCR_BACKEND=gemini`. |
| `anthropic` | `anthropic>=0.40.0,<1` | Anthropic Claude: `LLM_PROVIDER=anthropic` and `OCR_BACKEND=anthropic`, the hosted route `bibr setup` recommends. |
| `batch` | `bibr[anthropic]` | Offline processing via the Anthropic Message Batches API. The same SDK as `anthropic`, under the name existing installs ask for. |
| `nuextract` | `numind>=0.3,<0.3.1` | The experimental `LLM_STRUCTURED_BACKEND=nuextract-native` backend for NuExtract servers. bibr no longer installs numind otherwise, and that backend stops with an error naming this extra. |
| `mcp` | `mcp>=2.2.0,<3` | The `bibr mcp` server: extraction as [Model Context Protocol tools](../guides/mcp.md) for agents. |
| `all` | `anthropic` + `batch` + `cache` + `demo` + `google` + `mcp` + `serve` + `torch` | Everything useful regardless of hardware. Add `vllm`, `local`, `local-mlx`, `gpu`, `metal` or `openvino` separately to match your hardware. |

## Choosing serving extras

Most people need no extra at all. For a local LLM or local OCR, `bibr setup` picks and
offers to install the extras your hardware needs. To choose by hand:

- **`all` is the superset to reach for.** It bundles `anthropic` + `batch` + `cache` + `demo` + `google` + `mcp` + `serve` + `torch` — everything that is useful regardless of hardware.
- Add **`vllm`** on Linux/CUDA, **`local`** or **`local-mlx`** on Apple Silicon, and
  **`gpu`** for ONNX Runtime's GPU build.

Without the `vllm` extra, bibr's managed vLLM server launches vLLM through
`uv tool run --from vllm==0.35.0 --with 'openai>=2.54.0,<3' vllm serve ...` in an isolated
environment instead. That downloads several GB on first use and logs a warning naming
the extra. On Python 3.14, where the `vllm` extra installs nothing, this is always the
route, inside a managed Python 3.13, and `bibr doctor` says so. Which GPU runs what, and
the llama.cpp route for smaller cards and Windows, are in
[Choosing an extraction model](../guides/extraction-models.md) and
[Windows and GPU setups](../guides/windows-gpu.md).

## GPU ONNX Runtime

With the `gpu` extra, bibr's own models can run on an NVIDIA card. It takes two steps.

1. Add the extra to your installation:

    === "uv tool"

        ```bash
        uv tool install --python 3.13 'bibr[gpu]'
        ```

    === "uv project"

        ```bash
        uv add 'bibr[gpu]'
        ```

    === "pip"

        ```bash
        python -m pip install 'bibr[gpu]'
        ```

2. Run `bibr doctor`. Its line `ONNX Runtime` should say `GPU build`. If it says that the CPU
   build is loaded, run the command that it prints below, and check again.

The second step is there because the extra installs `onnxruntime-gpu` next to the core
package `onnxruntime`. Both write into the same folder `onnxruntime/`, and the one that is
written last is loaded. The command of `bibr doctor` writes the GPU build again.
`bibr setup` does this itself when it installs the `gpu` extra. Its recommended plan includes
the extra on Linux x86_64 with an Ampere or newer NVIDIA card, and leaves it out elsewhere.

From a source checkout, with the version that `uv.lock` pins, the last release of
`onnxruntime-gpu` on PyPI built for CUDA 12:

```bash
uv sync --extra gpu
uv pip install --reinstall-package onnxruntime-gpu "onnxruntime-gpu[cuda,cudnn]==1.26.0"
```

Leave `onnxruntime` installed too. `uv run` reinstalls it when it is missing,
and its files would then replace the GPU build's. For the same reason, repeat
the reinstall after any `uv sync` that changes either package's version, and
keep `--extra gpu` on every later `uv sync`: a sync without it removes
`onnxruntime-gpu` along with the files the two packages share, and `import
onnxruntime` fails until `uv sync --reinstall-package onnxruntime` restores the
CPU build.

When both packages are installed and the CPU build is the one loaded, bibr logs
a warning that gives the command for your environment. `bibr doctor` shows
which build loads, CPU or GPU, and its version on its ONNX Runtime line.

## Check your setup

```bash
bibr doctor
```

(In a uv project, prefix with `uv run`: `uv run bibr doctor`.)

`bibr doctor` lists the `.env` files it read, the run mode, and the LLM and OCR a run
would use, and checks keys, dependencies and configured endpoints. On a fresh install it
reports standard mode:

```text
Mode
  ✓ Mode: standard (default); local models only, no LLM calls (pass --xl for OCR + LLM)
```

For a configured LLM provider it sends one short request. For a managed local LLM and
local OCR it runs the same launcher and hardware checks `bibr chew` runs before it
starts, but it does not start them; `bibr setup`'s one-page test and a real extraction
show that inference works.

## Updating

[What is new](../whats-new.md) lists the changes, and under
[When you upgrade](../whats-new.md#when-you-upgrade) what to do.

How you update depends on how you installed bibr. If you no longer know: when `uv tool list`
names bibr, it is a uv tool. When the folder you work in has a file `pyproject.toml` with
`bibr` in it, it is a uv project. Otherwise it came with pip.

Installed as a uv tool:

```bash
uv tool upgrade bibr
bibr --version
bibr doctor
```

Extras installed via `uv tool install 'bibr[...]'` (or `bibr setup`) stay across
upgrades. If you use the `gpu` extra, repeat the `onnxruntime-gpu` reinstall from
[GPU ONNX Runtime](#gpu-onnx-runtime) afterwards.

In a uv project:

```bash
uv sync --upgrade-package bibr
uv run bibr --version
uv run bibr doctor
```

`uv sync --upgrade-package bibr` moves bibr to the newest release that your
`pyproject.toml` allows, and installs it. Extras you added with `uv add 'bibr[...]'` are
in `pyproject.toml`, so they stay. If you use the `gpu` extra, repeat the
`onnxruntime-gpu` reinstall from [GPU ONNX Runtime](#gpu-onnx-runtime) afterwards.

With pip:

```bash
python -m pip install --upgrade bibr
bibr --version
```

Compare the version with the newest one on [PyPI](https://pypi.org/project/bibr/). If your
Python is too old for it, pip keeps the bibr you have and reports no error. This happens
with Python 3.11.0 to 3.11.4, for example the 3.11.2 of Debian 12.

In a source checkout: `git pull`, then the same `uv sync` line you installed with,
including every `--extra` you used (a sync without `--extra gpu` removes
`onnxruntime-gpu`).

An update does not touch your `.env`, your presets or the downloaded models. A new
release can bring new models, which then download on the next run.

`bibr doctor` says when your settings still name a model of an earlier bibr, or the
version of one, and which lines to remove. `bibr setup` wrote such a line,
`WTPSPLIT_MODEL`, before 0.10.0.

If a script still runs the old version after an update, it may start a bibr from another
installation, for example with `source venv/bin/activate`. `which -a bibr` (Windows:
`where.exe bibr`) lists every bibr on your `PATH`; the first one runs.

### Keep or go back to a version

Results can differ between versions, so read all papers of one study with the same one.
`bibr inspect` shows which version read a paper, and `bibr batch report` whether one
folder holds results of several.

| Installed as | Take a fixed version | Return to the newest |
|---|---|---|
| uv tool | `uv tool install --python 3.13 'bibr==0.9.6'` | `uv tool install --python 3.13 'bibr@latest'` |
| uv project | `uv add 'bibr==0.9.6'` | `uv remove bibr`, then `uv add bibr` |
| pip | `python -m pip install 'bibr==0.9.6'` | `python -m pip install --upgrade bibr` |

Name your extras again: `'bibr[mcp]==0.9.6'`, `'bibr[mcp]@latest'`. A uv tool stays on
the version you name: `uv tool upgrade bibr` does not move it, only `@latest` does. That
is what you want for a job that runs every night.

`bibr --version` shows that it worked. uv may say `Ignoring existing environment for
bibr`: it then only replaces the Python that bibr runs on. Your settings, models and
results stay as they are.

### Free disk space after an update

The models of earlier versions stay on your disk. bibr deletes its own optimized copies
after 30 days without use, but not the downloads. Keep them as long as you may go back to the
earlier version.

1. Run `bibr models` (`bibr models --ocr` if you read scans). It shows the models this
   version uses, and the folder they are in.
2. In that folder, delete every other `models--scienceverse--*` folder. Versions before 0.10.0
   also used `models--segment-any-text--sat-6l-sm` and
   `models--Xenova--table-transformer-structure-recognition-v1.1-all`. If you need one of
   them after all, bibr downloads it again.

!!! warning "Do not use `hf cache prune`"
    It takes models that were downloaded at a fixed revision for unused ones, and that is
    how bibr downloads its models. All of them would be gone, and the next run would
    download them again.

## Uninstalling

Installed as a uv tool, run `uv tool uninstall bibr`. In a uv project, run `uv remove
bibr` or delete the project folder; with pip, `python -m pip uninstall bibr`. That
removes only the program, about 0.5 GB.

The models, the caches and your settings stay, up to 10 GB. If no other program on this
computer uses models from Hugging Face, delete them in one go:

=== "Windows (PowerShell)"

    ```powershell
    Remove-Item -Recurse -Force -ErrorAction Ignore "$HOME\.cache\huggingface", "$HOME\.cache\bibr", "$HOME\.bibr"
    uv cache clean
    ```

=== "macOS and Linux"

    ```bash
    rm -rf ~/.cache/huggingface ~/.cache/bibr ~/.bibr
    uv cache clean
    ```

If you installed uv only for bibr, you can
[remove uv too](https://docs.astral.sh/uv/getting-started/installation/#uninstallation), with
the Python that it downloaded.

This is what the commands delete. Everything here is safe to delete by hand, too. `~` is your
user folder, so on Windows `~/.bibr` is `C:\Users\<name>\.bibr`.

| What | Where | Remove with |
|---|---|---|
| Downloaded models | The Hugging Face cache (`~/.cache/huggingface/hub`, or `$HF_HOME/hub`). bibr's own models are the `scienceverse/*` repositories; it also uses `strangelab/pix2text-mfr-1.5-onnx-cache` (formulas) and `facebookAI/xlm-roberta-base` (a tokenizer), and for scans one of `PaddlePaddle/*`, `mlx-community/*` or `ggml-org/*` (1 to 2 GB). Run `bibr models --ocr` before you uninstall to see the list. | `hf cache ls` lists the cache and `hf cache rm model/<repo>` removes one repository. In a uv project, run them with `uv run` before you remove bibr; for a `uv tool` install, use `uv tool run --from huggingface-hub hf cache ls`, or delete the folders by hand. Other tools may share this cache. |
| Your settings and presets | `~/.bibr/` (a user-wide `.env` and `presets/`), and any `.env` in your project folders | Delete them. |
| Caches | `~/.cache/bibr/` (or `$XDG_CACHE_HOME/bibr/`): the models as [optimized for your processor](../guides/model-runtime.md#optimized-model-graphs), about 3 GB, and the OCR and LLM response caches, which exist only if you turned on `CACHE_OCR` or `CACHE_LLM` | Delete the folder. |
| Packages that uv keeps | The folder that `uv cache dir` prints. It can hold 1 to 2 GB, more with a local OCR or language model. | `uv cache clean`. Your other uv tools go on working; uv downloads a package again when it needs it. |

Tools you installed separately for a local LLM or OCR, such as llama.cpp, are not part
of bibr; uninstall them the way you installed them.

## Installing from source (contributors)

```bash
git clone https://github.com/scienceverse/bibr
cd bibr
uv sync --extra all --all-groups
```

`--all-groups` adds the dev and docs dependency groups (tests, linting, mkdocs) on top of the `all` extras. See the [development setup](../contributing/setup.md) for running the tests and [evaluation](../contributing/evaluation.md) for the evaluation suites.

### Optional native acceleration

From a source checkout with a C compiler and Python development headers, install the optional Cython accelerators (`bibr-native`) into your environment:

```bash
uv pip install ./native
```

`bibr` produces the same results without it (the `bibr serve` container image compiles and includes it automatically). Re-run `uv pip install ./native` after a plain `uv sync`, which removes packages outside `uv.lock`. `bibr-native` is not published on PyPI yet, and there is no `bibr[native]` extra yet. Set `BIBR_NATIVE=0` to disable the extensions at startup; `bibr doctor` reports whether all five accelerators are active. See [Optional native acceleration](../guides/model-runtime.md#optional-native-acceleration) for details.
