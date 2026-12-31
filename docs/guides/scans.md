# Read scanned PDFs

A scanned PDF holds pictures of its pages. To read one, bibr needs a model that turns
pictures into text (optical character recognition, OCR). Without it, bibr stops with
`no usable text layer`.

Not sure whether your PDF is a scan? Try to select a sentence in your PDF reader. If you
can't, it is one.

| Where the scan is read | Good for | Who gets the pages |
|---|---|---|
| [On your computer](#on-your-computer) | Confidential papers, many papers | Nobody |
| [In Google Colab](https://colab.research.google.com/github/scienceverse/bibr/blob/main/notebooks/colab_quickstart.ipynb) | A few papers, nothing to install | Google |
| [By a cloud provider or your own server](configuration.md#ocr-backends) | People who have an API key or a server | The provider, or your server |

## On your computer

You need no graphics card and no account. A graphics card makes it
[much faster](#how-long-it-takes). After the first scan, it also works
[without internet](offline.md).

### 1. Install the program that runs the model

You do this once.

=== "Windows"

    In PowerShell:

    ```powershell
    winget install llama.cpp
    ```

    If Windows does not know `winget`, use the installer of llama.cpp itself:

    ```powershell
    irm https://llama.app/install.ps1 | iex
    ```

    You need no administrator rights. The program uses your graphics card if it can.

=== "macOS"

    On a Mac with an Apple chip (M1 or later) there is nothing to install. bibr gets the
    program through [uv](https://docs.astral.sh/uv/getting-started/installation/) when it
    reads the first scan.

    On a Mac with an Intel processor, use [Homebrew](https://brew.sh):

    ```bash
    brew install llama.cpp
    ```

=== "Linux"

    ```bash
    curl -LsSf https://llama.app/install.sh | sh
    ```

    This is the installer of llama.cpp itself. It picks the build for your graphics card,
    or for the processor alone, and puts the program `llama` into `~/.local/bin`, the
    folder that uv uses too.

The program is [llama.cpp](https://github.com/ggml-org/llama.cpp), which runs models on
ordinary computers (on a Mac with an Apple chip it is
[MLX-VLM](https://github.com/Blaizzy/mlx-vlm)). bibr starts and stops it for you.

### 2. Check it

Open a new terminal and run `bibr doctor`. Look for this line:

```text
✓ Scanned PDFs: add --ocr local to read them with a local model (glm-llama can start here)
```

On a Mac with an Apple chip the name in brackets is `paddle-mlx-vlm`. If the line says that
local OCR is not set up, it also says what is missing.

### 3. Read a scan

```bash
bibr chew scan.pdf --ocr local -o scan.json
```

The first scan takes longer, because bibr downloads the model that reads scans (1 to 2 GB).
If you have never used bibr on this computer, its other models come too, about 4 GB in all.

For a folder of scans, use [a batch run](batch.md). You can stop it and go on later with
the same command:

```bash
bibr batch my-scans --ocr local --out results
```

## How long it takes

We read the same scanned article, six pages long, on a laptop and on a Mac. The times leave
out the first download.

| Computer | Time | Per page |
|---|---|---|
| Laptop with a small NVIDIA card (RTX A1000, 6 GB) | 50 seconds | 8 seconds |
| Mac with an M2 chip and 8 GB of memory | 2.5 minutes | 25 seconds |
| The laptop without its graphics card, 14 processor cores | 6.5 minutes | 1 minute |
| The laptop with only two processor cores | 5 minutes for the first two pages | 2.5 minutes |

A page full of small print or tables takes longer than a page of plain text. While bibr
reads, it shows how many minutes are left.

## Check the result

A scan gives bibr less to go on than a PDF with selectable text. Compare the numbers in
tables, the authors and the reference list with the page before you use them.
`bibr inspect scan.json` lists what bibr is unsure about. See
[what we measured on scans](../limitations.md#scanned-pdfs-are-slower-and-less-verified).

## If it does not work

- **`llama.cpp is not installed`, although you installed it.** Open a new terminal. The
  old one does not know the new program yet.
- **`is still starting`.** The first start downloads the model. bibr says once a minute
  that it is still waiting.
- **It is too slow.** Read a few pages with `--pages 1-3` first. For a few papers that are
  not confidential, use Colab.
- **You also want a language model to check the result.** See
  [Windows and GPU setups](windows-gpu.md).
