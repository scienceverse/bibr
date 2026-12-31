# Work without internet

bibr reads papers on your computer. It needs the internet once, to download its models.
After that you can read papers in standard mode without a connection, and scans too.

## Before you go offline

Download every model your settings use:

```bash
bibr models download
```

This is about 2.5 GB. bibr also opens each model once, so that a download that was cut
off does not surprise you later. At the end it says whether everything is there:

```text
  ✓ All 13 models are on this computer.
```

`bibr models` shows the list at any time and downloads nothing. A missing model has a `↓`
and its size.

**Scanned PDFs.** Add `--ocr`. This also downloads the model that reads scans. Install
[the program that runs it](scans.md#on-your-computer) first.

```bash
bibr models download --ocr
```

Then switch the downloads off:

```bash
bibr config set --global HF_HUB_OFFLINE true
```

You can leave this step out: bibr opens the models it has without asking the internet.
With the switch, bibr tells you at once when a model is missing, and does not first try to
download it. `false` turns the switch off again.

## A computer that is never online

Prepare a folder on a computer that is online, then copy it. Both computers need the same
operating system, the same kind of processor and the same version of Python (3.11.5 or
later). The computer without internet needs about 12 GB of free disk for the installation,
and about 6 GB of that stay in use.

**1. On the computer with internet**

=== "macOS and Linux"

    ```bash
    mkdir bibr-offline
    python3 -m venv bibr-env
    bibr-env/bin/python -m pip download --dest bibr-offline/packages bibr
    bibr-env/bin/python -m pip install --no-index --find-links bibr-offline/packages bibr
    HF_HOME="$PWD/bibr-offline/models" bibr-env/bin/bibr models download
    tar -cf bibr-offline.tar bibr-offline
    ```

=== "Windows (PowerShell)"

    ```powershell
    mkdir bibr-offline
    py -3.13 -m venv bibr-env
    bibr-env\Scripts\python -m pip download --dest bibr-offline\packages bibr
    bibr-env\Scripts\python -m pip install --no-index --find-links bibr-offline\packages bibr
    $env:HF_HOME = "$PWD\bibr-offline\models"
    bibr-env\Scripts\bibr models download
    tar -cf bibr-offline.tar bibr-offline
    ```

Copy the file `bibr-offline.tar` (about 2.6 GB), not the folder: the folder holds links
that a USB stick may not keep.

**2. On the computer without internet**

=== "macOS and Linux"

    ```bash
    tar -xf bibr-offline.tar
    python3 -m venv bibr-env
    bibr-env/bin/python -m pip install --no-index --find-links bibr-offline/packages bibr
    mkdir -p ~/.cache/huggingface
    cp -R bibr-offline/models/hub ~/.cache/huggingface/
    bibr-env/bin/bibr config set --global HF_HUB_OFFLINE true
    bibr-env/bin/bibr models
    ```

=== "Windows (PowerShell)"

    ```powershell
    tar -xf bibr-offline.tar
    py -3.13 -m venv bibr-env
    bibr-env\Scripts\python -m pip install --no-index --find-links bibr-offline\packages bibr
    mkdir -Force "$HOME\.cache\huggingface"
    cp -Recurse -Force bibr-offline\models\hub "$HOME\.cache\huggingface\"
    bibr-env\Scripts\bibr config set --global HF_HUB_OFFLINE true
    bibr-env\Scripts\bibr models
    ```

The last command should say that all models are on this computer. You can then delete
`bibr-offline.tar` and the folder `bibr-offline`. Read a paper with
`bibr-env/bin/bibr chew paper.pdf -o paper.json` (Windows: `bibr-env\Scripts\bibr`).

After an update of bibr, prepare the folder again: a new version can bring new models.

## What still needs a connection

| What | Without internet |
|---|---|
| Standard mode | Works. |
| Scans with a reader on your computer (`--ocr`) | Works. |
| A language model on your computer (`--xl --llm local`) | Works after `bibr models download --xl --llm local`. |
| A language model or an OCR service of a provider, such as Google or Anthropic | Does not work. |
| Crossref and ROR (`--crossref`) | Does not work. Leave it off. |

To keep a private paper on your computer you do not have to be offline. See
[What leaves your machine](privacy.md).
