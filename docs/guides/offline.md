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

Prepare a folder on a computer that is online, then carry it over. You need no administrator
rights on either computer, and no Python: it is in the folder too.

- Both computers need the same operating system and the same kind of processor. On macOS and
  Linux, `uname -sm` prints both. The computer without internet must not have the older system
  of the two.
- The computer with internet needs about 6 GB of free disk. The other one needs about 12 GB for
  the installation, and about 6 GB of that stay in use.

**1. On the computer with internet**

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), and open a new terminal.

=== "macOS and Linux"

    ```bash
    mkdir bibr-offline
    cd bibr-offline
    uvx --python 3.13 pip download --dest packages bibr
    uv python install --install-dir python 3.13
    cp "$(command -v uv)" .
    export HF_HOME="$PWD/models"
    uvx --python 3.13 --find-links packages bibr models download
    cd ..
    tar -cf bibr-offline.tar bibr-offline
    ```

=== "Windows (PowerShell)"

    ```powershell
    mkdir bibr-offline
    cd bibr-offline
    uvx --python 3.13 pip download --dest packages bibr
    uv python install --install-dir python 3.13
    cp (Get-Command uv).Source .
    $env:HF_HOME = "$PWD\models"
    uvx --python 3.13 --find-links packages bibr models download
    cd ..
    tar -cf bibr-offline.tar bibr-offline
    ```

The folder now holds bibr and the packages it needs, Python, uv and the models. Copy the file
`bibr-offline.tar` (about 2.8 GB), not the folder: the folder holds links that a USB stick may
not keep. Then close this terminal.

**2. On the computer without internet**

Copy `bibr-offline.tar` from the stick to the computer. In that folder:

=== "macOS and Linux"

    ```bash
    tar -xf bibr-offline.tar
    cd bibr-offline
    mkdir -p "$(./uv python dir)" ~/.cache/huggingface
    cp -R python/cpython-3.13.* "$(./uv python dir)"
    ./uv tool install --offline --no-index --find-links packages --python 3.13 bibr
    ./uv tool update-shell
    cp uv ~/.local/bin/
    cp -R models/hub ~/.cache/huggingface/
    ```

=== "Windows (PowerShell)"

    ```powershell
    tar -xf bibr-offline.tar
    cd bibr-offline
    mkdir -Force "$(.\uv python dir)", "$HOME\.cache\huggingface"
    cp -Recurse -Force python\cpython-3.13.* "$(.\uv python dir)"
    .\uv tool install --offline --no-index --find-links packages --python 3.13 bibr
    .\uv tool update-shell
    cp uv.exe "$HOME\.local\bin"
    cp -Recurse -Force models\hub "$HOME\.cache\huggingface"
    ```

Open a new terminal, and check:

```bash
bibr config set --global HF_HUB_OFFLINE true
bibr models
```

The last command should say that all models are on this computer. You can then delete
`bibr-offline.tar` and the folder `bibr-offline`, and read a paper as everywhere:
`bibr chew paper.pdf -o paper.json`.

**Scans.** On Linux, the program that reads scans is one file, so it can come along. On the
computer with internet, [install it](scans.md#1-install-the-program-that-runs-the-model) and
run these two lines before `cd ..`:

```bash
uvx --python 3.13 --find-links packages bibr models download --ocr
cp "$(command -v llama)" .
```

On the other computer, copy it to the same place as uv: `cp llama ~/.local/bin/`. The file to
carry is then larger than 4 GB, which a USB stick with the format FAT32 cannot hold; exFAT can.

**Updates.** After an update of bibr, prepare the folder again: a new version can bring new
models. On the computer without internet, add `--upgrade` to the line with `uv tool install`.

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
