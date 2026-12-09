# Mindral Ternary Stories

Four models trained from scratch on TinyStories, with up to two million learned weights in {-1, 0, +1}. The widest Transformer uses 1,769,472 weights and scores 1.348 bits per byte on 1,224 held-out stories. An in-story cache improved its score from 1.347 to 1.334 on a separate 2,582-story confirmation set. These are internal research scores. [Full results and limitations](RESULTS.md).

## Run it

Use Linux x86-64 (or WSL2), Python 3.12, Bash, Git, curl, GNU coreutils and a C++20 compiler. The reference run used GCC 14.2, NumPy 2.3.5 and CPU PyTorch 2.5.1.

```bash
git clone --branch research/ternary-stories --single-branch https://github.com/Foxxed909/Mindral-Ternary-Stories.git
cd Mindral-Ternary-Stories
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
bash reproduce.sh sample
```

| Command | What it verifies |
|---|---|
| `bash reproduce.sh sample` | Builds the Blackforge codec, loads the released weights and compares the seed-7 continuation byte for byte. Runs offline after setup. |
| `bash reproduce.sh evaluate` | Fetches pinned TinyStories byte ranges, regenerates the splits and tokenizer, evaluates all released models and compares the scores with the published values. |
| `bash reproduce.sh train` | Rebuilds the splits and tokenizer, retrains all four models and epoch variants from scratch, then runs the same checks. Uses CPU. |

The script checks the experiment archive and every file inside it. Each invocation uses a fresh working directory and prints its path. Evaluation checks byte-identical split manifests and tokenizer, parameter counts, four held-out scores and the separate cache result. The allowed absolute difference in bits per byte is 0.00001. Retraining on a different CPU or numerical library may yield different weights.

## Files

[Experiment archive](Mindral-Ternary-Stories.zip) contains the C++ and Python sources under `src/`, trained checkpoints, tokenizer, per-story losses, training logs, diagnostic prompts, samples and SHA-256 manifest. To inspect the source directly after cloning, run `python -m zipfile -e Mindral-Ternary-Stories.zip experiment`. The data preparation script records the original TinyStories revision, byte ranges and SHA-256 hashes.

The repository is a fork of Blackforge. The experiment uses the upstream tokenizer and ternary codec present in this checkout. [Upstream revision](https://github.com/federicobarrosgiuffrida/blackforge-private/tree/12c7ba917554438e81bb305cccfe3d1aef223d32) · [Upstream license](LICENSE.md).
