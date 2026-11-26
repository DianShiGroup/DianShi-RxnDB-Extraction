# Minimal CPU runtime

Use Linux or macOS, Python 3.10 or newer, and PyTorch.
Python 3.11 is the interpreter used for the release checks. Java is needed for
OPSIN in Stage 4. Windows users can run the pipeline under WSL.

Run from the source repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=68,<81'
python -m pip install -e . -c requirements-tested.txt
python scripts/download_opsin.py
cp .env.example .env
```

Edit `.env` with your model service URL, model identifier and API key, then load
it before starting Python:

```bash
set -a
source .env
set +a
dianshi-extract path/to/patent --config configs/default.json \
  --output-dir outputs/patent/processed
```

The example environment sets `CUDA_VISIBLE_DEVICES=''` for CPU execution. This
must be set before the Python process starts. No GPU is required. For a hardware
specific PyTorch installation, follow PyTorch's installation instructions before
installing this project.

| Stage | Additional input or tool |
| --- | --- |
| 1: document parsing | Original XML, PATN/TXT or SGM; bundled DTDs, entities and tokenizer. |
| 2–3: extraction and filtering | An OpenAI-compatible language-model service and the bundled prompts. |
| 4: structure resolution | Java and OPSIN; patent-specific IDT–SMILES tables enable image-derived lookup. |
| 5: mapping and qualification | RXNMapper and its model weights; supplied by the installed dependency. |

To check parsing without an API service or Java:

```bash
CUDA_VISIBLE_DEVICES='' dianshi-extract examples/patents/DEMO \
  --end-stage 1 --output-dir outputs/demo/processed
```

`requirements.txt` specifies the direct runtime dependencies.
`requirements-tested.txt` and `environment-tested.json` record the versions used
for release verification; they do not reconstruct the historical production
environment. Optional reaction-class/name enrichment requires
`pip install -e '.[enrichment]'`. See [README.md](README.md) for input formats, batch runs and GPU
execution.
