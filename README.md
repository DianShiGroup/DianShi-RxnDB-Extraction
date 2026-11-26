# DianShi-RxnDB Extraction

[English](README.md) · [简体中文](README.zh-CN.md)

A context-aware pipeline for extracting single-step organic reaction records from patents.
It recovers referenced procedures and compound structures, extracts experimental fields,
and uses atom mapping to check participant roles and multiplicities.

- 📄 **Patent inputs:** XML, legacy USPTO PATN/TXT and ST.32 SGM.
- 🧪 **Experimental records:** structures, participant roles, amounts, conditions, yield and procedures.
- 🔗 **Traceable results:** source locations, intermediate records and qualification status.

## 🚀 Quick start

Use Linux, macOS or WSL, with **Python 3.10–3.12** (3.11 recommended).
CPU execution is the default. Java is needed for OPSIN when running the complete pipeline.

```bash
git clone https://github.com/DianShiGroup/DianShi-RxnDB-Extraction.git
cd DianShi-RxnDB-Extraction
bash scripts/setup.sh
source .venv/bin/activate
```

The setup script installs the Python environment, prepares OPSIN when Java is available,
and creates `.env` without overwriting an existing one. To try parsing before
installing Java, use `bash scripts/setup.sh --skip-opsin`.

Try document parsing first; this synthetic example makes **no API calls**:

```bash
dianshi-extract examples/patents/DEMO --end-stage 1 --output-dir outputs/demo
```

## ⚙️ Configure and extract

Edit these three values in `.env` for your OpenAI-compatible model service:

```dotenv
DIANSHI_LLM_BASE_URL=https://your-provider.example/v1
DIANSHI_LLM_API_KEY=your-api-key
DIANSHI_LLM_MODEL=your-model-name
```

The commands load `.env` automatically. Check the setup without sending API requests:

```bash
dianshi-check
```

Pass a patent XML, PATN/TXT or SGM file directly, or place it in a same-named directory:

```text
data/
├── patents/PATENT_ID/PATENT_ID.XML
└── idt_mapping/PATENT_ID.json
```

`idt_mapping` contains **precomputed image identifier–SMILES tables** from MinerU.Chem.
This repository consumes those tables; it does not include the image-recognition model.
See [input examples and format](docs/usage.md#inputs--输入) for details.

Run the complete pipeline:

```bash
dianshi-extract data/patents/PATENT_ID/PATENT_ID.XML
```

Results default to `outputs/<patent-stem>/`; use `--output-dir PATH` to choose a location.

The first atom-mapping run may download RXNMapper model weights.

## 📦 Results

```text
outputs/PATENT_ID/
├── stage1/ … stage4/           # Intermediate records
├── stage5/PATENT_ID_full.json  # Final reaction records and mapping status
└── run_manifest.json          # Inputs, configuration, progress and counts
```

Run the same command again to resume compatible completed stages.

## More information

- [Usage guide](docs/usage.md): manual installation, batch runs, caching, GPU and Slurm.
- [Prompt guide](docs/prompts.md): prompt responsibilities and renamed files.
- [Release records](docs/release/): source provenance, environment and verification.

Author-developed code and the author-curated name-to-SMILES dictionary use
[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [third-party information](THIRD_PARTY.md)
for bundled resources and dependencies.
