# DianShi-RxnDB patent-reaction extraction pipeline

This is the standalone source release prepared for the DianShi-RxnDB manuscript.
It extracts experimental reaction records from patent XML, legacy USPTO PATN/TXT
and ST.32 SGM, recovers referenced procedures and compounds, and tests participant
configurations through atom mapping. The designated code repository is
[DianShiGroup/DianShi-RxnDB-Extraction](https://github.com/DianShiGroup/DianShi-RxnDB-Extraction).

The release uses the latest **local `dev/check` working tree**, including its
uncommitted runtime fixes. It is based on commit
`6e0e4e66b6c47cf690f81f0706ede90533f80a8f`, rather than being an unchanged export
of that commit. `provenance.json` identifies the copied source files, local changes
and release adaptations; `SHA256SUMS` identifies the published bytes.

## Install

For a compact CPU setup and the files needed for each stage, see [RUNTIME.md](RUNTIME.md).

Use Linux or macOS with Python 3.10 or newer, and Java for OPSIN. Python 3.11 is
the tested interpreter. The runtime uses POSIX file locks; Windows users can use WSL.
CPU atom mapping is the default. A GPU is optional and requires a compatible
PyTorch installation.
For CPU execution, the supplied `.env.example` hides CUDA devices before Python
starts. Apply this setting when launching a new process; changing it after CUDA
has initialized does not reliably switch an existing process to the CPU.

Run from this repository's root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=68,<81'
python -m pip install -e .
python scripts/download_opsin.py
java -version
```

The editable installation keeps the packaged code connected to the prompts, DTDs,
entities and configuration files in this source tree. Keep the source tree in
place and run commands from its root. Standalone wheel distribution is not part
of this release.

For the optional reaction-class/name enrichment used by Stage 5, install
`python -m pip install -e '.[enrichment]'`. The core extraction and atom-mapping
pipeline runs without this extra. Setuptools is constrained below 81 because
RXNMapper 0.4.2 imports its `pkg_resources` module.

`requirements.txt` lists direct dependencies; `requirements-tested.txt` pins the
direct versions in the verification environment. `environment-tested.json`
records the observed versions, including the PyTorch build. These describe the
release checks, rather than a reconstruction of the historical production runtime.
RXNMapper manages its own model weights; prepare them in an environment with
network access before offline execution. OPSIN is downloaded separately and its
SHA256 is checked against the version used by the source pipeline.
To use the verified direct versions, install with
`python -m pip install -e . -c requirements-tested.txt`.

The bundled tokenizer, confirmed by the authors to originate from DeepSeek's
official distribution, is used before inference to budget contexts, split text
and truncate oversized inputs; it is retained to preserve these decisions.
Its auxiliary token statistics are separate from the provider-reported usage
in `run_manifest.json`. Provider counts cover requests that return a usage object;
local counts and the existing fallback estimates are not billing measurements.
Transformers remains a runtime dependency of RXNMapper as well as the tokenizer.

## Configure the language-model endpoint

Copy `.env.example` to `.env` and replace the example values with your own
OpenAI-compatible inference service configuration:

```bash
cp .env.example .env
# Edit .env locally before loading it.
set -a
source .env
set +a
```

The supported environment variables are:

| Variable | Purpose |
| --- | --- |
| `DIANSHI_LLM_BASE_URL` | Your OpenAI-compatible endpoint, normally ending in `/v1`. |
| `DIANSHI_LLM_API_KEY` | Your API key. |
| `DIANSHI_LLM_MODEL` | Exact model identifier accepted by that endpoint. |
| `DIANSHI_OPSIN_JAR` | Path to the OPSIN JAR. |
| `DIANSHI_IDT_DIR` | Directory of precomputed patent-specific IDT–SMILES files. |

`DEEPSEEK_BASE_URL` and `DEEPSEEK_API_KEY` remain supported for existing setups.
Configuration precedence is defaults, then the explicit JSON configuration, then
environment variables; explicit CLI overrides such as `--model` take precedence
over those settings. Credentials belong in environment variables. `.env` is
loaded by the shell only when requested, and `.local_config.json` is not read.
HTTPS clients verify certificates.

`configs/default.json` selects the complete pipeline and CPU atom mapping. Edit
`distill.max_concurrent` and `distill.global_max_concurrent` to control request
concurrency. The CLI model string is sent to the configured provider as written;
the release does not silently translate public model versions into gateway aliases.
For a provider supporting DeepSeek's `thinking` request field, set
`distill.thinking` to `"disabled"` or `"enabled"` in the JSON configuration.
Leaving it unset sends no provider-specific thinking option.

## Prepare inputs

Place one original patent in each input directory, for example:

```text
data/patents/US_EXAMPLE/US_EXAMPLE.XML
data/idt_mapping/US_EXAMPLE.json
```

The file stem identifies the patent. Text source selection prefers XML over SGM
and TXT when several eligible files are present.

Image-derived structure information is supplied **as precomputed IDT–SMILES
JSON**, one file per patent stem. This repository consumes those tables; the
image-recognition model itself is supplied by the separate MinerU.Chem workflow.
For a minimal table layout, see `examples/idt_mapping/DEMO.json`:

```json
{
  "image-filename.png": [
    {"idt": "1", "smiles": "CC(=O)O"}
  ]
}
```

Use the identifiers and image names actually present in the patent. An absent
table leaves only text-derived structure resolution available. The production
patent corpus and production IDT tables are distributed separately from the code.
The included `DEMO` patent and IDT table are synthetic format examples.

## Run one patent

```bash
dianshi-extract data/patents/US_EXAMPLE \
  --config configs/default.json \
  --output-dir outputs/US_EXAMPLE/processed
```

Equivalent source-tree entry point:

```bash
python -m src.core.molecule_extraction_pipeline data/patents/US_EXAMPLE \
  --config configs/default.json \
  --output-dir outputs/US_EXAMPLE/processed
```

The default `B0` configuration runs the complete pipeline. Output directories
`stage1/` through `stage5/` retain intermediate records. The final JSON list is
`stage5/<patent-stem>_full.json`; each record retains its mapping status.
`run_manifest.json` records input hashes, compatible checkpoints, stages, failures
and counts. Repeating a run reuses compatible results. `--force` recomputes stages
while allowing reuse of exactly compatible cached language-model requests.

To check parsing without API requests, chemical models or OPSIN:

```bash
dianshi-extract examples/patents/DEMO \
  --end-stage 1 --output-dir outputs/demo/processed
```

## Run a collection

Create a CSV with `patent_id` and `source_file`; `source_format` is optional.
`--input-root` contains one subdirectory per `patent_id`:

```csv
patent_id,source_file,source_format
US_EXAMPLE,US_EXAMPLE.XML,XML
```

Preview a run before starting requests:

```bash
dianshi-extract-batch \
  --manifest examples/patents.csv --input-root examples/patents \
  --config configs/default.json --output-root outputs/demo-batch \
  --workers 2 --dry-run
```

For actual extraction, provide your patent manifest and input root, and remove
`--dry-run`. `--workers` controls parallel patents. Reports contain per-patent
candidate and successful-mapping counts. Batch execution also supports Slurm;
choose `--executor slurm` and pass your cluster's `--partition` when required.
Slurm workers request no GPU by default. For GPU mapping, set
`atom_mapping.use_cpu` to `false` in your configuration, remove the empty
`CUDA_VISIBLE_DEVICES` setting from your environment, and pass `--gpus 1`.
Allow Slurm to set its assigned CUDA devices for each worker.

The study's component variants remain available through `--experiment`.
`B0` is complete; `A1` omits fallback headings; `A2` omits reference completion
and procedure fusion; `A8` omits image-derived lookup; `A5` omits cross-record
lookup; `A7` restricts participant search. These are the source-code identifiers;
the manuscript's experiment labels are respectively `0`, `1`, `2`, `3a`, `3b`, `4`.

## Verify the release

```bash
python -m pip install pytest
python -m pytest tests -q
sha256sum -c SHA256SUMS
```

The regression tests simulate external providers, OPSIN and atom mapping. They
exercise parsing, reference processing, retry/recovery, cache isolation, mapping
configuration and batch reporting without starting a new extraction experiment.
See `verification.json` for the release checks actually performed.

## License and related code

Author-developed pipeline code and the author-curated name-to-SMILES dictionary
are released under Apache License 2.0; see
`LICENSE`, `NOTICE` and `THIRD_PARTY.md`. Third-party components retain their
original terms. Chemical analyses, evaluation scripts and manuscript figure code
are provided separately with the manuscript's Source Data.
