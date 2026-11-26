# Third-party software and bundled resources

The Apache License 2.0 in this repository applies to author-developed code and
the author-curated name-to-SMILES dictionary identified below.
It does not replace the terms of external software, models or reference files.

## Dependencies and external services

Python dependencies are installed separately through `requirements.txt` and the
optional extras in `pyproject.toml`. Their distributions contain their own
licences. These include RDKit, RXNMapper, PyTorch, Transformers, OpenAI's Python
client, HTTPX and lxml. Optional RXN-INSIGHT enrichment is installed separately.
Language-model access and model weights remain subject to their providers' terms.

OPSIN 2.8.0 is an external executable and is not bundled. The download helper
selects its official GitHub release and checks its SHA-256. OPSIN and the
dependencies within its JAR retain the licences and notices supplied with that
distribution; the repository's Apache licence does not relicense the JAR.

## Bundled reference files

* `dtds/` and `entities/` preserve the patent-format resources from the local
  source pipeline. ISO entity files contain copyright and conditional copying
  notices, including the requirement to retain those notices. Other headers
  identify USPTO, OASIS or W3C format specifications. All original notices are
  retained byte for byte.
* `src/dianshi_rxndb/tokenization/tokenizer.json` and `src/dianshi_rxndb/tokenization/tokenizer_config.json` are the local
  tokenizer assets used for context budgeting, text splitting and truncation,
  as well as auxiliary usage estimates. They are retained to preserve the
  existing preprocessing behavior. The authors confirmed that these assets came
  from DeepSeek's official distribution, as also recorded in the source project's
  token-usage guide. The exact upstream model revision and redistribution licence
  are not recorded in the local files and remain to be verified.

## Author-curated resources

`src/dianshi_rxndb/processors/molecule/merged_name_smiles_mapping.json` is the authors'
46,928-entry name-to-SMILES reference dictionary, retained unchanged from the
source pipeline. The authors confirmed that they compiled this resource. It is
released under this repository's Apache License 2.0 together with the
author-developed code.

`docs/release/provenance.json` records the source and release checksums of bundled resources.
Patent corpora, production IDT–SMILES tables, third-party recognition models,
private credentials and OPSIN binaries are not included. The small examples in
`examples/` were created for this release and contain synthetic chemistry text.
