# Usage guide / 使用指南

[English README](../README.md) · [中文 README](../README.zh-CN.md)

Run commands from the repository root after activating `.venv`.
以下命令均在仓库根目录执行，并先激活 `.venv`。

## Installation / 安装

The recommended installation is `bash scripts/setup.sh`. For manual installation:
推荐使用 `bash scripts/setup.sh`；也可以手动安装：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=68,<81'
python -m pip install -e . -c requirements-tested.txt
python scripts/download_opsin.py
cp -n .env.example .env
```

Python 3.10–3.12 is supported; 3.11 was used for release verification.
Java is required for OPSIN. Windows users can use WSL.
The editable installation reads prompts and other resources from this source tree;
keep the repository in place. RXNMapper may download weights on its first use.

支持 Python 3.10–3.12，发布验证使用 3.11。OPSIN 需要 Java，
Windows 用户可使用 WSL。安装采用 editable 模式，运行时读取仓库中的提示词等资源，
因此请保留源码目录。RXNMapper 首次运行可能下载模型权重。

On Linux x86-64, the setup script installs CPU-only PyTorch 2.6 before the other
dependencies. If Java is not installed, it prints the next steps for OPSIN.
Use `bash scripts/setup.sh --skip-opsin` to prepare the parsing demo first.

Linux x86-64 环境下，安装脚本会先安装 CPU 版 PyTorch 2.6，再安装其他依赖。
未检测到 Java 时会提示 OPSIN 的后续安装步骤。也可用
`bash scripts/setup.sh --skip-opsin` 先准备文档解析示例。

Optional reaction-class/name enrichment / 可选的反应类别及名称补充：

```bash
python -m pip install -e '.[enrichment]'
```

`requirements.txt` lists direct dependencies. `requirements-tested.txt` and
the files in [release records](release/) document the verification environment.
The tokenizer is from DeepSeek's official distribution; bundled-resource terms
are described in [THIRD_PARTY.md](../THIRD_PARTY.md).

`requirements.txt` 列出直接依赖，`requirements-tested.txt` 和[发布记录](release/)
记录验证环境。随附 tokenizer 来源为 DeepSeek 官方；资源说明见
[THIRD_PARTY.md](../THIRD_PARTY.md)。

## Configuration / 配置

Edit `.env`, then run `dianshi-check` to check local prerequisites without API calls.
The three required model settings are `DIANSHI_LLM_BASE_URL`,
`DIANSHI_LLM_API_KEY` and `DIANSHI_LLM_MODEL`.

修改 `.env` 后运行 `dianshi-check`，可在不调用 API 的情况下检查本地配置。
模型服务必填项为 `DIANSHI_LLM_BASE_URL`、`DIANSHI_LLM_API_KEY` 和 `DIANSHI_LLM_MODEL`。

| Setting / 设置 | Purpose / 用途 |
| --- | --- |
| `DIANSHI_LLM_BASE_URL` | OpenAI-compatible endpoint / OpenAI 兼容接口地址 |
| `DIANSHI_LLM_API_KEY` | Service API key / 模型服务密钥 |
| `DIANSHI_LLM_MODEL` | Model identifier accepted by your service / 服务支持的模型标识 |
| `DIANSHI_OPSIN_JAR` | OPSIN JAR path / OPSIN JAR 路径 |
| `DIANSHI_IDT_DIR` | Patent-specific image structure tables / 各专利的图像结构对照表目录 |

Keep credentials in `.env` or the process environment; `.env` is ignored by Git.
Commands load the repository-root `.env` automatically. Existing process environment
values take priority, and `.env` values are read literally without shell-variable expansion.
Use `--config path/to/config.json` for pipeline settings and `--model MODEL`
for a one-run model override. CLI overrides take priority over environment variables,
which take priority over JSON configuration and defaults.
The model identifier is sent to your service unchanged.

密钥保存在 `.env` 或进程环境变量中，Git 会忽略 `.env`。
命令自动读取仓库根目录的 `.env`；已有进程环境变量优先，`.env` 的值按原文读取，不展开 shell 变量。
管线设置可通过 `--config path/to/config.json` 指定；`--model MODEL` 可临时覆盖模型。
优先级依次为命令行、环境变量、JSON 配置、默认值。模型标识会原样发送给服务。

`configs/default.json` selects CPU mapping. Adjust `distill.max_concurrent`
and `distill.global_max_concurrent` to match your service's request limits.
Both default to 4, as does `filter.max_concurrent`.
If supported by your provider, `distill.thinking` can be set to `"disabled"`
or `"enabled"`; leaving it unset sends no provider-specific thinking option.

`configs/default.json` 默认使用 CPU 映射。可按服务限流调整
`distill.max_concurrent` 和 `distill.global_max_concurrent`。
这两项以及 `filter.max_concurrent` 默认均为 4。
若服务支持，可将 `distill.thinking` 设为 `"disabled"` 或 `"enabled"`；
不设置时不发送该服务专用选项。

## Inputs / 输入

A single-patent command accepts either a source file or its containing directory.
For batch processing, use one same-named directory per patent:

单篇抽取可直接传入源文件，也可传入所在目录。批处理时，每篇专利使用独立的同名目录：

```text
data/
├── patents/
│   └── PATENT_ID/
│       └── PATENT_ID.XML
└── idt_mapping/
    └── PATENT_ID.json
```

Supported sources are XML, legacy USPTO PATN/TXT and ST.32 SGM. When multiple
eligible formats exist, XML is preferred over SGM and TXT.
Bundled DTDs and entity files support historical formats.

支持 XML、旧版 USPTO PATN/TXT 和 ST.32 SGM。多个可用格式同时存在时，
优先使用 XML，其次 SGM 和 TXT。仓库附带的 DTD 与实体定义用于解析历史格式。

Image-derived structures are supplied as **precomputed identifier–SMILES tables**,
one JSON file per patent. The separate MinerU.Chem workflow produces these tables;
its image-recognition model is not included here. Minimal layout:

图像中的结构通过**预先生成的标识符–SMILES 对照表**输入，每篇专利对应一个 JSON。
对照表由独立的 MinerU.Chem 流程生成，本仓库不包含图像识别模型。最简格式：

```json
{
  "image-filename.png": [
    {"idt": "1", "smiles": "CC(=O)O"}
  ]
}
```

Use image names and identifiers from the actual patent. Without a table,
text-based structure resolution remains available. The bundled `DEMO` patent
and structure table are synthetic format examples.

图像名和标识符须与专利内容对应。未提供对照表时仍可进行文本结构解析。
仓库中的 `DEMO` 专利和对照表均为合成的格式示例。

## Single patent and stages / 单篇专利与阶段

```bash
dianshi-extract data/patents/PATENT_ID/PATENT_ID.XML
```

Without `--output-dir`, results go to `outputs/<patent-stem>/`. To choose another
location, append `--output-dir PATH`. A patent directory is also accepted as input.

不指定 `--output-dir` 时，结果默认存放于 `outputs/<专利文件名>/`。
可添加 `--output-dir PATH` 指定其他位置，也可以将输入改为专利所在目录。

| Stage / 阶段 | Main work / 主要工作 | Required tools / 工具 |
| --- | --- | --- |
| 1 | Parse the patent / 专利文档解析 | Bundled parsers and document resources / 内置解析器及文档资源 |
| 2–3 | Recover context, extract and check experimental fields / 上下文补全、实验字段抽取与检查 | Model service / 模型服务 |
| 4 | Resolve molecular structures / 分子结构解析 | OPSIN; image structure tables / OPSIN、图像结构对照表 |
| 5 | Atom mapping and qualification / 原子映射与检查 | RXNMapper |

The parsing example makes no API calls and does not require Java:
只检查解析时，不调用 API，也不需要 Java：

```bash
dianshi-extract examples/patents/DEMO --end-stage 1 --output-dir outputs/demo
```

Final records are in `stage5/<patent-stem>_full.json`. Intermediate files remain
in `stage1/` through `stage4/`; `run_manifest.json` records configuration, hashes,
stage status, failures and counts.

最终记录保存在 `stage5/<专利文件名>_full.json`；中间文件保存在 `stage1/` 至 `stage4/`。
`run_manifest.json` 记录配置、文件哈希、阶段状态、失败信息和数量统计。

## Resume and cache / 续跑与缓存

Repeat the same command to reuse compatible results. `--force` recomputes stages
while allowing exactly compatible cached model requests to be reused.
Use a new output directory to keep separate runs. `--cache-dir PATH` selects a
shared request cache; request compatibility is checked before reuse.

再次执行相同命令会复用兼容结果。`--force` 重新执行各阶段，但仍可复用完全兼容的模型请求缓存。
不同运行可使用不同输出目录。`--cache-dir PATH` 指定共享请求缓存，复用前会检查兼容性。

## Batch processing / 批处理

Create a CSV with `patent_id` and `source_file`; `source_format` is optional.
`--input-root` contains one directory per patent ID.

CSV 至少包含 `patent_id` 和 `source_file` 两列，`source_format` 可选。
`--input-root` 下每个专利 ID 对应一个目录。

```csv
patent_id,source_file,source_format
PATENT_ID,PATENT_ID.XML,XML
```

Preview using the bundled example; `--dry-run` sends no model requests:
使用内置示例预览任务，`--dry-run` 不发送模型请求：

```bash
dianshi-extract-batch \
  --manifest examples/patents.csv --input-root examples/patents \
  --output-root outputs/demo-batch --workers 2 --dry-run
```

For actual extraction, supply your own manifest and input root, then remove
`--dry-run`. `--workers` controls concurrent patents (default: 1), independently of the
within-patent request concurrency in `configs/default.json`.

正式抽取时替换为自己的清单和输入目录，并去掉 `--dry-run`。
`--workers` 控制并行专利数量，默认 1；单篇专利内的请求并发由 `configs/default.json` 控制。

For Slurm, add `--executor slurm` and, when required, `--partition PARTITION`.
Workers request no GPU by default.

Slurm 环境可添加 `--executor slurm`，必要时指定 `--partition PARTITION`。
默认不申请 GPU。

## GPU mapping / GPU 映射

CPU is the default. For GPU mapping, install a PyTorch build compatible with
your CUDA environment, remove the empty `CUDA_VISIBLE_DEVICES` setting from
`.env` and the process environment, and set `atom_mapping.use_cpu` to `false`
in your JSON configuration. For Slurm, also pass `--gpus 1` and let Slurm assign
the device. Start a new Python process after changing device settings.

默认使用 CPU。使用 GPU 时，安装与 CUDA 环境兼容的 PyTorch，
删除 `.env` 及进程环境中空的 `CUDA_VISIBLE_DEVICES` 设置，
并将 JSON 配置中的 `atom_mapping.use_cpu` 改为 `false`。
Slurm 运行时还需添加 `--gpus 1`，由 Slurm 分配设备。修改设备设置后须重新启动 Python 进程。

## Component variants / 组件消融

Use `--experiment ID` with the single-patent or batch command.
单篇或批处理命令均可通过 `--experiment ID` 选择组件配置。

| Code ID / 代码标识 | Manuscript label / 论文标识 | Configuration / 配置 |
| --- | --- | --- |
| `B0` | 0 | Complete pipeline / 完整管线 |
| `A1` | 1 | Omit fallback headings / 去掉补充实验标题识别 |
| `A2` | 2 | Omit reference completion and procedure fusion / 去掉引用补全与过程融合 |
| `A8` | 3a | Omit image-derived lookup / 去掉图像结构对照表查询 |
| `A5` | 3b | Omit cross-record lookup / 去掉跨记录结构查询 |
| `A7` | 4 | Restrict participant search / 限制参与物配置搜索 |

## Troubleshooting and tests / 排错与测试

- **Missing API settings / 缺少 API 设置:** edit the three model values in `.env`, then run `dianshi-check`.
- **Missing OPSIN / 缺少 OPSIN:** install Java, then run `python scripts/download_opsin.py`.
- **Model service rejects the model / 模型不存在:** use the exact identifier accepted by your endpoint.
- **Rate limits / 请求限流:** reduce request concurrency and batch `--workers`.
- **GPU memory errors / GPU 显存不足:** keep the default CPU mode or reduce parallelism.

Offline regression checks / 离线回归检查：

```bash
python -m pip install -e '.[dev]'
python -m pytest tests -q
```

These tests simulate external services and chemical tools.
这些测试通过模拟外部服务和化学工具运行，不会发起新的抽取实验。
