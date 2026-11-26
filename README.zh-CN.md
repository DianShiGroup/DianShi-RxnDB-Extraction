# DianShi-RxnDB Extraction

[English](README.md) · [简体中文](README.zh-CN.md)

用于从专利中抽取单步有机反应记录的上下文感知管线。
管线补全被引用的实验过程和化合物结构，提取实验字段，
并通过原子映射检验参与物角色及反应物的使用份数。

- 📄 **专利输入：** XML、旧版 USPTO PATN/TXT 和 ST.32 SGM。
- 🧪 **实验记录：** 结构、参与物角色、用量、条件、产率和实验过程。
- 🔗 **结果可追溯：** 保留来源位置、中间记录和化学一致性检查状态。

## 🚀 快速开始

支持 Linux、macOS 和 WSL，需要 **Python 3.10–3.12**，推荐 3.11。
默认使用 CPU；完整运行还需要 Java，以调用 OPSIN 解析化学名称。

```bash
git clone https://github.com/DianShiGroup/DianShi-RxnDB-Extraction.git
cd DianShi-RxnDB-Extraction
bash scripts/setup.sh
source .venv/bin/activate
```

安装脚本会创建 Python 环境；检测到 Java 时准备 OPSIN；
同时创建 `.env`，已有的 `.env` 不会被覆盖。若想先运行解析示例，
可以使用 `bash scripts/setup.sh --skip-opsin`，稍后再安装 Java 和 OPSIN。

先运行内置的合成示例，检查文档解析；此步骤**不调用外部 API**：

```bash
dianshi-extract examples/patents/DEMO --end-stage 1 --output-dir outputs/demo
```

## ⚙️ 配置与抽取

在 `.env` 中填写支持 OpenAI 兼容接口的模型服务信息，只需修改以下三项：

```dotenv
DIANSHI_LLM_BASE_URL=https://your-provider.example/v1
DIANSHI_LLM_API_KEY=your-api-key
DIANSHI_LLM_MODEL=your-model-name
```

命令会自动加载 `.env`。先检查本地配置，此命令不发送 API 请求：

```bash
dianshi-check
```

可以直接传入 XML、PATN/TXT 或 SGM 文件，也可以放在同名目录中：

```text
data/
├── patents/PATENT_ID/PATENT_ID.XML
└── idt_mapping/PATENT_ID.json
```

`idt_mapping` 存放由 MinerU.Chem **预先生成的图像标识符–SMILES 对照表**。
本仓库读取这些对照表，不包含图像结构识别模型。
具体格式见[输入说明](docs/usage.md#inputs--输入)。

运行完整管线：

```bash
dianshi-extract data/patents/PATENT_ID/PATENT_ID.XML
```

默认输出到 `outputs/<专利文件名>/`；使用 `--output-dir PATH` 可指定其他位置。

首次进行原子映射时，RXNMapper 可能需要下载模型权重。

## 📦 查看结果

```text
outputs/PATENT_ID/
├── stage1/ … stage4/           # 中间记录
├── stage5/PATENT_ID_full.json  # 最终反应记录及映射状态
└── run_manifest.json          # 输入、配置、进度和数量统计
```

再次执行相同命令，可以复用兼容的已完成阶段，继续运行。

## 更多说明

- [使用指南](docs/usage.md)：手动安装、批处理、缓存、GPU 和 Slurm。
- [Prompt 说明](docs/prompts.md)：各提示词的职责及文件改名对照。
- [发布记录](docs/release/)：代码来源、环境和验证信息。

作者开发的代码及自行整理的名称–SMILES 字典采用 [Apache License 2.0](LICENSE)。
随附资源和依赖的说明见 [NOTICE](NOTICE) 与[第三方信息](THIRD_PARTY.md)。
