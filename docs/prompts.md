# Prompt guide / 提示词说明

[English README](../README.md) · [中文 README](../README.zh-CN.md)

Prompt files live in [`prompts/`](../prompts/). Their names describe their jobs;
renaming preserves the original prompt contents.

提示词位于 [`prompts/`](../prompts/)；文件名直接对应任务职责。
此次重命名保留了原有提示词内容。

| File / 文件 | Purpose / 用途 |
| --- | --- |
| `extract_experimental_records.txt` | Identify experimental records and procedure units / 识别实验记录和过程单元 |
| `extract_general_procedures.txt` | Extract reusable general procedures / 提取可复用的通用实验方法 |
| `extract_procedure_references.txt` | Identify reference keywords for cross-unit retrieval / 提取用于跨单元检索的引用关键词 |
| `match_general_procedures.txt` | Match a record to one or more general procedures / 匹配记录与一个或多个通用方法 |
| `fuse_referenced_procedures.txt` | Combine referenced procedures with the target experiment's substitutions and conditions / 结合目标实验的替换与条件，融合引用过程 |
| `extract_reaction_fields.txt` | Extract participants, roles, amounts, conditions and yield / 抽取参与物、角色、用量、条件和产率 |
| `review_reaction_fields.txt` | Check and correct the extracted fields / 检查并修正已抽取字段 |
| `generate_chemical_synonyms.txt` | Generate conservative alternative names for structure resolution / 生成用于结构解析的保守同义名称 |

## Previous filenames / 原文件名对照

| Previous / 原文件名 | Current / 当前文件名 |
| --- | --- |
| `prompt.txt` | `extract_experimental_records.txt` |
| `prompt_method.txt` | `extract_general_procedures.txt` |
| `prompt_keyword.txt` | `extract_procedure_references.txt` |
| `judgeRel.txt` | `match_general_procedures.txt` |
| `fuse.txt` | `fuse_referenced_procedures.txt` |
| `prompt0.txt` | `extract_reaction_fields.txt` |
| `prompt0_check.txt` | `review_reaction_fields.txt` |

`generate_chemical_synonyms.txt` retains its name. The unused
`select_smiles_from_candidates.txt` was removed.

`generate_chemical_synonyms.txt` 未改名；没有运行调用的
`select_smiles_from_candidates.txt` 已移除。
