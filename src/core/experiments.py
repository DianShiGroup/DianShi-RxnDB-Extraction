"""The reviewed experiment matrix; default behavior is the full baseline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    id: str
    label: str
    first_changed_stage: int
    other_headings: bool = True
    fusion: bool = True
    cross_record_mapping: bool = True
    pubchem: bool = True
    extra_search: bool = True
    idt_structures: bool = True


EXPERIMENTS = {
    "B0": Experiment("B0", "完整管线", 1),
    "A1": Experiment("A1", "无其他标题建单元", 1, other_headings=False),
    "A2": Experiment("A2", "无引用融合", 2, fusion=False),
    "A5": Experiment("A5", "无跨记录 ID 名称解析", 4, cross_record_mapping=False),
    "A7": Experiment("A7", "仅 baseline 映射", 5, extra_search=False),
    "A8": Experiment("A8", "无外部 IDT 结构补全", 4, idt_structures=False),
    "A57": Experiment("A57", "无跨记录解析且仅 baseline 映射", 4, cross_record_mapping=False, extra_search=False),
}


def experiment_id(value):
    value = str(value).upper()
    if value in ("0", "B0"):
        return "B0"
    if value.isdigit():
        value = "A" + value
    if value == "A6":
        raise ValueError("A6 在 dev/check 不适用：当前分支不调用 PubChem，与 B0 重复，不应付费运行。")
    if value not in EXPERIMENTS:
        raise ValueError("支持 B0/0、A1/1、A2/2、A5/5、A7/7、A8/8、A57/57；A3/A4 已改为基线审计。")
    return value
