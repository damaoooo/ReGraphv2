"""S4: write rell/RESULTS_rell.md from the published score dirs (scores/cpu_seed42/by_label/rell_<L>/<ds>).
Re-run whenever another level is scored. Old numbers are hand-copied from EXPERIMENT_SUMMARY §3.2 / §5.8 (old lists).
"""
import json
from pathlib import Path

E = Path.home() / "ReLL-exp"
LEVELS = ["O0", "O1", "O2", "O3", "Os", "Oz", "Oc"]
TASKS = ["XA", "XO", "XC", "XM"]
# old Dataset-1 (10-25 models, Talos intersection talos_all, old XA/XC definitions): R@1 @100 per task, XM@10k
OLD_D1 = {"Oc": (97.0, 80.6, 59.6, 76.3, 54.3), "Os": (93.6, 84.6, 65.5, 78.4, 51.4), "Oz": (93.4, 82.1, 62.4, 76.2, 50.8),
          "O0": (95.4, 77.5, 54.8, 72.7, 49.5), "O3": (91.5, 85.0, 65.2, 77.7, 47.7), "O2": (90.9, 85.2, 65.4, 77.8, 47.3),
          "O1": (90.8, 84.1, 64.6, 76.7, 46.2)}
# old coreutils (Dataset-1 Oc 10-25 model, list cpu_seed42_v1_coreutils_d): R@1 pool100 | pool10000
OLD_CU_OC = {"XA": (97.7, 85.0), "XO": (97.7, 86.2), "XC": (96.7, 80.9), "XM": (96.4, 79.5)}


def load(L, ds):
    p = E / f"scores/cpu_seed42/by_label/rell_{L}/{ds}/results.json"
    return json.loads(p.read_text()) if p.exists() else None


def cell(r, t, P, k):
    return f"{r['tasks'][t][f'pool{P}'][k]:.1f}"


out = ["# ReLL 本轮结果（S4）", "",
       "- 列表 `cpu_seed42`：每个数据集一个混合池，任务定义见计划 §2；分数 = L2 归一化 embedding 的 fp32 点积，平局算正样本赢，MRR 不截断。",
       "- 模型：本轮数据训练（`rell-train` @422068a，超参数同 10-25），每级自己的模型；coreutils 只推理。",
       "- 打分在 gpu1 的 GPU 上用原样的 `score_candidates.py`；每格是 R@1 / MRR（%）。", ""]
for ds, name in (("dataset1", "Dataset-1（开发集，464,949 个函数）"), ("coreutils", "coreutils（主测试集，45,707 个函数）")):
    for P in (100, 10000):
        out += [f"## {name}，Pool{P}", "", "| 级别 | " + " | ".join(TASKS) + " |", "|---|" + "---|" * len(TASKS)]
        for L in LEVELS:
            r = load(L, ds)
            row = [f"{cell(r, t, P, 'R1')} / {cell(r, t, P, 'MRR')}" if r else "未完成" for t in TASKS]
            out.append(f"| {L} | " + " | ".join(row) + " |")
        out.append("")
out += ["## 旧数据对照（列表不同，只作参考）", "",
        "旧版：10-25 模型（关内联前的 Dataset-1），Talos 交集 talos_all，**旧任务定义**（XA 族和位数都不同；XC 编译器、版本、优化都不同）。", "",
        "| 级别 | 旧 XA@100 | 旧 XO@100 | 旧 XC@100 | 旧 XM@100 | 旧 XM@10k | 新 XA@100 | 新 XO@100 | 新 XC@100 | 新 XM@100 | 新 XM@10k |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for L in LEVELS:
    r = load(L, "dataset1")
    new = [cell(r, t, 100, "R1") for t in TASKS] + [cell(r, "XM", 10000, "R1")] if r else ["未完成"] * 5
    out.append(f"| {L} | " + " | ".join(f"{x:.1f}" for x in OLD_D1[L]) + " | " + " | ".join(new) + " |")
out += ["", "coreutils，Oc，R@1 Pool100 \\| Pool10000（旧：Dataset-1 旧 Oc 模型 + `_d` 列表；新：新 Oc 模型 + `cpu_seed42`）：", "",
        "| 任务 | 旧 | 新 |", "|---|---|---|"]
r = load("Oc", "coreutils")
for t in TASKS:
    new = f"{cell(r, t, 100, 'R1')} \\| {cell(r, t, 10000, 'R1')}" if r else "未完成"
    out.append(f"| {t} | {OLD_CU_OC[t][0]:.1f} \\| {OLD_CU_OC[t][1]:.1f} | {new} |")
out += ["", "完整测试集上的对照（训练脚本自带的随机评测，同一模型类型，不同数据）：Oc 的 R@1 Pool10000 旧 0.524 → 新 0.783，"
        "和列表上 XM@10k 的提升一致。", ""]
(E / "rell/RESULTS_rell.md").write_text("\n".join(out))
print("\n".join(out))
