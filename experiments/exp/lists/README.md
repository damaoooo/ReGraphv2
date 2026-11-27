# 本轮测试函数池和候选列表（`cpu_seed42`）

依据：`~/Downloads/rell/workspace/docs/EXPERIMENT_PLAN.md` §2、§3、附录 A。脚本都在 `~/Downloads/rell/workspace/exp/s3/`。下面的路径都相对 `~/Downloads/rell/workspace/exp/`。

> **`cpu_seed42` 是所有方法的正式列表。`cpu_seed42_dejina` 只给 DEJINA 用**（2026-11-04，计划 v1.11）。
> - dejina 是 r2 的子集：去掉 DEJINA（Hex-Rays 伪代码）在任一边反编译失败的函数（Dataset-1 361 行、coreutils 59 行），再重新去掉单例组（Dataset-1 4 行、coreutils 1 行）。
> - dejina 的池：Dataset-1 464,584 行（26,560 组），coreutils 45,647 行（1,856 组），存在 `pools/<ds>/pool_rows_dejina.npy`。
> - keys.parquet 和行号与 r2 完全相同；抽样规则、种子、编号不变。脚本是 `s3/pool_dejina.py` 和 `s3/sample_dejina.py`。
> - dejina 的 `pool_rows.npy` 只含池内行，不是 0..N-1。
> - 其他方法的结果都以 r2 为准，不在 dejina 上重做。

## 文件

| 路径 | 内容 |
|---|---|
| `pools/{dataset1,coreutils}/keys.parquet` | 测试函数池，每行一个函数，`row` = 0..N-1，所有方法都按这个行号取 embedding / 特征 |
| `pools/{dataset1,coreutils}/pool_rows.npy` | 0..N-1（池就是 keys 全表） |
| `pools/{dataset1,coreutils}/pool_report.json` | 每一步过滤前后的数量、改名规则使用次数、各架构 / 编译器 / 优化级别的分布 |
| `lists/cpu_seed42/{dataset1,coreutils}/` | 候选列表：`<任务>/anchors.npy`、`positives.npy`、`neg_p100_<块>.npy`、`neg_p10000_<块>.npy`（uint32，值是 keys 的 `row`），以及 `pool_rows.npy`、`summary.json`、`MANIFEST.json` |
| `lists/cpu_seed42/tests/<数据集>.json` | 合法性和确定性检查结果 |
| `lists/cpu_seed42/PUBLISHED.json` | 两个数据集都通过检查后写入 |

## keys.parquet 的列

| 列 | 含义 |
|---|---|
| `row` | 池内行号 |
| `bin` | Dataset-1：`<project>/<arch>-<compiler>-<version>-<opt>_<library>`；coreutils：`coreutils/<arch>-<compiler>-<version>-<opt>_<program>` |
| `project`、`library`（Dataset-1）/ `program`（coreutils） | 函数组的组成部分 |
| `function_name` | IDA 函数名（原始二进制），也就是 ReLL 测试集里的 `function_name` |
| `arch`、`bits`、`compiler`、`version`、`opt` | 原始二进制的构建标签。`.re` 的任务标签也用这些，不看 `.re` 的 ELF 头 |
| `idb_path` | S2 特征里的二进制标识（`IDBs/Dataset-1/...i64` 或 `IDBs/coreutils/...i64`），原始二进制和 Oc `.re` 共用 |
| `fva` | 函数在原始二进制里的起始地址（小写十六进制），用来取原始二进制的特征 |
| `re_fva`、`re_name` | 同一函数在 Oc `.re` 里的地址和 IDA 名字，用来取 `.re` 的特征。名字一般和 `function_name` 相同，例外是 `sub_X` → `_sub_X`、`.X` → `_X` |
| `bb_num`、`hashopcodes` | 原始二进制的 Talos flowchart 值 |
| `rell_row_<L>`（L = O0 O1 O2 O3 Os Oz Oc） | 该函数在 `<数据集>-<L>-fused/test_final_set/train_dataset_pool` 里的行号，也就是 ReLL 第 L 级测试 embedding 的行 |

## 函数组和任务

- 函数组：Dataset-1 是 `(project, library, function_name)`；coreutils 是 `(program, function_name)`。
- 任务：

  | 任务 | 正样本必须不同的 | 正样本必须相同的 |
  |---|---|---|
  | XA | 指令集族（arm / mips / x86） | 位数、编译器、版本、优化级别 |
  | XO | 优化级别 | 指令集族、位数、编译器、版本 |
  | XC | 编译器（gcc ↔ clang），不比较版本号 | 优化级别、指令集族、位数 |
  | XM | 同组任意其他构建 | 无要求 |

- 抽样：
  - 沿用 `shared_candidates/sample_candidates.py`，没有改动；只通过 `s3/sample.py` 替换函数池、函数组和任务定义；
  - 种子 42；数据集编号 Dataset-1 = 1、coreutils = 2；任务编号 XA = 1、XO = 2、XC = 3、XM = 4；
  - 每个任务最多 10 万个 query，每个 query 配 1 个正样本；负样本有放回抽取，排除 anchor 的整个函数组；
  - Pool100 和 Pool10000 两种；
  - 平局算正样本赢，MRR 不截断。
- MANIFEST 里 `negative_exclusion` 的说明文字写的是 `(proj, lib, function_name)`。这是沿用的模板文字；coreutils 实际排除的组是 `(program, function_name)`，见 `sample.py`。
