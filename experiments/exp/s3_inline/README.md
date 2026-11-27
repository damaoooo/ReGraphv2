# Inline 消融：测试池和候选列表（2026-11-13）

这里是 `exp/s3/` 主实验脚本的副本，只改了三处：

- 输入路径可配置，默认指向 inline 数据；
- ReLL 级别只用 Oc；
- 去掉 gcc 的克隆和片段。

主实验已经发布的 `s3/`、`pools/`、`lists/cpu_seed42` 都不动。

**等价性已验证**：用主数据的配置运行时，生成的 `keys.parquet` 和 `pools/{dataset1,coreutils}/keys.parquet` 逐列一致（464,949 / 45,707 行）。主数据的配置是：

```
TABLES=features/tables LEVELS_DIR=features/levels POOL_LEVELS=O0,O1,O2,O3,Os,Oz,Oc CLONE_FILTER=0
TALOS_TEST=talos/original/protocol/testing_Dataset-1.csv
```

## 规则（用户 11-13 定）

- 和主实验同一套协议：≥5 个基本块，Dataset-1 用 Talos 测试选集（种子 11），coreutils 做组内 hashopcodes 去重和 gnulib 去重，两边输入齐全，Catalog1 可算，去掉单例组；候选列表 PCG64 种子 42，Pool100 和 Pool10000。
- ReLL 只要求 **Oc** 的测试集里有。主实验要求 7 个级别都有。
- **去掉克隆和片段**：函数名带 `.isra`、`.constprop`、`.part`、`.cold` 的不进池。
- **ICF 多名**不用额外处理：特征按地址取，IDA 在一个地址上只给一个名字。
- 主实验的池里也有少量克隆：Dataset-1 467 个、coreutils 659 个，按旧规则保留。做共同子集时，这些函数因为不在 inline 池里，会自然被排除。

## 运行顺序（数据到了以后，在 `workspace/exp` 下执行）

| # | 依赖 | 命令 |
|---|---|---|
| 1 | `data/ida-features-inline/` 四组 S2 特征 | `python s3_inline/collect.py features-inline/tables 16` |
| 2 | 1 | `python s3_inline/make_flowchart_csv.py features-inline/tables talos-inline` |
| 3 | 2 | Talos 选集：照 `s3/run_protocol.sh` 运行，把 `T` 换成 `talos-inline`，种子 11，baseline venv |
| 4 | `data/{Dataset-1,Coreutils}-inline-Oc-fused/` | `python s3_inline/level_keys.py features-inline/levels`（默认只做 Oc） |
| 5 | 1、3、4 | `python s3_inline/pool_dataset1.py`、`python s3_inline/pool_coreutils.py` → `pools-inline/` |
| 6 | 5 | `python s3_inline/sample.py publish <ds> lists/cpu_seed42_inline`，再跑 `test` |
| 7 | 5 | `python s3_inline/make_common.py pools pools-inline pools-common` |
| 8 | 7 | 共同子集的候选列表只抽一份：`POOL_OUT=pools-common/noinline LIST_PROTOCOL=cpu_seed42_inline_common python s3_inline/sample.py publish <ds> lists/cpu_seed42_inline_common`。两版的 `keys.parquet` 行序相同，同一份列表对两版都适用 |

- 第 4 步依赖 Cluster 的 Oc 数据集，而它卡在 inode 配额上。
- 不训练的方法如果想先出数，可以先按 1–3 + 5 建一个"不要求 ReLL"的临时池：`POOL_LEVELS=` 设为空需要改脚本，目前没有实现。正式结果必须等第 4 步完成。

## 产出

| 目录 | 内容 |
|---|---|
| `features-inline/tables`、`features-inline/levels` | 特征表、ReLL 测试集的行号表 |
| `talos-inline/` | Talos 选集 |
| `pools-inline/{dataset1,coreutils}/` | inline 测试池 |
| `lists/cpu_seed42_inline/` | inline 测试池的候选列表 |
| `pools-common/{noinline,inline}/{ds}/` | 配对的共同子集，含 `pool_row` 列，指向各自原池的行号 |
| `lists/cpu_seed42_inline_common/` | 共同子集的候选列表 |
