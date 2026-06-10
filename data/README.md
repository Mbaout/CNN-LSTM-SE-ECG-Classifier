# Data Description

本项目数据来源为 **MIT-BIH Arrhythmia Database**（PhysioNet），是 ECG 心律失常分类研究中常用的公开数据集，也是参考论文使用的数据集。

## Directory

```text
data/
├── README.md
├── raw/mitdb/                  # 原始 MIT-BIH 文件 (.dat/.hea/.atr)，共 48 条记录
└── processed/
    └── mitbih_subset.csv       # 处理后的训练数据集
```

- `raw/mitdb/`: 原始 MIT-BIH 数据文件，通过 `prepare_dataset.py` 下载或放入。
- `processed/`: 处理后的训练数据集 `mitbih_subset.csv`，训练脚本直接读取此文件。

## Label Mapping

| Label | English Meaning | 中文含义 |
|---|---|---|
| N | Normal beat | 正常心拍 |
| A | Atrial premature beat | 房性早搏 |
| V | Ventricular premature beat | 室性早搏 |
| L | Left bundle branch block beat | 左束支传导阻滞 |
| R | Right bundle branch block beat | 右束支传导阻滞 |

## Processed CSV Format

```text
record_id,label,x_0,x_1,x_2,...,x_359
```

- `record_id`: ECG 记录编号，例如 `100`、`101`。
- `label`: 心拍类别，取值为 `N`、`A`、`V`、`L`、`R`。
- `x_0` 到 `x_359`: 固定长度 360 的 ECG 心拍片段（已 Z-score 标准化）。

## Why 360 Points

参考论文以 360 Hz 采样频率、R 波峰值为中心截取：向前 179 点 + R 波峰 + 向后 180 点 = 360 点，约 1 秒 ECG 信号，包含完整心拍形态特征。

## Data Preparation

```bash
# 本地已有 MIT-BIH 文件
python src/prepare_dataset.py --use-local --max-per-class 3000

# 从 PhysioNet 下载全量记录
python src/prepare_dataset.py --download --max-per-class 3000
```

脚本流程：

1. 读取 MIT-BIH 记录的 MLII 导联信号和 `atr` 注释。
2. 筛选 `N`、`A`、`V`、`L`、`R` 五类心拍。
3. 以注释位置为中心截取 360 点心拍片段。
4. 对每个片段做 Z-score 标准化。
5. 按每类最大数量截取子集，保存为 `mitbih_subset.csv`。
