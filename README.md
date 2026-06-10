# ECG Arrhythmia Classification Based on CNN-LSTM-SE

本项目是高级软件工程课程项目，参考论文 **An Arrhythmia Classification Model Based on a CNN-LSTM-SE Algorithm**，实现基于 ECG 心电信号的心律失常分类系统，并增加 Streamlit 可视化演示界面。

## Paper Reference

- Paper: **An Arrhythmia Classification Model Based on a CNN-LSTM-SE Algorithm**
- Authors: Ao Sun, Wei Hong, Juan Li, Jiandong Mao
- Journal: Sensors, 2024, 24, 6306
- DOI: https://doi.org/10.3390/s24196306

本项目参考论文的主要思想：

- 使用 MIT-BIH Arrhythmia Database 作为 ECG 数据来源。
- 以 R 波为中心切分固定长度 360 点的 ECG 心拍片段。
- 使用 CNN 提取局部空间特征，LSTM 捕获时序特征。
- 使用 SE 通道注意力模块增强重要特征通道。

## Dataset

数据来源为 MIT-BIH Arrhythmia Database（PhysioNet），共 48 条记录。

分类标签：

| Label | Meaning                    | 中文含义       |
| ----- | -------------------------- | -------------- |
| N     | Normal beat                | 正常心拍       |
| A     | Atrial premature beat      | 房性早搏       |
| V     | Ventricular premature beat | 室性早搏       |
| L     | Left bundle branch block   | 左束支传导阻滞 |
| R     | Right bundle branch block  | 右束支传导阻滞 |

处理后数据格式：

```text
record_id,label,x_0,x_1,x_2,...,x_359
```

每行一个 ECG 心拍片段，360 个采样点（约 1 秒）。

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 准备数据

如果本地已有 MIT-BIH 原始文件：

```bash
python src/prepare_dataset.py --use-local --max-per-class 3000
```

如需从 PhysioNet 下载完整 MIT-BIH 数据库：

```bash
python src/prepare_dataset.py --download --max-per-class 3000
```

### 训练模型

```bash
python src/train.py --model cnn_lstm_se
```

### 评估模型

```bash
python src/evaluate.py --model cnn_lstm_se
```

### 启动 Streamlit 演示

```bash
streamlit run app.py
```

### 生成测试用 CSV

```bash
python test/export_test_csv.py
```

## Streamlit Demo

演示界面支持：

- 上传 ECG CSV 文件（360 点）进行预测。
- 选择内置演示 ECG（从数据集中取真实样本）。
- 显示模型预测类别及五类概率。

## Notes

本项目用于课程学习和论文复现展示，不用于真实医学诊断。
