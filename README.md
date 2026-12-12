# GutMIM-paper 使用示例

运行需要已有 GutMIM 研究源码（包含 `model/`）、冻结先验、模型权重和对应队列数据。
将本仓库放在研究工程根目录的 `GutMIM-paper/` 下，沿用已有的数据与模型资产。

各示例从本目录开始。先激活已有研究环境，并选择 Python：

```bash
conda activate bioinfo
export PAPER_PYTHON="$(command -v python)"
```

原始数据和原实验目录保留原位；新结果写入各任务的 `outputs/`。
疾病迁移与纵向分析复用原目录中已有的准备数据和划分。
新增任务提交后依次完成准备、运行与汇总。

## 疾病分类：PRIME

从 `data/evaluation/PRIME_multilabel/` 的菌群丰度与疾病标签出发，
得到每个样本的疾病概率、OOF 预测和分类指标。单标签使用已有单标签准备输入。

```bash
cd tasks/disease_classification
mkdir -p logs
for seed in 42 43 44; do
  PAPER_SEED=$seed PAPER_LABEL_MODE=multilabel sbatch submit.slurm
done
```

单标签将 `multilabel` 改为 `single`。三个种子完成后汇总：

```bash
sbatch --output=logs/summary_%j.out --error=logs/summary_%j.err \
  --wrap='"$PAPER_PYTHON" ../../run.py summarize --task . --label-mode multilabel'
```

结果在 `outputs/models/` 和 `outputs/tables/`。
多标签预测完成后，运行 `PAPER_SEED=42 sbatch submit.slurm --mode burden`，
得到不同疾病负担下的精确率、召回率和 F1，写入 `outputs/burden/`。

## 疾病迁移：ASD 队列与 PRIME

默认从 ASD 队列 PRJEB27306 训练，迁移到 PRJEB42687，
得到目标队列的 ASD 概率、AUROC 和平衡准确率。数据位于 `data/evaluation/ASD_cohorts/`。
跨疾病示例复用 PRIME 的已有划分，默认 SIBO → IBS。

```bash
cd tasks/disease_transfer
mkdir -p logs
sbatch submit.slurm --mode cohort --seed 42
sbatch submit.slurm --mode disease --seed 42
```

## 代谢物预测：PRISM

从 `data/evaluation/PRISM_NLIBD/` 的 `microbiome_PRISM.csv`、
`metabolome_PRISM.csv` 和注释表出发，得到代谢物预测值与回归误差。
拟合后可继续计算菌群表示与代谢物的距离相关关联。

```bash
cd tasks/metabolite_prediction
mkdir -p logs
sbatch submit.slurm --mode regression --seed 42
# 前一个任务完成后：
sbatch submit.slurm --mode associations --seed 42
```

## 群落重建：Gut15 BHI

从 `data/evaluation/Gut15/PRJEB72096/` 的群落成员组合、丰度和菌株分类表出发，
预测组成及 Bray–Curtis 误差；拟合后通过成员移除得到互作响应表。

```bash
cd tasks/community_reconstruction
mkdir -p logs
sbatch submit.slurm --mode composition --seed 42
# 前一个任务完成后：
sbatch submit.slurm --mode interactions --seed 42
```

## 纵向分析：COCOA

从 `data/evaluation/COCOA/PRJEB41351/` 的纵向菌群和受试者信息出发，
复用已有准备输入、受试者划分与 GMT 参考状态，得到年龄/表型预测、GMT 状态预测或相邻访视转移表。

```bash
cd tasks/temporal_dynamics
mkdir -p logs
sbatch submit.slurm --mode development --seed 42
sbatch submit.slurm --mode stage --seed 42
sbatch submit.slurm --mode transition --seed 42
```

## FMT 重建：GutBugs

从 `data/evaluation/GutBugs/` 的 `gutbugs_metaphlan_table.tsv` 和
`gutbugs_sampledata.tsv` 出发，匹配受体与供体，预测随访菌群组成。
拟合后可提取 MVM 移除响应网络与 K/C 注意力分解。

```bash
cd tasks/fmt_reassembly
mkdir -p logs
sbatch submit.slurm --mode prediction --seed 42
# 前一个任务完成后，分别运行：
sbatch submit.slurm --mode network --seed 42
sbatch submit.slurm --mode attention --seed 42
```

## 表征分析：以 COCOA 为例

从已有 COCOA 丰度表出发，输出样本嵌入、PCA 坐标、门控权重；
也可提取上下文 token 表示、逐 token 遮盖重建，以及丰度扰动下的表示稳定性。

```bash
cd tasks/representation
mkdir -p logs
sbatch submit.slurm --mode embedding --seed 42
sbatch submit.slurm --mode context --seed 42
sbatch submit.slurm --mode reconstruction --seed 42
sbatch submit.slurm --mode robustness --seed 42
```

## Keystoneness：T2D 进展队列

从 `data/evaluation/T2D_progression/PRJNA541332/` 的丰度、五分类标签和临床信息出发，
输出样本/分类群 K/C 评分、属级表型方向及三分支分解。

```bash
cd tasks/keystoneness
mkdir -p logs
sbatch submit.slurm
# 评分完成后，计算与葡萄糖 AUC 的关联和各表型的检出率：
sbatch submit.slurm --mode clinical
```

## 查看结果与绘图

新增六个任务的结果位于 `outputs/模式/seed_42/`：
`predictions.tsv` 是预测，`metrics.tsv` 是指标；关联、网络、嵌入等另存为对应名称的表。
在该任务目录绘制本次结果，例如：

```bash
conda run -n qiime Rscript plot.R regression 42
```

将 `regression` 换为当前任务模式，生成同一结果目录下的 `results.pdf`。
原疾病分类与 Keystoneness 的 `Rscript plot.R` 重绘冻结底表，目前仍需补齐 `svglite`。
新增任务的训练参数按需通过 `--epochs`、`--batch-size`、`--learning-rate`、`--device` 调整；
更换数据或队列时使用 `--config` 指定对应任务的 JSON。

## 模拟数据检查

```bash
cd validation
mkdir -p logs
sbatch remaining_submit.slurm
```

验证报告在 `manifests/remaining_runtime_checks.json`；模拟数据、模型和结果自动清理。
此检查使用小型随机模型与现有冻结先验，未运行真实队列训练。
