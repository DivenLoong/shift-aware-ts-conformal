# Shift-Aware TS-Conformal

**面向非平稳多变量时间序列的自适应共形不确定性量化与分解残差建模**  
*Adaptive Conformal Uncertainty Quantification and Decomposed Residual Hybrid Forecasting for Non-Stationary Multivariate Time Series*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](#quick-start)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.6-orange.svg)](#quick-start)
[![Guard Tests](https://img.shields.io/badge/Leakage%20Guard%20Tests-41%20Passed-brightgreen.svg)](#verification--guard-tests)

---

## 项目简介

本项目围绕非平稳时间序列中的**分布漂移（Distribution Shift）**、**时变异方差（Heteroscedasticity）**与**多步预测延迟反馈（Delayed Feedback）**三大机器学习核心问题，实现了严格零未来泄漏的建模、不确定性量化与统计检验框架：

- **核心主线（自适应共形机制耦合 H-ACI）**：构建严格 $h$ 步延迟反馈引擎，系统实现并公平对比 11 类不确定性量化方法（`QuantileLGBM`、`SCP`、`Normalized-SCP`、`CQR`、`Adaptive-CQR`、`WeightedCP`、`ACI-Raw`、`ACI-Clipped`、`AgACI`、`SPCI`、`H-ACI`）及完整 $2^3$ 因子矩阵（因果局部尺度归一化 A × 指数遗忘滑动校准窗 B × 尺度无关在线专家聚合 C），支持 4 类可控合成分布偏移基准与真实跨领域数据集（UCI Beijing Multi-Site Air-Quality 12 站点、ETTh1）。
- **辅助主线（信息量对齐点预测与 DRH 残差混合）**：在三档显式信息集（`Info-1/2/3`）下实现 **DLinear (AAAI'23)**、**PatchTST (ICLR'23)**、**LightGBM**、**Ridge**、**SimpleBlend**、**Stacking** 与 **DRH（分解残差混合）**，并内置逐折完全独立的扩展时间窗 OOF 机制与 TreeSHAP 依赖归因。
- **统计严谨性**：内置间隙安全且满足 Bartlett 半正定性的 DM-HAC 检验、Holm-Bonferroni 多重比较校正、Moving Block Bootstrap，以及 41 项防未来泄漏与退化区间守卫单元测试。

---

## 仓库目录结构

```text
shift-aware-ts-conformal/
├── configs/                               # 实验配置文件 (beijing_air.yaml, etth1.yaml)
├── src/ts_conformal/
│   ├── data/
│   │   ├── download.py                    # UCI Beijing Air-Quality & ETTh1 自动下载与 SHA256 校验
│   │   ├── preprocessing.py               # 100% 因果特征工程、陈旧度掩码与三档信息集划分
│   │   ├── splits.py                      # 四阶段隔离切分 (Train / Val / Calib / Test) 与 t+h<T 边界约束
│   │   └── synthetic.py                   # 4 类可控合成分布偏移基准生成器 (S1-S4)
│   ├── analysis/
│   │   └── eda_stats.py                   # 平稳性 (ADF/KPSS)、STL 分解、异方差 (ARCH-LM/Levene) 与空间相关分析
│   ├── models/
│   │   ├── baselines.py                   # PersistenceNaive, 修复版 SeasonalNaive24, Ridge, LightGBM, QuantileLGBM
│   │   ├── dlinear.py                     # DLinear (AAAI'23) PyTorch 实现
│   │   ├── patchtst.py                    # PatchTST (ICLR'23, RevIN + Patching + Channel-Independence) 实现
│   │   └── drh.py                         # 逐折独立因果 OOF 引擎、DRH、Stacking 与 SimpleBlend
│   ├── conformal/
│   │   └── methods.py                     # 统一 h 步延迟反馈引擎、11 类共形方法与完整 2^3 因子矩阵
│   ├── eval/
│   │   └── metrics.py                     # MAE/RMSE/Winkler、间隙安全 Bartlett PSD DM-HAC、Holm 校正与块 Bootstrap
│   └── utils.py                           # 随机种子固定、配置哈希与可复现元数据工具
├── scripts/                               # 端到端核心实验运行入口
│   ├── 01_download_data.py                # 数据获取与 SHA256 指纹核验
│   ├── 02_eda.py                          # 双数据集深度统计诊断
│   ├── 04_run_synthetic.py                # 4 类合成分布偏移基准实验 (864 组)
│   ├── 05_run_point_experiments.py        # Beijing 主站点预测对照与 TreeSHAP 归因
│   ├── 06_run_conformal_experiments.py    # Beijing 主站 11 类共形基线、2^3 因子、敏感性与 DM-HAC 检验
│   └── 07_run_cross_site_and_etth1.py     # ETTh1 双协议 (E1 官方复现 + E2 共形) 与跨站点重复/迁移实验
├── tests/
│   └── test_leakage_and_metrics.py        # 41 项防泄漏、延迟反馈、退化区间与统计算式守卫测试
└── pyproject.toml
```

---

## 快速复现指南 (Quick Start)

### 1. 环境安装
```bash
pip install -e ".[dev]"
```

### 2. 防泄漏与统计算式守卫测试 (Verification & Guard Tests)
```bash
pytest -v tests/test_leakage_and_metrics.py
# 预期: 41 passed (含未来扰动不变性、t+h<seg_end 边界、逐折独立 OOF、h 步延迟反馈、Bartlett PSD DM-HAC)
```

### 3. 核心实验复现流程
```bash
# 1) 下载并 SHA256 核验 UCI Beijing Air-Quality (12 站) & ETTh1
python -u scripts/01_download_data.py

# 2) 双数据集深度统计诊断 (EDA)
python -u scripts/02_eda.py

# 3) 4 类可控合成分布偏移基准 (S1-S4, H=1,6,12,24)
python -u scripts/04_run_synthetic.py

# 4) Tier-1 Beijing 主站点预测对照 (Info-1/2/3, 3 种子) 与 TreeSHAP
python -u scripts/05_run_point_experiments.py

# 5) Tier-1 Beijing 主站 11 类共形对照、完整 2^3 因子实验、敏感性与 DM-HAC 检验
python -u scripts/06_run_conformal_experiments.py

# 6) ETTh1 双协议 (E1 官方 7 通道复现 + E2 单目标共形) 与跨站点重复验证/迁移
python -u scripts/07_run_cross_site_and_etth1.py
```

---

## 理论边界说明

- 经典无截断 `ACI-Raw` 的长程覆盖理论保证依赖于未截断更新的望远镜求和性质；引入截断 $\operatorname{clip}(\cdot)$、指数遗忘加权分位数、多专家聚合与多步延迟反馈后，该性质不再自动成立。
- 因此，代码库同时保留忠实无截断 `ACI-Raw` 与截断变体 `ACI-Clipped`，并显式统计截断触发率、无穷大区间率（`inf_interval_rate`）与空区间率（`empty_interval_rate`），以实证评估经验覆盖稳定性与区间效率的真实权衡。
