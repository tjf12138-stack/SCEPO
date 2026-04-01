# SCEPO

**S**tep **C**ontribution **E**stimation **P**olicy **O**ptimization

本仓库开源了SCEPO论文中的数据合成流程和关键算法改动。

## 项目结构

```
SCEPO/
├── data_synthesis/     # GraphQA - 多跳推理问答数据合成
└── algorithm/          # SCEPO - 步骤级贡献估计策略优化算法
```

## 1. Data Synthesis (数据合成)

**目录**: `data_synthesis/`

基于知识图谱的多跳推理问答对生成系统（GraphQA），用于生成高质量的训练数据。

### 核心功能
- 知识图谱构建与路径采样
- 4规则路径验证系统
- 5阶段异步处理流程
- 智能文本模糊化与复杂化

### 快速开始

```bash
cd data_synthesis

# 安装依赖
pip install -r requirements.txt

# 运行示例
python examples/run_example.py

# 运行完整流程
python -m graphqa.main --data data.json --entities "Entity1,Entity2" --output results.json
```

详细说明请查看 `data_synthesis/README.md`

## 2. Algorithm (算法改进)

**目录**: `algorithm/`

SCEPO - 步骤级贡献估计策略优化算法，采用PRM+ORM组合模式，提供最精细的信用分配。

### 核心改进
- **PRM+ORM组合**: 结合过程奖励模型(PRM)和结果奖励模型(ORM)
- **幅度门控机制**: 通过|Ao|实现自适应权重，结果质量控制过程信号影响力
- **步骤级信用分配**: 不同推理步骤获得不同的优势值
- **双重监督**: 结果与过程的双重监督信号

### 快速开始

```bash
cd algorithm

# 查看示例代码
python example.py
```

详细说明请查看 `algorithm/README.md`

## 使用说明

1. **数据合成**: 使用 `data_synthesis/` 生成高质量的多跳推理问答数据
2. **算法集成**: 将 `algorithm/` 中的SCEPO优势估计算法集成到您的强化学习框架中

## 环境要求

- Python 3.8+
- PyTorch (用于算法部分)
- NetworkX (用于数据合成)
- 其他依赖见各子目录的 requirements.txt

## License

Apache License 2.0 - 详见各子目录的 LICENSE 文件

## 项目组成

### Data Synthesis
- **知识图谱**: NetworkX MultiDiGraph
- **路径验证**: 4规则异步验证
- **QA生成**: 5阶段流水线
- **模糊化**: 文本复杂化处理

### Algorithm
- **PRM+ORM组合**: 过程奖励与结果奖励融合
- **幅度门控**: 自适应权重机制
- **信用分配**: 步骤级精细分配
- **双重监督**: 结果与过程双信号

## 引用

如果您使用了本项目，请引用：

```bibtex
@article{scepo2025,
  title={SCEPO: Enhancing Policy Optimization for Agentic Search via Graph-Guided Step Contribution Estimation},
  author={Your Name},
  year={2025},
  note={Under review}
}
```
