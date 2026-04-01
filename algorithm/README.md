# SCEPO: Enhancing Policy Optimization for Agentic Search via Graph-Guided Step Contribution Estimation

核心算法改动，用于多轮推理任务的步骤级优势估计。

## 核心算法

### 传统 GRPO
```python
# 轨迹级归一化
scores = rewards.sum(dim=-1)  # 整条轨迹一个标量
advantages = (scores - group_mean) / group_std
```

### SCEPO (本算法)

SCEPO采用PRM+ORM组合模式，实现结果与过程的双重监督：

```python
# A = Ao + α·|Ao|·Ap
# Ao: 轨迹级ORM优势 (组内归一化)
# Ap: 步骤级PRM得分 (轨迹内归一化，clip到[-1,1])
# |Ao|: 幅度门控 (高ORM → 强PRM影响)

combined_advantage = Ao + 0.5 * abs(Ao) * Ap
```

**核心特点**：
- **双信号融合**: 结合轨迹级结果奖励(ORM)和步骤级过程奖励(PRM)
- **幅度门控**: 通过|Ao|实现自适应权重，结果质量越高，过程信号影响越大
- **细粒度信用分配**: 不同推理步骤获得不同的优势值

## 使用方法

```python
from advantage_estimator import compute_step_level_grpo_advantage

# SCEPO使用PRM+ORM模式
advantages, _ = compute_step_level_grpo_advantage(
    token_level_rewards=rewards,        # (batch, seq_len)
    response_mask=mask,                  # (batch, seq_len)
    index=group_ids,                     # (batch,)
    prm_scores=[[0.8, 0.6, 0.9], ...],  # 每个轨迹的每轮PRM得分
    orm_scores=[1.0, 0.5, ...],          # 每个轨迹的ORM得分
    turn_end_indices=turn_ends,          # (batch, max_turns)
    prm_weight=0.5,                      # PRM权重α
)
```

## 主要参数

- `prm_scores`: 每个轨迹的每轮PRM得分列表 (必需)
- `orm_scores`: 每个轨迹的ORM得分 (必需)
- `turn_end_indices`: 每轮结束的token位置，用-1填充 (必需)
- `prm_weight`: PRM影响权重，控制过程信号的强度 (默认0.5)
- `norm_by_std`: 是否除以标准差 (True=GRPO, False=Dr.GRPO)

## 与原始代码的对应

此代码提取自 `verl/trainer/ppo/core_algos.py` 的 `compute_grpo_outcome_advantage` 函数：
- Line 320-455: PRM+ORM组合模式 (SCEPO核心算法)
- Line 530-558: 原始轨迹级GRPO (对比基线)

## 集成到现有框架

### VERL
```python
@register_adv_est("scepo")
def scepo_wrapper(token_level_rewards, response_mask, index, config=None, **kwargs):
    return compute_step_level_grpo_advantage(
        token_level_rewards, response_mask, index,
        prm_scores=kwargs.get('prm_scores'),
        orm_scores=kwargs.get('orm_scores'),
        turn_end_indices=kwargs.get('turn_end_indices'),
    )
```

### 其他框架
只需调用核心函数，传入对应的rewards和mask即可。

## 引用

如果使用此算法，请引用：
```bibtex
@article{scepo2025,
  title={SCEPO: Enhancing Policy Optimization for Agentic Search via Graph-Guided Step Contribution Estimation},
  author={Your Name},
  year={2025},
  note={Under review}
}
```
