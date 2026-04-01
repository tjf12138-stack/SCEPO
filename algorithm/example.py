"""
SCEPO使用示例：演示PRM+ORM组合模式
"""

import torch
import numpy as np
from advantage_estimator import compute_step_level_grpo_advantage


def example_scepo():
    """SCEPO: PRM+ORM组合模式示例"""
    print("SCEPO示例：PRM+ORM组合模式")
    print("-" * 40)

    batch_size = 4
    seq_length = 512
    index = np.array([0, 0, 1, 1])

    # PRM: 每轮的过程奖励
    prm_scores = [
        [0.8, 0.7, 0.9],  # 样本0: 过程良好
        [0.4, 0.5, 0.6],  # 样本1: 过程一般
        [0.9, 0.8, 0.9],  # 样本2: 过程优秀
        [0.5, 0.5, 0.5],  # 样本3: 过程平平
    ]

    # ORM: 轨迹级结果奖励
    orm_scores = [1.0, 0.3, 1.0, 0.5]

    # 每轮结束的token位置
    turn_end_indices = np.array([
        [100, 250, 400],
        [100, 250, 400],
        [100, 250, 400],
        [100, 250, 400],
    ])

    token_level_rewards = torch.zeros(batch_size, seq_length)
    response_mask = torch.ones(batch_size, seq_length)

    # 计算SCEPO优势
    advantages, _ = compute_step_level_grpo_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
        prm_scores=prm_scores,
        orm_scores=orm_scores,
        turn_end_indices=turn_end_indices,
        prm_weight=0.5,
    )

    print("样本0 (高ORM, 好过程):")
    print(f"  PRM: {prm_scores[0]}, ORM: {orm_scores[0]}")
    print(f"  优势: [{advantages[0,100]:.3f}, {advantages[0,250]:.3f}, {advantages[0,400]:.3f}]")

    print("样本1 (低ORM, 差过程):")
    print(f"  PRM: {prm_scores[1]}, ORM: {orm_scores[1]}")
    print(f"  优势: [{advantages[1,100]:.3f}, {advantages[1,250]:.3f}, {advantages[1,400]:.3f}]")

    print("\n幅度门控效果:")
    print("  高ORM样本的过程信号影响更大（|Ao|大 → PRM权重大）")
    print("  低ORM样本的过程信号影响较小（|Ao|小 → PRM权重小）")
    print()


if __name__ == "__main__":
    example_scepo()
    print("✓ SCEPO示例运行完成")

