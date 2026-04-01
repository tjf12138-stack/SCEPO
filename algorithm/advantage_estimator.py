"""
SCEPO: Step Contribution Estimation Policy Optimization

This module implements SCEPO, a novel advantage estimation algorithm for multi-turn
reasoning tasks using PRM+ORM combination with magnitude gating.

Key Features:
- PRM (Process Reward Model) and ORM (Outcome Reward Model) combination
- Magnitude-based gating mechanism for adaptive weighting
- Fine-grained credit assignment at the step level

Reference:
    Paper: SCEPO: Enhancing Policy Optimization for Agentic Search via
           Graph-Guided Step Contribution Estimation (Under review)
    GitHub: https://github.com/[your-repo]

License: MIT
"""

from collections import defaultdict
from typing import Optional, Tuple, List, Union
import numpy as np
import torch


__version__ = "1.0.0"
__all__ = ["compute_step_level_grpo_advantage"]


def compute_step_level_grpo_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    prm_scores: List,
    orm_scores: Union[List, np.ndarray],
    turn_end_indices: np.ndarray,
    epsilon: float = 1e-6,
    norm_by_std: bool = True,
    prm_weight: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute SCEPO advantages using PRM+ORM combination.

    SCEPO Formula: A = Ao + prm_weight * |Ao| * Ap
    - Ao: trajectory-level ORM advantage (group normalization)
    - Ap: step-level PRM scores (trajectory normalization, clipped to [-1, 1])
    - |Ao|: magnitude-based gating (higher outcome quality → stronger process influence)

    Args:
        token_level_rewards: Shape (batch_size, response_length)
            Token-level rewards, typically with non-zero values at turn boundaries
        response_mask: Shape (batch_size, response_length)
            Binary mask indicating valid tokens (1) vs padding (0)
        index: Shape (batch_size,)
            Group ID for each sample (samples with same prompt share same index)
        prm_scores: List[List[float]]
            Process reward scores for each turn in each trajectory
            prm_scores[i] = [score_turn1, score_turn2, ...]
        orm_scores: List[float] or np.ndarray
            Outcome reward score (scalar) for each trajectory
        turn_end_indices: np.ndarray, Shape (batch_size, max_turns)
            Token indices where each turn ends. Use -1 for padding.
        epsilon: Small value for numerical stability (default: 1e-6)
        norm_by_std: If True, normalize by std (original GRPO style)
                    If False, only center (Dr.GRPO style) (default: True)
        prm_weight: Weight for PRM influence in combination (default: 0.5)

    Returns:
        advantages: Shape (batch_size, response_length)
            Computed advantages for policy optimization
        returns: Shape (batch_size, response_length)
            Same as advantages (for compatibility)

    Example:
        >>> advantages, returns = compute_step_level_grpo_advantage(
        ...     token_level_rewards=rewards,    # (32, 2048)
        ...     response_mask=mask,             # (32, 2048)
        ...     index=np.array([0,0,0,0,1,1,1,1,...]),  # 8 responses per prompt
        ...     prm_scores=[[0.8, 0.6, 0.9], [0.7, 0.5]],  # per-turn PRM
        ...     orm_scores=[1.0, 0.5],                      # trajectory ORM
        ...     turn_end_indices=np.array([[100, 250, 400], [150, 300, -1]]),
        ...     prm_weight=0.5
        ... )
    """

    bsz = token_level_rewards.shape[0]
    response_length = token_level_rewards.shape[1]

    with torch.no_grad():
        advantages = _compute_prm_orm_advantages(
            bsz=bsz,
            response_length=response_length,
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            prm_scores=prm_scores,
            orm_scores=orm_scores,
            turn_end_indices=turn_end_indices,
            epsilon=epsilon,
            norm_by_std=norm_by_std,
            prm_weight=prm_weight,
        )

    return advantages, advantages


def _compute_prm_orm_advantages(
    bsz: int,
    response_length: int,
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    prm_scores: List,
    orm_scores: Union[List, np.ndarray],
    turn_end_indices: np.ndarray,
    epsilon: float,
    norm_by_std: bool,
    prm_weight: float,
) -> torch.Tensor:
    """
    Compute advantages using PRM+ORM combination.

    Formula: A = Ao + prm_weight * |Ao| * Ap

    Where:
    - Ao: Trajectory-level ORM advantage (group-normalized)
    - Ap: Step-level PRM scores (trajectory-normalized, clipped to [-1, 1])
    - |Ao|: Magnitude-based gating (high ORM → stronger PRM influence)
    """

    # ========== Part 1: Compute Ao (trajectory-level ORM advantage) ==========
    trajectory_orm_scores = torch.zeros(bsz, device=token_level_rewards.device)
    for i in range(bsz):
        if isinstance(orm_scores[i], (int, float)):
            trajectory_orm_scores[i] = orm_scores[i]
        elif isinstance(orm_scores[i], list) and len(orm_scores[i]) > 0:
            trajectory_orm_scores[i] = orm_scores[i][0]
        else:
            trajectory_orm_scores[i] = 0.0

    # Group-level normalization for ORM
    id2orm_scores = defaultdict(list)
    for i in range(bsz):
        id2orm_scores[index[i]].append(trajectory_orm_scores[i].item())

    id2orm_mean = {}
    id2orm_std = {}
    for group_id in id2orm_scores:
        orm_list = id2orm_scores[group_id]
        if len(orm_list) == 1:
            id2orm_mean[group_id] = orm_list[0]
            id2orm_std[group_id] = 1.0
        else:
            id2orm_mean[group_id] = sum(orm_list) / len(orm_list)
            variance = sum((r - id2orm_mean[group_id]) ** 2 for r in orm_list) / len(orm_list)
            id2orm_std[group_id] = variance ** 0.5

    # Compute Ao for each sample
    Ao_trajectory = torch.zeros(bsz, device=token_level_rewards.device)
    for i in range(bsz):
        orm_score = trajectory_orm_scores[i].item()
        if norm_by_std:
            Ao_trajectory[i] = (orm_score - id2orm_mean[index[i]]) / (id2orm_std[index[i]] + epsilon)
        else:
            Ao_trajectory[i] = orm_score - id2orm_mean[index[i]]

    # ========== Part 2: Compute Ap (step-level PRM scores) ==========
    Ap_steps = torch.zeros_like(token_level_rewards)

    for i in range(bsz):
        if not isinstance(prm_scores[i], list) or len(prm_scores[i]) == 0:
            continue

        prm_list = prm_scores[i]
        turn_ends = turn_end_indices[i] if i < len(turn_end_indices) else []
        valid_turn_ends = [idx for idx in turn_ends if 0 <= idx < response_length]

        # Build full PRM list (use 0 for missing turns)
        num_turns = len(valid_turn_ends)
        full_prm_list = []
        for turn_idx in range(num_turns):
            if turn_idx < len(prm_list):
                full_prm_list.append(prm_list[turn_idx])
            else:
                full_prm_list.append(0.0)

        prm_tensor = torch.tensor(full_prm_list, device=token_level_rewards.device)

        # Normalize within trajectory
        if len(prm_tensor) > 1:
            prm_mean = prm_tensor.mean()
            prm_std = prm_tensor.std()
            if prm_std > epsilon:
                prm_normalized = (prm_tensor - prm_mean) / prm_std
            else:
                prm_normalized = torch.zeros_like(prm_tensor)
        else:
            prm_normalized = torch.zeros_like(prm_tensor)

        # Clip to [-1, 1] range
        prm_normalized = torch.clamp(prm_normalized, min=-1.0, max=1.0)

        # Assign to turn end positions
        for step_idx, turn_end_idx in enumerate(valid_turn_ends):
            Ap_steps[i, turn_end_idx] = prm_normalized[step_idx]

    # ========== Part 3: Combine Ao and Ap ==========
    advantages = torch.zeros_like(token_level_rewards)

    for i in range(bsz):
        turn_ends = turn_end_indices[i] if i < len(turn_end_indices) else []
        valid_turn_ends = [idx for idx in turn_ends if 0 <= idx < response_length]
        valid_turn_ends.sort()

        # Broadcast advantages step by step
        for step_idx, step_end_pos in enumerate(valid_turn_ends):
            step_start_pos = valid_turn_ends[step_idx - 1] + 1 if step_idx > 0 else 0

            Ap_for_step = Ap_steps[i, step_end_pos]
            Ao_for_traj = Ao_trajectory[i]

            # Weighted combination with magnitude gating
            combined_adv = Ao_for_traj + prm_weight * abs(Ao_for_traj) * Ap_for_step

            # Broadcast to all tokens in this step
            for t in range(step_start_pos, step_end_pos + 1):
                if response_mask[i, t] > 0:
                    advantages[i, t] = combined_adv

    return advantages


# Utility functions for integration
def format_step_rewards_from_turns(
    turn_rewards: List[List[float]],
    turn_end_indices: np.ndarray,
    batch_size: int,
    seq_length: int,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Convert per-turn rewards to token-level reward tensor.

    Args:
        turn_rewards: List of reward lists, one per sample
        turn_end_indices: Token indices where each turn ends
        batch_size: Batch size
        seq_length: Sequence length
        device: Target device

    Returns:
        token_level_rewards: Shape (batch_size, seq_length)
    """
    if device is None:
        device = torch.device('cpu')

    token_level_rewards = torch.zeros(batch_size, seq_length, device=device)

    for i in range(batch_size):
        if i >= len(turn_rewards) or not turn_rewards[i]:
            continue

        turn_ends = turn_end_indices[i]
        for turn_idx, reward in enumerate(turn_rewards[i]):
            if turn_idx < len(turn_ends) and 0 <= turn_ends[turn_idx] < seq_length:
                token_level_rewards[i, turn_ends[turn_idx]] = reward

    return token_level_rewards
