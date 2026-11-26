"""Reward models for GRPO / RL — compatibility shim; see rewards/ subpackage."""

import warnings

from .rewards import (
    AgenticFormatRewardModel,
    AgenticQualityRewardModel,
    AgenticSelfCorrectionRewardModel,
    CountingRewardModel,
    DetectionAccuracyRewardModel,
    FormatRewardModel,
    MazeRewardModel,
    MixedAccuracyRewardModel,
    PathTracingRewardModel,
    QualityRewardModel,
    SpatialReasoningRewardModel,
    build_agentic_reward_models,
    build_reward_models,
)

warnings.warn(
    "florence_forge.training.reward_models is deprecated; "
    "import from florence_forge.training.rewards instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "FormatRewardModel",
    "QualityRewardModel",
    "DetectionAccuracyRewardModel",
    "CountingRewardModel",
    "SpatialReasoningRewardModel",
    "MazeRewardModel",
    "PathTracingRewardModel",
    "MixedAccuracyRewardModel",
    "build_reward_models",
    "AgenticFormatRewardModel",
    "AgenticQualityRewardModel",
    "AgenticSelfCorrectionRewardModel",
    "build_agentic_reward_models",
]
