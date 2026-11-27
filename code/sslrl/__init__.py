"""
SSL-RL: Self-Supervised Learning for Reinforcement Learning

A unified framework for self-supervised learning algorithms in reinforcement learning.
"""

__version__ = "0.1.0"
__author__ = "SSL-RL Team"

# Load Gym only when a caller requests an environment wrapper.
__all__ = [
    "AtariWrapper", "ClipRewardWrapper", "DMCWrapper", "EpisodicLifeWrapper",
    "FireResetWrapper", "FrameStackWrapper", "MaxAndSkipWrapper",
    "NoopResetWrapper", "NormalizeObservationWrapper", "ScaleRewardWrapper",
    "WarpFrameWrapper", "make_env",
]


def __getattr__(name):
    if name in __all__:
        from sslrl import environments

        return getattr(environments, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
