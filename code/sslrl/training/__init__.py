"""Training entry points for SSL-RL algorithms.

Imports are kept lazy to avoid optional dependencies (e.g., Atari) being
required when running only DMC pipelines.
"""

def train_rainbow(*args, **kwargs):
    from .rainbow import train as _train
    return _train(*args, **kwargs)


def train_drq(*args, **kwargs):
    from .drq import train as _train
    return _train(*args, **kwargs)


def train_bbf(*args, **kwargs):
    from .bbf import train as _train
    return _train(*args, **kwargs)


def train_sac(*args, **kwargs):
    try:
        from .sac import train as _train
    except ModuleNotFoundError as exc:  # pragma: no cover - optional
        raise ModuleNotFoundError(
            "SAC pipelines (curl / rad) require dmcontrol, cv2, and rlpyt to be installed."
        ) from exc
    return _train(*args, **kwargs)


def train_spr(*args, **kwargs):
    try:
        from .spr import train as _train
    except ModuleNotFoundError as exc:  # pragma: no cover - optional
        raise ModuleNotFoundError(
            "SPR pipeline requires rlpyt and Atari dependencies to be installed."
        ) from exc
    return _train(*args, **kwargs)


def train_atc(*args, **kwargs):
    try:
        from .atc import train as _train
    except ModuleNotFoundError as exc:  # pragma: no cover - optional
        raise ModuleNotFoundError(
            "ATC pipeline requires rlpyt UL dependencies to be installed."
        ) from exc
    return _train(*args, **kwargs)


__all__ = ["train_rainbow", "train_drq", "train_bbf", "train_sac", "train_spr", "train_atc"]
