"""Installable plain continuous LAM policy plugin for LeRobot."""

try:
    import lerobot  # noqa: F401
except ImportError as exc:
    raise ImportError("lerobot must be installed before importing lerobot_policy_lam_plain.") from exc

from lerobot_policy_lam_plain.configuration_lam import LAMConfig
from lerobot_policy_lam_plain.modeling_lam import LAMPolicy
from lerobot_policy_lam_plain.processor_lam import make_lam_plain_pre_post_processors

__all__ = [
    "LAMConfig",
    "LAMPolicy",
    "make_lam_plain_pre_post_processors",
]
