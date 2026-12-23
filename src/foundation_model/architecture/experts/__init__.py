"""Optional sparse mixture-of-experts components."""

from __future__ import annotations

from foundation_model.architecture.experts.load_balancing import (
    AuxLossFreeBalancer,
    expert_utilization,
    load_balancing_loss,
    router_z_loss,
    tokens_per_expert,
)
from foundation_model.architecture.experts.moe import MoEAuxOutput, MoEFeedForward
from foundation_model.architecture.experts.router import RouterOutput, TopKRouter

__all__ = [
    "AuxLossFreeBalancer",
    "MoEAuxOutput",
    "MoEFeedForward",
    "RouterOutput",
    "TopKRouter",
    "expert_utilization",
    "load_balancing_loss",
    "router_z_loss",
    "tokens_per_expert",
]
