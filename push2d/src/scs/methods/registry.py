"""Method name -> MethodSpec; the training loop reads all method behavior from here (6.2)."""

from __future__ import annotations

from dataclasses import dataclass

from scs.config import MethodConfig


@dataclass(frozen=True)
class MethodSpec:
    name: str
    use_twin_samples: bool  # include twin samples in the BC pool
    lambda_inv: float  # 0 = off
    lambda_resp: float  # 0 = off
    inv_on_physics: bool  # True only for inv_all
    pair_bc: bool = False  # lambda_resp weights BC on both sides of physics pairs, not L_resp

    @property
    def uses_nuisance_pairs(self) -> bool:
        return self.lambda_inv > 0

    @property
    def uses_physics_pairs(self) -> bool:
        return self.lambda_resp > 0 or (self.inv_on_physics and self.lambda_inv > 0)


# Structural flags (use_twin_samples, inv_on_physics, pair_bc); the lambdas come from
# configs/method/*.yaml. The *_pairw controls (SPEC 7.4) put scs's lambda_resp on a plain BC loss
# over the same physics-pair batches, so the pairs get scs's extra weight without the response
# structure: bc_cf_pairw vs. bc_cf, and inv_pairw vs. inv (the exact scs counterpart).
_STRUCTURE = {
    "bc": (False, False, False),
    "bc_cf": (True, False, False),
    "inv": (True, False, False),
    "scs": (True, False, False),
    "inv_all": (True, True, False),
    "bc_cf_pairw": (True, False, True),
    "inv_pairw": (True, False, True),
}


def method_spec(cfg: MethodConfig) -> MethodSpec:
    use_twins, inv_on_physics, pair_bc = _STRUCTURE[cfg.name]
    return MethodSpec(cfg.name, use_twins, cfg.lambda_inv, cfg.lambda_resp, inv_on_physics, pair_bc)
