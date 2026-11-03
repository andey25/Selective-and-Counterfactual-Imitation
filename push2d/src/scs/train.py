"""Train one (condition, method, seed) run (SPEC Section 6.3).

Usage: python -m scs.train condition=c0 method=bc seed=0 [train.steps=1000] [--eval]
Writes outputs/runs/<dataset>/<method>[_<input_mode>]/seed<k>/{config.yaml, log.csv, model.pt}.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import torch

from scs.config import Config, load_config, save_config, to_plain
from scs.data.dataset import BatchStream, TrainData, load_train_data
from scs.methods.losses import bc_loss, inv_loss, resp_loss
from scs.methods.registry import MethodSpec, method_spec
from scs.models.policy import Policy, input_dim, policy_input
from scs.utils.io import dataset_dir
from scs.utils.seeding import derive_seed

log = logging.getLogger("scs.train")
LOSS_TERMS = ("total", "bc", "inv", "resp", "inv_phys")


def run_dir(cfg: Config) -> Path:
    method = cfg.method.name
    if cfg.train.input_mode != "full":
        method += f"_{cfg.train.input_mode}"
    ds = dataset_dir(cfg)
    return cfg.abs_path(cfg.output_dir) / "runs" / ds.parent.name / method / f"seed{cfg.seed}"


def build_policy(cfg: Config) -> Policy:
    """Policy with weights initialized from the run seed's "init" stream."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(cfg.seed, "init"))
        return Policy(input_dim(cfg.env, cfg.train.input_mode), cfg.data.chunk_len, cfg.train)


class Batches:
    """One BC batch per step, plus nuisance/physics pair batches when the method uses them."""

    def __init__(self, cfg: Config, data: TrainData, spec: MethodSpec, device: torch.device):
        t = cfg.train
        self.bc = BatchStream(cfg.seed, "bc", len(data.pool), t.batch_size, device)
        self.nuisance = self.physics = None
        if spec.uses_nuisance_pairs and data.nuisance is not None:
            self.nuisance = BatchStream(
                cfg.seed, "nuisance", len(data.nuisance), t.pair_batch_size, device
            )
        if spec.uses_physics_pairs and data.physics is not None:
            self.physics = BatchStream(
                cfg.seed, "physics", len(data.physics), t.pair_batch_size, device
            )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        return (
            self.bc(),
            self.nuisance() if self.nuisance else None,
            self.physics() if self.physics else None,
        )


def effective_spec(spec: MethodSpec, data: TrainData) -> MethodSpec:
    """Turn off pair terms that have no pairs to act on, with a warning (SPEC Section 1.4)."""
    lam_inv, lam_resp, inv_phys = spec.lambda_inv, spec.lambda_resp, spec.inv_on_physics
    if spec.lambda_inv > 0 and data.nuisance is None:
        warnings.warn(f"{spec.name}: no nuisance pairs, skipping L_inv", stacklevel=2)
        lam_inv = 0.0
    if data.physics is None:
        if spec.lambda_resp > 0:
            warnings.warn(f"{spec.name}: no physics pairs (C0?), skipping L_resp", stacklevel=2)
            lam_resp = 0.0
        if spec.inv_on_physics and spec.lambda_inv > 0:
            warnings.warn(
                f"{spec.name}: no physics pairs, skipping the physics invariance term", stacklevel=2
            )
            inv_phys = False
    return MethodSpec(spec.name, spec.use_twin_samples, lam_inv, lam_resp, inv_phys, spec.pair_bc)


def compute_losses(
    model: Policy,
    data: TrainData,
    spec: MethodSpec,
    cfg: Config,
    idx_bc: torch.Tensor,
    idx_nuis: torch.Tensor | None,
    idx_phys: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """All loss terms for one step; ``spec`` must already be the effective spec."""
    mode, env = cfg.train.input_mode, cfg.env
    b = data.pool.take(idx_bc)
    _, pred = model(policy_input(b["obs"], b["mu"], mode, env))
    mask = b["mask"] if cfg.train.use_chunk_mask else None
    zero = pred.new_zeros(())
    out = {"bc": bc_loss(pred, b["act"], mask), "inv": zero, "resp": zero, "inv_phys": zero}

    if spec.lambda_inv > 0 and idx_nuis is not None:
        n = data.nuisance.take(idx_nuis)
        f0, _ = model(policy_input(n["obs0"], n["mu"], mode, env))
        fn, _ = model(policy_input(n["obsn"], n["mu"], mode, env))
        out["inv"] = inv_loss(f0, fn)
    if (spec.lambda_resp > 0 or spec.inv_on_physics) and idx_phys is not None:
        p = data.physics.take(idx_phys)
        f0, pred0 = model(policy_input(p["obs0"], p["mu0"], mode, env))
        fp, predp = model(policy_input(p["obsp"], p["mup"], mode, env))
        if spec.lambda_resp > 0 and spec.pair_bc:
            out["resp"] = 0.5 * (bc_loss(pred0, p["act0"]) + bc_loss(predp, p["actp"]))
        elif spec.lambda_resp > 0:
            out["resp"] = resp_loss(pred0, predp, p["act0"], p["actp"])
        if spec.inv_on_physics:
            out["inv_phys"] = inv_loss(f0, fp)
    out["total"] = (
        out["bc"]
        + spec.lambda_inv * (out["inv"] + out["inv_phys"])
        + spec.lambda_resp * out["resp"]
    )
    return out


def lr_factor(cfg: Config) -> Callable[[int], float]:
    """Linear warmup over ``warmup_steps``, then cosine (or constant) to the end."""
    t = cfg.train
    if t.schedule not in ("cosine", "constant"):
        raise ValueError(f"unknown train.schedule {t.schedule!r}")

    def factor(step: int) -> float:
        if step < t.warmup_steps:
            return (step + 1) / t.warmup_steps
        if t.schedule == "constant":
            return 1.0
        frac = (step - t.warmup_steps) / max(1, t.steps - t.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(frac, 1.0)))

    return factor


def train(cfg: Config) -> Path:
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    if cfg.train.temporal_ensemble:
        raise NotImplementedError("temporal_ensemble is not implemented yet")
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")

    spec = method_spec(cfg.method)
    data = load_train_data(dataset_dir(cfg), cfg, spec, device)
    eff = effective_spec(spec, data)
    model = build_policy(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(cfg))
    batches = Batches(cfg, data, eff, device)
    log.info(
        "run %s: pool %d, nuisance pairs %d, physics pairs %d, spec %s, device %s",
        out,
        len(data.pool),
        len(data.nuisance) if data.nuisance else 0,
        len(data.physics) if data.physics else 0,
        eff,
        device,
    )

    columns = (*LOSS_TERMS, "grad_norm")
    sums = torch.zeros(len(columns), device=device)
    t0 = time.time()
    with open(out / "log.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", "lr", *columns, "elapsed_s"])
        for step in range(1, cfg.train.steps + 1):
            losses = compute_losses(model, data, eff, cfg, *batches())
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
            sched.step()
            sums += torch.stack([*(losses[k].detach() for k in LOSS_TERMS), grad_norm.detach()])
            if step % cfg.train.log_every == 0 or step == cfg.train.steps:
                n = (
                    cfg.train.log_every
                    if step % cfg.train.log_every == 0
                    else step % cfg.train.log_every
                )
                means = (sums / n).tolist()
                sums.zero_()
                lr = sched.get_last_lr()[0]
                writer.writerow(
                    [step, f"{lr:.3e}", *(f"{v:.6f}" for v in means), f"{time.time() - t0:.1f}"]
                )
                if step % (cfg.train.log_every * 20) == 0 or step == cfg.train.steps:
                    fh.flush()
                    terms = " ".join(f"{k} {v:.4f}" for k, v in zip(columns, means, strict=True))
                    log.info(
                        "step %d/%d %s (%.0fs)", step, cfg.train.steps, terms, time.time() - t0
                    )

    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "norm": data.norm.to_dict(),
            "effective_spec": to_plain(eff),
            "config": to_plain(cfg),
        },
        out / "model.pt",
    )
    log.info("saved %s (%.0fs)", out / "model.pt", time.time() - t0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    parser.add_argument(
        "--eval",
        nargs="?",
        const="test",
        choices=["test", "val", "both"],
        help="evaluate after training (default phase: test)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.captureWarnings(True)
    out = train(load_config(args.overrides))
    if args.eval:
        from scs.data.splits import PHASES
        from scs.evaluate import evaluate_run

        for phase in PHASES if args.eval == "both" else (args.eval,):
            evaluate_run(out, phase=phase)


if __name__ == "__main__":
    main()
