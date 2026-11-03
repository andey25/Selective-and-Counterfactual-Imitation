"""Environment and expert checks: probe report, debug GIFs, Gates G1, G2(a), G2(b) and G3.

Usage: python scripts/check_env.py [config overrides] [--gates g1,g2a,g2b,g3] [--no-gifs]
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from scs.config import Config, load_config
from scs.data import generate_dataset
from scs.envs import FrictionPush2D
from scs.envs.render import render_frame, save_gif
from scs.experts import EpisodeResult, expert_act, run_expert_episode

GATE_SEED_BASE = 1_000_000  # gate episodes use seeds GATE_SEED_BASE + i, disjoint from data seeds
GATE_DATA_SEED = 999  # run seed of the small G2(b) dataset (data runs use seeds 0..4)
N_GATE_EPISODES = 200
G2B_EPISODES, G2B_PAIR_FRAC = 200, 0.5
G2B_MIN_KEPT, G2B_MIN_DELTA = 0.10, 20.0
G3_N = {"train": 8000, "val": 2000, "test": 4000}  # probes, half mu_low / half mu_high
G3_NOISELESS_MIN, G3_NOISY_RANGE, G3_MAX_MLP_GAIN = 0.99, (0.80, 0.95), 0.02
G1_MIN_SUCCESS = {
    "mu_xlow": 0.95,
    "mu_low": 0.98,
    "mu_mid": 0.98,
    "mu_high": 0.98,
    "mu_xhigh": 0.95,
    "mu_lowmid": 0.98,
    "mu_midhigh": 0.98,
}
G1_MAX_MEDIAN_ERR = 5.0
G2A_MAX_SUCCESS = 0.20


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def summarize(results: list[EpisodeResult]) -> dict[str, float]:
    err = np.array([r.final_err for r in results])
    signed = np.array([r.signed_err for r in results])
    return {
        "success": float(np.mean([r.success for r in results])),
        "median_err": float(np.median(err)),
        "p90_err": float(np.percentile(err, 90)),
        "median_signed": float(np.median(signed)),
        "truncation": float(np.mean([r.truncated for r in results])),
        "mean_steps": float(np.mean([r.steps for r in results])),
    }


def run_level(
    cfg: Config, env: FrictionPush2D, mu_name: str, assumed_mu: float | None = None
) -> dict[str, float]:
    results = [
        run_expert_episode(env, GATE_SEED_BASE + i, mu_name, "red", cfg.expert, assumed_mu)
        for i in range(N_GATE_EPISODES)
    ]
    return summarize(results)


def probe_report(cfg: Config, env: FrictionPush2D) -> None:
    print("== Probe (true probe_context, seeds 0..49) ==")
    print(f"{'level':9s} {'mu':>5s} {'push-end px':>12s} {'post-probe slide px':>20s}")
    p_end = cfg.env.probe_push_steps - 1
    for mu_name, mu in cfg.env.mu_levels.items():
        ends, slides = [], []
        for seed in range(50):
            env.reset(seed=seed, options={"mu": mu_name, "color": "red"})
            p = env.episode.probe_true
            ends.append(p[p_end])
            slides.append(p[-1] - p[p_end])
        print(f"{mu_name:9s} {mu:5.2f} {np.mean(ends):12.2f} {np.mean(slides):20.2f}")


def gate_g1(cfg: Config, env: FrictionPush2D) -> bool:
    print(f"\n== G1: expert at every friction level ({N_GATE_EPISODES} episodes each) ==")
    print(
        f"{'level':9s} {'success':>8s} {'need':>5s} {'med err':>8s} {'p90 err':>8s} "
        f"{'med signed':>11s} {'truncated':>10s} {'steps':>6s}"
    )
    all_ok = True
    for mu_name in cfg.env.mu_levels:
        s = run_level(cfg, env, mu_name)
        need = G1_MIN_SUCCESS[mu_name]
        ok = s["success"] >= need and s["median_err"] < G1_MAX_MEDIAN_ERR
        all_ok &= ok
        print(
            f"{mu_name:9s} {s['success']:8.1%} {need:5.0%} {s['median_err']:8.2f} "
            f"{s['p90_err']:8.2f} {s['median_signed']:+11.2f} {s['truncation']:10.1%} "
            f"{s['mean_steps']:6.1f}  {verdict(ok)}"
        )
    print(f"G1 {verdict(all_ok)}")
    return all_ok


def gate_g2a(cfg: Config, env: FrictionPush2D) -> bool:
    print(f"\n== G2(a): mismatched expert ({N_GATE_EPISODES} episodes each) ==")
    all_ok = True
    for true_mu, assumed in (("mu_high", "mu_low"), ("mu_low", "mu_high")):
        s = run_level(cfg, env, true_mu, assumed_mu=cfg.env.mu_levels[assumed])
        ok = s["success"] <= G2A_MAX_SUCCESS
        all_ok &= ok
        print(
            f"assumes {assumed:8s} on {true_mu:8s}: success {s['success']:6.1%} "
            f"(need <= {G2A_MAX_SUCCESS:.0%}), median signed {s['median_signed']:+7.1f}px, "
            f"truncated {s['truncation']:.1%}  {verdict(ok)}"
        )
    print(f"G2(a) {verdict(all_ok)}")
    return all_ok


def gate_g2b(cfg: Config) -> bool:
    print(
        f"\n== G2(b): state-matched physics pairs (C1, {G2B_EPISODES} episodes, "
        f"pair_frac {G2B_PAIR_FRAC}) =="
    )
    gcfg = load_config(
        [
            "condition=c1",
            f"seed={GATE_DATA_SEED}",
            f"data.n_base_episodes={G2B_EPISODES}",
            f"data.pair_frac={G2B_PAIR_FRAC}",
        ]
    )
    gcfg = replace(gcfg, env=cfg.env, expert=cfg.expert)
    m = generate_dataset(gcfg).meta
    kept, delta = m["physics_pairs_kept"], m["mean_first_action_delta_px"]
    for origin in ("mu_low", "mu_high", "total"):
        k = kept[origin]
        d = delta["all" if origin == "total" else origin]
        d_str = f"{d:6.1f}" if d is not None else "   n/a"
        print(
            f"from {origin:8s} trajectories: kept {k['kept']:5d} / {k['relabeled']:5d} "
            f"= {k['frac']:6.1%}, mean |da*| {d_str} px"
        )
    tot = kept["total"]["frac"]
    ok = tot >= G2B_MIN_KEPT and (delta["all"] or 0.0) >= G2B_MIN_DELTA
    print(
        f"G2(b) {verdict(ok)} (need kept >= {G2B_MIN_KEPT:.0%} overall, "
        f"mean |da*| >= {G2B_MIN_DELTA:.0f} px)"
    )
    return ok


def _probe_task(args: tuple[Config, int, str]) -> tuple[np.ndarray, np.ndarray]:
    cfg, seed, mu_name = args
    env = FrictionPush2D(cfg.env)
    env.reset(seed=seed, options={"mu": mu_name, "color": "red"})
    return env.episode.probe_true, env.probe_obs


def probe_dataset(cfg: Config) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Probes from env resets: split -> (true [N, L], observed [N, L], label 1 = mu_high)."""
    out, seed = {}, GATE_SEED_BASE + 100_000
    with Pool() as pool:
        for split, n in G3_N.items():
            tasks = [(cfg, seed + i, ("mu_low", "mu_high")[i % 2]) for i in range(n)]
            res = pool.map(_probe_task, tasks, chunksize=64)
            out[split] = (
                np.stack([r[0] for r in res]),
                np.stack([r[1] for r in res]),
                np.arange(n) % 2,
            )
            seed += n
    return out


def fit_classifier(data: dict, kind: str, device: str) -> float:
    """Train LR or a 2x256 MLP; pick the checkpoint by val accuracy; return test accuracy."""
    import torch
    from torch import nn

    torch.manual_seed(0)
    x = {s: torch.as_tensor(d[0], dtype=torch.float32, device=device) for s, d in data.items()}
    y = {s: torch.as_tensor(d[1], dtype=torch.float32, device=device) for s, d in data.items()}
    mean, std = x["train"].mean(0), x["train"].std(0).clamp_min(1e-6)
    x = {s: (v - mean) / std for s, v in x.items()}
    dim = x["train"].shape[1]
    if kind == "lr":
        model = nn.Linear(dim, 1)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    else:
        model = nn.Sequential(
            nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.to(device)

    def acc(split: str) -> float:
        with torch.no_grad():
            return float(((model(x[split]).squeeze(-1) > 0) == (y[split] > 0.5)).float().mean())

    gen = torch.Generator(device=device).manual_seed(0)
    best_val, best_test = -1.0, 0.0
    n = len(y["train"])
    for step in range(4000):
        idx = torch.randint(n, (512,), device=device, generator=gen)
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(x["train"][idx]).squeeze(-1), y["train"][idx]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 49:
            val = acc("val")
            if val > best_val:
                best_val, best_test = val, acc("test")
    return best_test


def gate_g3(cfg: Config) -> bool:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n== G3: probe_context leak check (mu_low vs mu_high, device {device}) ==")
    probes = probe_dataset(cfg)
    delta = probes["train"][0][1] - probes["train"][0][0]  # true probes of seeds 0 (low), 1 (high)
    sigma = cfg.env.sigma_read
    bayes = 0.5 * (1 + math.erf(np.linalg.norm(delta) / (2 * sigma) / math.sqrt(2))) if sigma else 1
    print(
        f"sigma_read {sigma:g} px, ||probe_low - probe_high|| {np.linalg.norm(delta):.1f} px, "
        f"Bayes accuracy {bayes:.1%}"
    )
    accs = {}
    for name, col in (("noise-free", 0), ("observed", 1)):
        data = {s: (v[col], v[2]) for s, v in probes.items()}
        accs[name] = {kind: fit_classifier(data, kind, device) for kind in ("lr", "mlp")}
        print(f"{name:10s}: LR {accs[name]['lr']:6.1%}  MLP {accs[name]['mlp']:6.1%}")
    clean, noisy = accs["noise-free"], accs["observed"]
    ok_clean = min(clean.values()) >= G3_NOISELESS_MIN
    lo, hi = G3_NOISY_RANGE
    ok_range = lo <= noisy["lr"] <= hi
    ok_mlp = noisy["mlp"] - noisy["lr"] <= G3_MAX_MLP_GAIN
    print(
        f"noise-free >= {G3_NOISELESS_MIN:.0%}: {verdict(ok_clean)}; "
        f"observed LR in [{lo:.0%}, {hi:.0%}]: {verdict(ok_range)}; "
        f"MLP - LR = {100 * (noisy['mlp'] - noisy['lr']):+.1f} pts "
        f"(<= {100 * G3_MAX_MLP_GAIN:.0f}): {verdict(ok_mlp)}"
    )
    ok = ok_clean and ok_range and ok_mlp
    print(f"G3 {verdict(ok)}")
    return ok


def episode_gif(
    env: FrictionPush2D,
    mu_name: str,
    seed: int,
    policy: Callable[[FrictionPush2D], np.ndarray],
    path: Path,
) -> None:
    env.reset(seed=seed, options={"mu": mu_name, "color": "red"})
    cfg, ep = env.cfg, env.episode
    frames = []
    for k, bodies in enumerate(ep.probe_trace):
        phase = "probe push" if k < cfg.probe_push_steps else "probe coast"
        text = f"{mu_name} (mu={env.mu})\n{phase} {k + 1}/{cfg.probe_len}"
        frames.append(render_frame(cfg, bodies, env.color_rgb, text=text))
    done = False
    while not done:
        target = policy(env)
        _, _, terminated, truncated, info = env.step(target)
        done = terminated or truncated
        s = env.get_state()
        text = (
            f"{mu_name} (mu={env.mu})\ncontrol t={s.t} released={int(s.released)}\n"
            f"dist={info['dist']:.1f}px"
        )
        frames.append(render_frame(cfg, s.bodies, env.color_rgb, target=target, text=text))
    frames.extend([frames[-1]] * 20)
    save_gif(frames, path, fps=env.metadata["render_fps"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--gates", default="g1,g2a,g2b,g3")
    parser.add_argument("--no-gifs", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.overrides)
    gates = args.gates.split(",")
    env = FrictionPush2D(cfg.env)
    probe_report(cfg, env)

    results = {}
    if "g1" in gates:
        results["G1"] = gate_g1(cfg, env)
    if "g2a" in gates:
        results["G2(a)"] = gate_g2a(cfg, env)
    if "g2b" in gates:
        results["G2(b)"] = gate_g2b(cfg)
    if "g3" in gates:
        results["G3"] = gate_g3(cfg)

    if not args.no_gifs:
        out_dir = cfg.abs_path(cfg.output_dir) / "debug"
        for mu_name in cfg.env.mu_levels:
            episode_gif(
                env,
                mu_name,
                seed=GATE_SEED_BASE,
                policy=lambda e: expert_act(e.get_state(), e.mu, e.cfg, cfg.expert),
                path=out_dir / f"expert_episode_{mu_name}.gif",
            )
        print(f"\nexpert GIFs: {out_dir}/expert_episode_<mu>.gif")
    print("\nSUMMARY  " + "  ".join(f"{k} {verdict(v)}" for k, v in results.items()))


if __name__ == "__main__":
    main()
