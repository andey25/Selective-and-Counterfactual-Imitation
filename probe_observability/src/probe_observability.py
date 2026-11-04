#!/usr/bin/env python3
"""Controlled probe-observability experiment for friction.

Data are generated from a standard 1-D point mass with Coulomb floor friction.
A fixed two-step push is followed by coasting.  A nearest-template classifier
predicts one of five friction levels from increasingly long displacement
histories.  The implementation deliberately depends only on NumPy and
ReportLab so every reported result can be regenerated quickly.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "probe_observability"
FIG_DIR = ROOT / "figures"


@dataclass(frozen=True)
class Config:
    friction_levels: tuple[float, ...] = (0.02, 0.10, 0.40, 1.00, 1.50)
    dt_seconds: float = 0.05
    gravity: float = 9.81
    commanded_acceleration: float = 20.0
    push_steps: int = 2
    maximum_steps: int = 20
    main_noise_m: float = 0.002
    actuator_gain_std: float = 0.04
    initial_position_half_range_m: float = 0.05
    train_per_class: int = 400
    test_per_class: int = 200
    seeds: tuple[int, ...] = tuple(range(10))
    probe_lengths: tuple[int, ...] = (0, 1, 2, 4, 6, 8, 12, 16, 20)
    noise_levels_m: tuple[float, ...] = (0.001, 0.002, 0.005, 0.010)
    probe_accelerations: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0)
    robustness_steps: int = 8


CFG = Config()
T_975_DF9 = 2.262157  # two-sided 95% t critical value for ten seeds


def simulate_dataset(
    samples_per_class: int,
    noise_m: float,
    rng: np.random.Generator,
    cfg: Config = CFG,
) -> tuple[np.ndarray, np.ndarray]:
    """Return noisy position histories and integer friction labels."""
    histories: list[np.ndarray] = []
    labels: list[int] = []
    for label, friction in enumerate(cfg.friction_levels):
        for _ in range(samples_per_class):
            position = rng.uniform(
                -cfg.initial_position_half_range_m,
                cfg.initial_position_half_range_m,
            )
            velocity = 0.0
            actuator_gain = rng.normal(1.0, cfg.actuator_gain_std)
            observed = [position + rng.normal(0.0, noise_m)]

            for step in range(cfg.maximum_steps):
                commanded = (
                    cfg.commanded_acceleration * actuator_gain
                    if step < cfg.push_steps
                    else 0.0
                )
                friction_deceleration = friction * cfg.gravity

                # Positive-direction Coulomb friction. Static friction prevents
                # motion only when the body is stopped and the command is too small.
                if velocity > 0.0 or commanded > friction_deceleration:
                    velocity = max(
                        0.0,
                        velocity
                        + (commanded - friction_deceleration) * cfg.dt_seconds,
                    )
                position += velocity * cfg.dt_seconds
                observed.append(position + rng.normal(0.0, noise_m))

            histories.append(np.asarray(observed, dtype=np.float64))
            labels.append(label)

    return np.stack(histories), np.asarray(labels, dtype=np.int64)


def features(histories: np.ndarray, steps: int) -> np.ndarray:
    """Use a static frame at zero steps, otherwise the displacement trace."""
    if steps == 0:
        return histories[:, :1]
    return histories[:, 1 : steps + 1] - histories[:, [0]]


def nearest_template_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Standardize features, estimate class centroids, and use Euclidean distance."""
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0) + 1e-12
    train_z = (train_x - mean) / scale
    test_z = (test_x - mean) / scale
    centroids = np.stack(
        [train_z[train_y == label].mean(axis=0) for label in range(n_classes)]
    )
    distances = ((test_z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def mean_ci95(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    ci = float(T_975_DF9 * array.std(ddof=1) / math.sqrt(len(array)))
    return mean, ci


def evaluate_condition(
    steps: int,
    noise_m: float,
    seed: int,
    cfg: Config = CFG,
) -> tuple[float, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_h, train_y = simulate_dataset(cfg.train_per_class, noise_m, rng, cfg)
    test_h, test_y = simulate_dataset(cfg.test_per_class, noise_m, rng, cfg)
    prediction = nearest_template_predict(
        features(train_h, steps),
        train_y,
        features(test_h, steps),
        len(cfg.friction_levels),
    )
    accuracy = float(np.mean(prediction == test_y))
    confusion = np.zeros(
        (len(cfg.friction_levels), len(cfg.friction_levels)), dtype=np.int64
    )
    np.add.at(confusion, (test_y, prediction), 1)
    return accuracy, confusion


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_axes(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    pdf.setStrokeColor(colors.HexColor("#30343B"))
    pdf.setLineWidth(0.8)
    pdf.line(x, y, x, y + height)
    pdf.line(x, y, x + width, y)
    pdf.setFillColor(colors.HexColor("#20242A"))
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawCentredString(x + width / 2, y + height + 18, title)
    pdf.setFont("Helvetica", 8)
    pdf.drawCentredString(x + width / 2, y - 25, x_label)
    pdf.saveState()
    pdf.translate(x - 35, y + height / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, y_label)
    pdf.restoreState()


def draw_line_panel(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    xs: list[float],
    ys: list[float],
    cis: list[float],
    x_ticks: list[float],
    x_tick_labels: list[str],
    color: colors.Color,
    chance: float | None = None,
) -> None:
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = 0.0, 1.0

    def px(value: float) -> float:
        return x + (value - x_min) / (x_max - x_min) * width

    def py(value: float) -> float:
        return y + (value - y_min) / (y_max - y_min) * height

    pdf.setFont("Helvetica", 7)
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = py(tick)
        pdf.setStrokeColor(colors.HexColor("#D8DDE5"))
        pdf.setLineWidth(0.35)
        pdf.line(x, yy, x + width, yy)
        pdf.setFillColor(colors.HexColor("#4C5159"))
        label = f"{int(tick * 100)}"
        pdf.drawRightString(x - 5, yy - 2.5, label)
    for tick, label in zip(x_ticks, x_tick_labels):
        xx = px(tick)
        pdf.setStrokeColor(colors.HexColor("#30343B"))
        pdf.line(xx, y, xx, y - 3)
        pdf.setFillColor(colors.HexColor("#4C5159"))
        pdf.drawCentredString(xx, y - 12, label)

    if chance is not None:
        pdf.setStrokeColor(colors.HexColor("#7B818A"))
        pdf.setDash(3, 2)
        pdf.line(x, py(chance), x + width, py(chance))
        pdf.setDash()

    pdf.setStrokeColor(color)
    pdf.setFillColor(color)
    pdf.setLineWidth(1.6)
    points = list(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        pdf.line(px(x0), py(y0), px(x1), py(y1))
    for x_value, y_value, ci in zip(xs, ys, cis):
        xx, yy = px(x_value), py(y_value)
        low, high = py(max(0.0, y_value - ci)), py(min(1.0, y_value + ci))
        pdf.setLineWidth(0.8)
        pdf.line(xx, low, xx, high)
        pdf.line(xx - 2.5, low, xx + 2.5, low)
        pdf.line(xx - 2.5, high, xx + 2.5, high)
        pdf.circle(xx, yy, 2.7, stroke=1, fill=1)


def create_figure(
    length_rows: list[dict[str, object]],
    noise_rows: list[dict[str, object]],
    strength_rows: list[dict[str, object]],
    path: Path,
) -> None:
    pdf = canvas.Canvas(str(path), pagesize=(900, 300))
    pdf.setTitle("Probe observability: friction classification")
    left = (55.0, 55.0, 220.0, 185.0)
    middle = (350.0, 55.0, 195.0, 185.0)
    right = (630.0, 55.0, 215.0, 185.0)
    draw_axes(
        pdf,
        *left,
        "Interaction history reveals friction",
        "history duration (seconds)",
        "five-way accuracy (%)",
    )
    draw_line_panel(
        pdf,
        *left,
        xs=[float(row["duration_seconds"]) for row in length_rows],
        ys=[float(row["mean_accuracy"]) for row in length_rows],
        cis=[float(row["ci95"]) for row in length_rows],
        x_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        x_tick_labels=["0", "0.2", "0.4", "0.6", "0.8", "1.0"],
        color=colors.HexColor("#176B87"),
        chance=0.2,
    )
    draw_axes(
        pdf,
        *middle,
        "A 0.4 s probe remains informative under noise",
        "position-noise standard deviation (mm)",
        "five-way accuracy (%)",
    )
    draw_line_panel(
        pdf,
        *middle,
        xs=[float(row["noise_mm"]) for row in noise_rows],
        ys=[float(row["mean_accuracy"]) for row in noise_rows],
        cis=[float(row["ci95"]) for row in noise_rows],
        x_ticks=[1.0, 2.0, 5.0, 10.0],
        x_tick_labels=["1", "2", "5", "10"],
        color=colors.HexColor("#C4513B"),
        chance=0.2,
    )
    draw_axes(
        pdf,
        *right,
        "Active excitation is necessary",
        "commanded acceleration (m/s^2)",
        "five-way accuracy (%)",
    )
    draw_line_panel(
        pdf,
        *right,
        xs=[float(row["commanded_acceleration"]) for row in strength_rows],
        ys=[float(row["mean_accuracy"]) for row in strength_rows],
        cis=[float(row["ci95"]) for row in strength_rows],
        x_ticks=[0.0, 5.0, 10.0, 15.0, 20.0, 30.0],
        x_tick_labels=["0", "5", "10", "15", "20", "30"],
        color=colors.HexColor("#6C5B9A"),
        chance=0.2,
    )
    pdf.setFont("Helvetica", 7)
    pdf.setFillColor(colors.HexColor("#555B63"))
    note = "Points are means over 10 independently generated train/test splits; bars are 95% t intervals. Dashed line: chance."
    pdf.drawCentredString(450, 14, note)
    pdf.save()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    per_seed_length: list[dict[str, object]] = []
    length_summary: list[dict[str, object]] = []
    aggregate_confusion = np.zeros(
        (len(CFG.friction_levels), len(CFG.friction_levels)), dtype=np.int64
    )

    for steps in CFG.probe_lengths:
        values: list[float] = []
        for seed in CFG.seeds:
            accuracy, confusion = evaluate_condition(steps, CFG.main_noise_m, seed)
            values.append(accuracy)
            per_seed_length.append(
                {
                    "seed": seed,
                    "steps": steps,
                    "duration_seconds": steps * CFG.dt_seconds,
                    "accuracy": accuracy,
                }
            )
            if steps == CFG.robustness_steps:
                aggregate_confusion += confusion
        mean, ci = mean_ci95(values)
        length_summary.append(
            {
                "steps": steps,
                "duration_seconds": steps * CFG.dt_seconds,
                "mean_accuracy": mean,
                "ci95": ci,
            }
        )

    per_seed_noise: list[dict[str, object]] = []
    noise_summary: list[dict[str, object]] = []
    for noise_m in CFG.noise_levels_m:
        values = []
        for seed in CFG.seeds:
            accuracy, _ = evaluate_condition(CFG.robustness_steps, noise_m, seed)
            values.append(accuracy)
            per_seed_noise.append(
                {
                    "seed": seed,
                    "noise_mm": noise_m * 1000.0,
                    "steps": CFG.robustness_steps,
                    "duration_seconds": CFG.robustness_steps * CFG.dt_seconds,
                    "accuracy": accuracy,
                }
            )
        mean, ci = mean_ci95(values)
        noise_summary.append(
            {"noise_mm": noise_m * 1000.0, "mean_accuracy": mean, "ci95": ci}
        )

    per_seed_strength: list[dict[str, object]] = []
    strength_summary: list[dict[str, object]] = []
    for acceleration in CFG.probe_accelerations:
        values = []
        strength_cfg = replace(CFG, commanded_acceleration=acceleration)
        for seed in CFG.seeds:
            accuracy, _ = evaluate_condition(
                CFG.robustness_steps, CFG.main_noise_m, seed, strength_cfg
            )
            values.append(accuracy)
            per_seed_strength.append(
                {
                    "seed": seed,
                    "commanded_acceleration": acceleration,
                    "steps": CFG.robustness_steps,
                    "duration_seconds": CFG.robustness_steps * CFG.dt_seconds,
                    "accuracy": accuracy,
                }
            )
        mean, ci = mean_ci95(values)
        strength_summary.append(
            {
                "commanded_acceleration": acceleration,
                "mean_accuracy": mean,
                "ci95": ci,
            }
        )

    write_csv(
        OUT_DIR / "probe_length_per_seed.csv",
        ["seed", "steps", "duration_seconds", "accuracy"],
        per_seed_length,
    )
    write_csv(
        OUT_DIR / "probe_length_summary.csv",
        ["steps", "duration_seconds", "mean_accuracy", "ci95"],
        length_summary,
    )
    write_csv(
        OUT_DIR / "noise_robustness_per_seed.csv",
        ["seed", "noise_mm", "steps", "duration_seconds", "accuracy"],
        per_seed_noise,
    )
    write_csv(
        OUT_DIR / "noise_robustness_summary.csv",
        ["noise_mm", "mean_accuracy", "ci95"],
        noise_summary,
    )
    write_csv(
        OUT_DIR / "probe_strength_per_seed.csv",
        [
            "seed",
            "commanded_acceleration",
            "steps",
            "duration_seconds",
            "accuracy",
        ],
        per_seed_strength,
    )
    write_csv(
        OUT_DIR / "probe_strength_summary.csv",
        ["commanded_acceleration", "mean_accuracy", "ci95"],
        strength_summary,
    )

    confusion_rows: list[dict[str, object]] = []
    row_sums = aggregate_confusion.sum(axis=1, keepdims=True)
    normalized = aggregate_confusion / row_sums
    for true_idx, true_mu in enumerate(CFG.friction_levels):
        row: dict[str, object] = {"true_friction": true_mu}
        for pred_idx, pred_mu in enumerate(CFG.friction_levels):
            row[f"pred_{pred_mu:.2f}"] = float(normalized[true_idx, pred_idx])
        confusion_rows.append(row)
    confusion_fields = ["true_friction"] + [
        f"pred_{mu:.2f}" for mu in CFG.friction_levels
    ]
    write_csv(OUT_DIR / "confusion_0p4s.csv", confusion_fields, confusion_rows)

    threshold = next(
        row for row in length_summary if float(row["mean_accuracy"]) >= 0.90
    )
    summary = {
        "data_source": "synthetic trajectories from a 1-D Coulomb-friction point-mass simulator",
        "classifier": "standardized nearest-template (class-centroid) classifier",
        "configuration": asdict(CFG),
        "static_accuracy": length_summary[0],
        "accuracy_at_0p4s": next(
            row for row in length_summary if int(row["steps"]) == 8
        ),
        "shortest_history_at_or_above_90_percent": threshold,
        "passive_history_accuracy_at_0p4s": strength_summary[0],
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    create_figure(
        length_summary,
        noise_summary,
        strength_summary,
        FIG_DIR / "probe_observability.pdf",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

