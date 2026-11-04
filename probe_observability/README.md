# Probe Observability Experiment

This folder contains a compact assumption-checking experiment for the SCS
project: can friction be inferred from a short interaction history, and how much
history and excitation are needed?

## Data source

There is no external dataset. The script generates reproducible synthetic
trajectories from a standard one-dimensional point-mass model with Coulomb
friction. The five coefficients (`0.02, 0.10, 0.40, 1.00, 1.50`) and 20 Hz rate
match the project's ManiSkill3 pilot. Initial position, actuator gain, and sensor
noise vary independently. Every seed and split is fixed in the configuration.

## Protocol

- Fixed two-step probe followed by coasting.
- Five-way standardized nearest-template classifier.
- 400 training and 200 test trajectories per friction for each of 10 seeds.
- Primary sweep: history length from a static frame through 1.0 s.
- Controls: position-noise sweep and active-probe-strength sweep, including a
  zero-action passive-history condition.
- Reported intervals: two-sided 95% t intervals over independently generated
  train/test splits.

## Main results

- Static frame: **20.3% +/- 1.0%** (chance is 20%).
- Active 0.4 s history: **91.3% +/- 0.5%**.
- Passive 0.4 s history: **19.6% +/- 1.0%**.
- Probe strength is non-monotonic: the tested 15 m/s^2 probe reaches 94.4%,
  while stronger probes reduce separation among low-friction trajectories.

## Reproduce

From this directory, create an isolated environment and install the declared
dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/probe_observability.py
```

The command regenerates all CSV/JSON results in `outputs/probe_observability/`
and the vector plot in `figures/`.

