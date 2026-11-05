"""Typed run configuration.

A run config is assembled from one YAML file per group (``configs/<group>/<name>.yaml``) and
``key=value`` overrides, e.g. ``condition=c2_rho09 method=scs train.steps=10000 seed=3``.
A bare group key selects a file; a dotted key sets a field. The YAML files are the single source
of defaults: unknown, missing or mistyped fields raise instead of being silently ignored.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
import typing
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"

METHOD_NAMES = ("bc", "bc_cf", "inv", "scs", "inv_all", "bc_cf_pairw", "inv_pairw")
INPUT_MODES = ("full", "oracle_mu", "no_probe", "no_color")
TASK_MODES = ("release", "timed_arrival")
GROUP_DEFAULTS = {
    "env": "default",
    "expert": "default",
    "data": "default",
    "condition": "c0",
    "method": "bc",
    "train": "default",
}


@dataclass
class EnvConfig:
    task_mode: str
    arena_size: float
    goal: tuple[float, float]
    r_disk: float
    m_disk: float
    r_pusher: float
    g: float
    contact_friction: float
    elasticity: float
    rotational_friction: bool
    dt: float
    substeps: int
    k_p: float
    k_v: float
    max_steps: int
    success_tol: float
    v_rest: float
    n_rest: int
    target_steps: int
    target_window: int
    release_gap: float
    start_dist: tuple[float, float]
    start_gap: float
    probe_push_steps: int
    probe_coast_steps: int
    probe_lead: float
    sigma_gain: float
    sigma_read: float
    sigma_vel: float
    mu_levels: dict[str, float]
    colors: dict[str, tuple[float, float, float]]

    @property
    def control_dt(self) -> float:
        return self.dt * self.substeps

    @property
    def probe_len(self) -> int:
        return self.probe_push_steps + self.probe_coast_steps


@dataclass
class ExpertConfig:
    push_lead: float
    max_release_dist: float
    release_margin: float
    retreat_dist: float


@dataclass
class DataConfig:
    n_base_episodes: int
    pair_frac: float
    resp_threshold: float
    chunk_len: int
    n_eval_episodes: int


@dataclass
class ConditionConfig:
    name: str
    mu_levels: list[str]
    colors: list[str]
    rho: float | None
    fixed_mu: str | None
    interp_levels: list[str] = dataclasses.field(default_factory=lambda: ["mu_mid"])


@dataclass
class MethodConfig:
    name: str
    lambda_inv: float
    lambda_resp: float


@dataclass
class TrainConfig:
    input_mode: str
    encoder_hidden: list[int]
    feat_dim: int
    head_hidden: list[int]
    steps: int
    batch_size: int
    pair_batch_size: int
    lr: float
    weight_decay: float
    schedule: str
    warmup_steps: int
    grad_clip: float
    log_every: int
    device: str
    temporal_ensemble: bool
    use_chunk_mask: bool
    eval_workers: int
    pool_physics_twins: bool = True  # False: twin methods' BC pool drops physics twins and pairs


@dataclass
class Config:
    env: EnvConfig
    expert: ExpertConfig
    data: DataConfig
    condition: ConditionConfig
    method: MethodConfig
    train: TrainConfig
    seed: int = 0
    data_dir: str = "data"
    output_dir: str = "outputs"

    def __post_init__(self) -> None:
        cond = self.condition
        unknown_mu = set(cond.mu_levels) | set(cond.interp_levels)
        unknown_mu -= set(self.env.mu_levels)
        if cond.fixed_mu is not None:
            unknown_mu |= {cond.fixed_mu} - set(self.env.mu_levels)
        if unknown_mu:
            raise ValueError(f"condition.{cond.name}: unknown mu levels {sorted(unknown_mu)}")
        unknown_colors = set(cond.colors) - set(self.env.colors)
        if unknown_colors:
            raise ValueError(f"condition.{cond.name}: unknown colors {sorted(unknown_colors)}")
        if cond.rho is not None and not 0.0 <= cond.rho <= 1.0:
            raise ValueError(f"condition.rho must be in [0, 1], got {cond.rho}")
        if self.method.name not in METHOD_NAMES:
            raise ValueError(f"method.name must be one of {METHOD_NAMES}, got {self.method.name}")
        if self.train.input_mode not in INPUT_MODES:
            raise ValueError(f"train.input_mode must be one of {INPUT_MODES}")
        if self.env.task_mode not in TASK_MODES:
            raise ValueError(f"env.task_mode must be one of {TASK_MODES}")
        if self.env.task_mode == "timed_arrival":
            if not 0 < self.env.target_steps < self.env.max_steps:
                raise ValueError("timed_arrival requires 0 < target_steps < max_steps")
            if self.env.target_window < 0:
                raise ValueError("env.target_window must be nonnegative")

    def abs_path(self, rel: str) -> Path:
        """Resolve a config path (data_dir, output_dir) relative to the repo root."""
        p = Path(rel)
        return p if p.is_absolute() else ROOT / p


def load_config(overrides: Sequence[str] = (), config_dir: Path = CONFIG_DIR) -> Config:
    """Build a Config from group YAML files plus ``key=value`` overrides."""
    groups = dict(GROUP_DEFAULTS)
    field_overrides: list[tuple[list[str], Any]] = []
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override must look like key=value, got {item!r}")
        if key in groups:
            groups[key] = value
        else:
            field_overrides.append((key.split("."), yaml.safe_load(value)))

    raw: dict[str, Any] = {}
    for group, name in groups.items():
        path = config_dir / group / f"{name}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"no config file for {group}={name}: {path}")
        raw[group] = yaml.safe_load(path.read_text()) or {}

    for path, value in field_overrides:
        _set_path(raw, path, value)
    return _build(Config, raw, "")


def load_resolved(path: str | Path) -> Config:
    """Load a resolved config previously written by ``save_config``."""
    return _build(Config, yaml.safe_load(Path(path).read_text()), "")


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(to_plain(cfg), sort_keys=False))


def config_hash(obj: Any) -> str:
    """Short stable hash of a config (or config section), e.g. for meta.json."""
    blob = json.dumps(to_plain(obj), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def to_plain(obj: Any) -> Any:
    """Dataclasses/tuples -> dicts/lists of YAML/JSON-safe values."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj


def _set_path(raw: dict[str, Any], path: list[str], value: Any) -> None:
    node: Any = raw
    for i, part in enumerate(path[:-1]):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"unknown config key {'.'.join(path[: i + 1])!r}")
        node = node[part]
    if not isinstance(node, dict):
        raise KeyError(f"cannot set {'.'.join(path)!r}: parent is not a mapping")
    if len(path) > 1 and path[-1] not in node and not _is_dict_field(path):
        raise KeyError(f"unknown config key {'.'.join(path)!r}")
    node[path[-1]] = value


def _is_dict_field(path: list[str]) -> bool:
    """True if ``path[:-1]`` names a dict-typed field (new keys allowed, e.g. env.mu_levels.x)."""
    cls: Any = Config
    for part in path[:-1]:
        hints = typing.get_type_hints(cls)
        if part not in hints:
            return False
        cls = hints[part]
    return typing.get_origin(cls) is dict


def _build(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise TypeError(f"{where or 'config'}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise KeyError(f"{where or 'config'}: unknown keys {sorted(unknown)}")
    kwargs = {}
    for name, f in fields.items():
        sub = f"{where}.{name}" if where else name
        if name in data:
            kwargs[name] = _coerce(hints[name], data[name], sub)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise KeyError(f"missing config key {sub!r}")
    return cls(**kwargs)


def _coerce(tp: Any, value: Any, where: str) -> Any:
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, where)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        errors = []
        for arg in args:
            if arg is type(None):
                continue
            try:
                return _coerce(arg, value, where)
            except (TypeError, ValueError) as e:
                errors.append(str(e))
        raise TypeError(f"{where}: {value!r} does not match {tp} ({'; '.join(errors)})")
    if origin is tuple:
        if not isinstance(value, (list, tuple)) or len(value) != len(args):
            raise TypeError(f"{where}: expected a length-{len(args)} list, got {value!r}")
        return tuple(
            _coerce(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(args, value, strict=True))
        )
    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{where}: expected a list, got {value!r}")
        return [_coerce(args[0], v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a mapping, got {value!r}")
        return {
            _coerce(args[0], k, where): _coerce(args[1], v, f"{where}.{k}")
            for k, v in value.items()
        }
    if tp is float:
        # PyYAML (YAML 1.1) loads exponents without a dot, e.g. "1e-3", as strings.
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                raise TypeError(f"{where}: expected a number, got {value!r}") from None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{where}: expected an int, got {value!r}")
        return value
    if tp in (str, bool):
        if not isinstance(value, tp):
            raise TypeError(f"{where}: expected {tp.__name__}, got {value!r}")
        return value
    raise TypeError(f"{where}: unsupported config type {tp}")
