import warnings

import numpy as np
import pytest
import torch

from scs.config import load_config
from scs.data import generate_dataset, write_dataset
from scs.data.dataset import load_train_data
from scs.methods.losses import bc_loss, inv_loss, resp_loss
from scs.methods.registry import method_spec
from scs.models.policy import policy_input
from scs.train import Batches, build_policy, compute_losses, effective_spec
from scs.utils.io import dataset_dir

SMALL = ["data.n_base_episodes=16", "data.pair_frac=0.25", "train.device=cpu"]


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    for cond in ("c0", "c1"):
        cfg = load_config([f"condition={cond}", f"data_dir={root}", *SMALL])
        write_dataset(generate_dataset(cfg, n_workers=2), dataset_dir(cfg), cfg)
    return root


def cfg_for(root, cond, method, *extra):
    return load_config(
        [f"condition={cond}", f"method={method}", f"data_dir={root}", *SMALL, *extra]
    )


def test_resp_loss_zero_when_responses_match():
    g = torch.Generator().manual_seed(0)
    pred0, act0, actp = (torch.randn(5, 8, 2, generator=g) for _ in range(3))
    assert resp_loss(pred0, pred0 + (actp - act0), act0, actp).item() < 1e-10
    assert resp_loss(pred0, pred0, act0, actp).item() > 0


def test_resp_loss_on_bc_scale():
    g = torch.Generator().manual_seed(1)
    err, pred0, act0, actp = (torch.randn(6, 8, 2, generator=g) for _ in range(4))
    bc = bc_loss(pred0 + err, pred0)
    resp = resp_loss(pred0, pred0 + (actp - act0) + err, act0, actp)
    assert resp.item() == pytest.approx(bc.item(), rel=1e-5)


def test_response_residual_is_difference_of_bc_residuals_and_bounded():
    """Paired BC upper-bounds response loss; exact endpoint fits make it redundant."""
    g = torch.Generator().manual_seed(11)
    pred0, predp, act0, actp = (torch.randn(32, 8, 2, generator=g) for _ in range(4))
    e0, ep = pred0 - act0, predp - actp
    response = resp_loss(pred0, predp, act0, actp)
    torch.testing.assert_close(response, torch.mean((ep - e0) ** 2))
    bound = 2.0 * (bc_loss(pred0, act0) + bc_loss(predp, actp))
    assert response <= bound + 1e-7

    assert resp_loss(act0, actp, act0, actp).item() == 0.0


def test_inv_loss_zero_for_identical_features():
    f = torch.randn(7, 64)
    assert inv_loss(f, f.clone()).item() == 0.0
    assert inv_loss(f, f + 1).item() == pytest.approx(64.0)


def test_bc_loss_mask_excludes_padding():
    target = torch.zeros(2, 8, 2)
    pred = torch.zeros(2, 8, 2)
    pred[:, 4:] = 3.0  # error only in the padded entries
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, :4] = True
    assert bc_loss(pred, target, mask).item() == 0.0
    assert bc_loss(pred, target).item() == pytest.approx(4.5)


def test_lr_warmup_then_cosine():
    from scs.train import lr_factor

    f = lr_factor(load_config(["train.steps=11000", "train.warmup_steps=1000"]))
    assert f(0) == pytest.approx(1e-3) and f(499) == pytest.approx(0.5)
    assert f(1000) == pytest.approx(1.0) and f(6000) == pytest.approx(0.5)
    assert f(11000) == pytest.approx(0.0, abs=1e-12)


def test_layernorm_has_no_affine_parameters():
    model = build_policy(load_config())
    assert not list(model.norm.parameters())


def _grads(cfg):
    data = load_train_data(dataset_dir(cfg), cfg, method_spec(cfg.method), "cpu")
    spec = effective_spec(method_spec(cfg.method), data)
    model = build_policy(cfg)
    losses = compute_losses(
        model, data, spec, cfg, *Batches(cfg, data, spec, torch.device("cpu"))()
    )
    losses["total"].backward()
    return [p.grad.clone() for p in model.parameters()], losses


def test_scs_equals_inv_on_c0(data_root):
    g_inv, l_inv = _grads(cfg_for(data_root, "c0", "inv"))
    with pytest.warns(UserWarning, match="no physics pairs"):
        g_scs, l_scs = _grads(cfg_for(data_root, "c0", "scs"))
    assert l_inv["inv"].item() > 0 and l_scs["resp"].item() == 0.0
    for a, b in zip(g_inv, g_scs, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_pairw_puts_bc_on_physics_pairs(data_root):
    g_scs, l_scs = _grads(cfg_for(data_root, "c1", "scs"))
    g_pw, l_pw = _grads(cfg_for(data_root, "c1", "inv_pairw"))
    cfg = cfg_for(data_root, "c1", "inv_pairw")
    data = load_train_data(dataset_dir(cfg), cfg, method_spec(cfg.method), "cpu")
    spec = effective_spec(method_spec(cfg.method), data)
    _, _, idx_phys = Batches(cfg, data, spec, torch.device("cpu"))()
    p = data.physics.take(idx_phys)
    model = build_policy(cfg)
    _, pred0 = model(policy_input(p["obs0"], p["mu0"], cfg.train.input_mode, cfg.env))
    _, predp = model(policy_input(p["obsp"], p["mup"], cfg.train.input_mode, cfg.env))
    expected = 0.5 * (bc_loss(pred0, p["act0"]) + bc_loss(predp, p["actp"]))
    torch.testing.assert_close(l_pw["resp"], expected)
    # same batches and init as scs: identical BC and invariance terms, different pair term
    torch.testing.assert_close(l_pw["bc"], l_scs["bc"], rtol=0, atol=0)
    torch.testing.assert_close(l_pw["inv"], l_scs["inv"], rtol=0, atol=0)
    assert not torch.isclose(l_pw["resp"], l_scs["resp"])


def test_bc_batches_depend_only_on_seed(data_root):
    streams = {}
    for method in ("bc_cf", "scs"):
        cfg = cfg_for(data_root, "c1", method)
        spec = method_spec(cfg.method)
        data = load_train_data(dataset_dir(cfg), cfg, spec, "cpu")
        batches = Batches(cfg, data, effective_spec(spec, data), torch.device("cpu"))
        assert (batches.physics is not None) == (method == "scs")
        streams[method] = torch.stack([batches()[0] for _ in range(100)])
    torch.testing.assert_close(streams["bc_cf"], streams["scs"], rtol=0, atol=0)
    other_seed = cfg_for(data_root, "c1", "bc_cf", "seed=1")
    data = load_train_data(
        dataset_dir(cfg_for(data_root, "c1", "bc_cf")),
        other_seed,
        method_spec(other_seed.method),
        "cpu",
    )
    b1 = Batches(other_seed, data, method_spec(other_seed.method), torch.device("cpu"))
    assert not torch.equal(b1()[0], streams["bc_cf"][0])


def test_bc_uses_base_samples_only(data_root):
    sizes = {}
    for method in ("bc", "bc_cf"):
        cfg = cfg_for(data_root, "c1", method)
        sizes[method] = len(
            load_train_data(dataset_dir(cfg), cfg, method_spec(cfg.method), "cpu").pool
        )
    assert sizes["bc"] < sizes["bc_cf"]
    cfg = cfg_for(data_root, "c1", "scs", "train.pool_physics_twins=false")
    data = load_train_data(dataset_dir(cfg), cfg, method_spec(cfg.method), "cpu")
    assert sizes["bc"] < len(data.pool) < sizes["bc_cf"] and data.physics is not None


def test_train_and_evaluate_smoke(data_root, tmp_path):
    from scs.evaluate import evaluate_run
    from scs.train import train

    cfg = cfg_for(
        data_root,
        "c1",
        "scs",
        "train.steps=20",
        "train.log_every=10",
        f"output_dir={tmp_path}",
        "data.n_eval_episodes=4",
        "train.eval_workers=2",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # C1 has both pair types: no skip warnings expected
        run = train(cfg)
    log = np.genfromtxt(run / "log.csv", delimiter=",", names=True)
    assert len(log) == 2 and np.all(log["resp"] > 0) and np.all(log["inv"] > 0)
    rows = evaluate_run(run)
    assert [r["split"] for r in rows] == ["balanced", "unseen_color", "interp", "extrap"]
    assert all(r["n_episodes"] == 4 for r in rows)
    assert rows[0]["pre"] is not None and rows[2]["pre"] is None
    assert (tmp_path / "results.jsonl").read_text().count("\n") == 4
