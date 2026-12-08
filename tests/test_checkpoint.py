"""The part that remembers: stopping and resuming must not change anything."""

import numpy as np
import pytest

from lab08_core import ShopParams, greedy_policy, legal_mask, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import CheckpointError, load, new_state, q_sha256, save, train

SETTINGS = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}


def trained(days, fee=100, seed=3, **settings):
    ts = new_state(fee, seed, **{**SETTINGS, **settings})
    train(ts, days)
    return ts


@pytest.mark.parametrize("a, b", [(1, 1), (99, 1), (100, 100), (150, 250), (1234, 766)])
def test_resume_is_bit_for_bit(tmp_path, a, b):
    path = tmp_path / "ckpt.json"
    first = trained(a)
    save(first, path)
    resumed = load(path)
    train(resumed, b)
    assert q_sha256(resumed.q) == q_sha256(trained(a + b).q)
    assert resumed.days_trained == a + b


def test_resume_with_constant_step_size(tmp_path):
    path = tmp_path / "ckpt.json"
    save(trained(300, half_life=float("inf")), path)
    resumed = load(path)
    train(resumed, 200)
    assert q_sha256(resumed.q) == q_sha256(trained(500, half_life=float("inf")).q)


def test_same_policy_as_run_q_learning():
    ts = trained(5000)
    reference = run_q_learning(ShopParams(order_fixed_cost=100), 0.95, 5000, 3,
                               epsilon_greedy, q_update)
    assert np.array_equal(greedy_policy(ts.q, legal_mask(ts.params)).probs,
                          reference.policy.probs)


def test_same_input_same_output():
    assert q_sha256(trained(2000).q) == q_sha256(trained(2000).q)


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load(tmp_path / "nothing.json")


def test_truncated_file(tmp_path):
    path = tmp_path / "ckpt.json"
    save(trained(100), path)
    path.write_text(path.read_text()[:200])
    with pytest.raises(CheckpointError, match="damaged"):
        load(path)


def test_edited_file(tmp_path):
    path = tmp_path / "ckpt.json"
    save(trained(100), path)
    path.write_text(path.read_text().replace('"days_trained": 100', '"days_trained": 999'))
    with pytest.raises(CheckpointError, match="checksum"):
        load(path)


def test_unknown_format_version(tmp_path):
    path = tmp_path / "ckpt.json"
    save(trained(100), path)
    path.write_text(path.read_text().replace('"format_version": 1', '"format_version": 2'))
    with pytest.raises(CheckpointError, match="version"):
        load(path)