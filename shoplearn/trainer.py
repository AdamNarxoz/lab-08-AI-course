"""Q-learning that can stop and continue: the training state and its checkpoint file."""

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
FORMAT_VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be used: missing, damaged, wrong version or wrong settings."""


@dataclass
class TrainState:
    """Everything the next training day depends on."""

    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator

    @property
    def params(self) -> ShopParams:
        return ShopParams(order_fixed_cost=self.fee)


def new_state(fee: int, seed: int, alpha: float, half_life: float, epsilon: float) -> TrainState:
    """Start fresh, exactly as ``run_q_learning`` does before its first day."""
    params = ShopParams(order_fixed_cost=fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    return TrainState(fee, seed, alpha, half_life, epsilon, 0, q, np.zeros(mask.shape),
                      env, np.random.default_rng(agent_seed))


def train(ts: TrainState, days: int) -> None:
    """Live ``days`` more days in the shop, the same loop as ``run_q_learning``."""
    mask = legal_mask(ts.params)
    state = ts.env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(ts.q, state, ts.epsilon, mask, ts.agent_rng))
        next_state, reward, terminated, truncated, _ = ts.env.step(action)
        step = ts.alpha / (1.0 + ts.visits[state, action] / ts.half_life)
        ts.visits[state, action] += 1
        q_update(ts.q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = ts.env.reset()
    ts.days_trained += days


def q_sha256(q: np.ndarray) -> str:
    """Fingerprint of the table, as the README defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def _float_to_json(x: float) -> float | str:
    return str(x) if math.isinf(x) else x


def save(ts: TrainState, path: str | Path) -> None:
    """Write the state as JSON. Written to a temporary file first, so a crash never leaves half a file."""
    body = {
        "fee": ts.fee, "seed": ts.seed, "alpha": ts.alpha,
        "half_life": _float_to_json(ts.half_life), "epsilon": ts.epsilon,
        "days_trained": ts.days_trained,
        "q": [[_float_to_json(x) for x in row] for row in ts.q.tolist()],
        "visits": ts.visits.astype(int).tolist(),
        "env": ts.env.get_state(),
        "agent_rng": ts.agent_rng.bit_generator.state,
    }
    text = json.dumps(body, sort_keys=True)
    data = {"format_version": FORMAT_VERSION,
            "checksum": hashlib.sha256(text.encode()).hexdigest(), "state": body}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def load(path: str | Path) -> TrainState:
    """Read a checkpoint; raise ``CheckpointError`` if it cannot be used."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise CheckpointError(f"checkpoint is damaged (not valid JSON): {path}") from None
    if not isinstance(data, dict):
        raise CheckpointError(f"checkpoint is damaged: {path}")
    if data.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(f"unsupported checkpoint format version "
                              f"{data.get('format_version')!r} (this program reads {FORMAT_VERSION})")
    body = data.get("state")
    text = json.dumps(body, sort_keys=True)
    if data.get("checksum") != hashlib.sha256(text.encode()).hexdigest():
        raise CheckpointError(f"checkpoint is damaged (checksum does not match): {path}")
    try:
        ts = TrainState(
            fee=int(body["fee"]), seed=int(body["seed"]), alpha=float(body["alpha"]),
            half_life=float(body["half_life"]), epsilon=float(body["epsilon"]),
            days_trained=int(body["days_trained"]),
            q=np.array([[float(x) for x in row] for row in body["q"]], dtype=float),
            visits=np.array(body["visits"], dtype=float),
            env=InventoryEnv(ShopParams(order_fixed_cost=int(body["fee"]))),
            agent_rng=np.random.default_rng(0),
        )
        ts.env.set_state(body["env"])
        ts.agent_rng.bit_generator.state = body["agent_rng"]
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError(f"checkpoint is damaged: {exc}") from None
    if ts.q.shape != (11, 11) or ts.visits.shape != (11, 11):
        raise CheckpointError("checkpoint is damaged: the table is not 11 x 11")
    return ts