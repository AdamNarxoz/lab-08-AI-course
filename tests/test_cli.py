"""The command line, run as a user would run it."""

import json
import subprocess
import sys

import pytest


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *args],
                          capture_output=True, text=True)


def train(out, days, *extra):
    return run("train", "--fee", "100", "--days", str(days), "--seed", "0", "--out", str(out), *extra)


def evaluate(path):
    result = run("evaluate", str(path))
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_train_resume_evaluate(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert train(a, 300).returncode == 0
    assert train(a, 200, "--resume", str(a)).returncode == 0
    assert train(b, 500).returncode == 0
    ra, rb = evaluate(a), evaluate(b)
    assert ra["q_sha256"] == rb["q_sha256"]
    assert ra["days_trained"] == 500
    assert len(ra["policy"]) == 11
    assert ra["regret"] == pytest.approx(ra["optimum"] - ra["score"])


def test_compare_prints_three_routes():
    result = run("compare", "--fee", "200", "--days", "500", "--n-seeds", "2")
    assert result.returncode == 0, result.stderr
    names = [r["route"] for r in json.loads(result.stdout)["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]


@pytest.mark.parametrize("bad", [
    ["--fee", "-1"], ["--days", "0"], ["--seed", "-3"], ["--alpha", "0"],
    ["--alpha", "1.5"], ["--epsilon", "2"], ["--half-life", "0"], ["--days", "abc"],
])
def test_bad_argument(tmp_path, bad):
    args = {"--fee": "100", "--days": "10", "--seed": "0"}
    args.update(dict(zip(bad[::2], bad[1::2])))
    out = tmp_path / "out.json"
    flat = [x for pair in args.items() for x in pair]
    result = run("train", *flat, "--out", str(out))
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert not out.exists()


def test_resume_with_other_seed_fails(tmp_path):
    a, out = tmp_path / "a.json", tmp_path / "out.json"
    train(a, 100)
    result = run("train", "--fee", "100", "--days", "10", "--seed", "1",
                 "--resume", str(a), "--out", str(out))
    assert result.returncode != 0
    assert "seed" in result.stderr
    assert "Traceback" not in result.stderr
    assert not out.exists()


def test_resume_with_other_epsilon_fails(tmp_path):
    a = tmp_path / "a.json"
    train(a, 100)
    result = train(tmp_path / "out.json", 10, "--resume", str(a), "--epsilon", "0.1")
    assert result.returncode != 0
    assert "epsilon" in result.stderr


def test_damaged_checkpoint(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    result = run("evaluate", str(bad))
    assert result.returncode != 0
    assert "Traceback" not in result.stderr