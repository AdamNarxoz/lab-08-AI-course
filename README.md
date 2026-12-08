# shoplearn — Q-learning for the Lab 07 shop that can stop and continue

Lab 08, Reinforcement Learning, Narxoz University.

This program trains a Q-learning agent on the inventory shop from Lab 07. It saves everything it learned
to a checkpoint file, and a later run can continue from that file. Training A days and then B more days gives
the same Q table, bit for bit, as training A + B days in one run.

## Requirements

- Python **3.12**
- git

## Install (from a fresh clone)

```bash
git clone https://github.com/AdamNarxoz/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
```

Activate the environment:

- Linux / macOS: `source .venv/bin/activate`
- Windows (PowerShell): `.venv\Scripts\Activate.ps1`  (on Windows you can also create it with `py -3.12 -m venv .venv`)

Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train, continue, evaluate

All commands are run from the repository root.

```bash
# train 3000 days with delivery fee 100 and seed 0
python -m shoplearn train --fee 100 --days 3000 --seed 0 --out ckpt.json

# continue the same agent for 2000 more days (5000 in total)
python -m shoplearn train --fee 100 --days 2000 --seed 0 --resume ckpt.json --out ckpt.json

# print the result as JSON: days_trained, fee, seed, score, optimum, regret, policy, q_sha256
python -m shoplearn evaluate ckpt.json
```

Optional training settings: `--alpha` (default 0.5), `--half-life` (default 50, `inf` = constant step size),
`--epsilon` (default 0.2). When you resume, `--fee` and `--seed` must be the same as in the file; the other
settings are taken from the file, and if you give them they must match.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

It prints one JSON object with the regret and spread of the order-up-to sweep, value iteration and Q-learning.

## Errors

A missing or damaged checkpoint, an unknown format version, a bad argument, or a resume with other settings
stops the program with a short message on standard error and a non-zero exit code. Nothing is written to `--out`
in that case.

## Run the tests

```bash
python -m pytest
```

The same tests, plus a short train → resume → evaluate run, run on GitHub Actions on every push
(`.github/workflows/tests.yml`).

## Layout

```
lab08_core.py           the shop and the three routes (supplied, unchanged)
shoplearn/learners.py   my three functions from Lab 07
shoplearn/trainer.py    training state, training loop, checkpoint save/load
shoplearn/__main__.py   command line (train, evaluate, compare)
tests/                  pytest tests
DESIGN.md               design notes
```
