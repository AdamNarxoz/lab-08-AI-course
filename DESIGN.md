# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
|---|---|---|
| Q table (11 × 11, `-inf` for orders that do not fit) | saved | it is what was learned; `evaluate` needs it |
| visit counts per (state, action) | saved | the step size `alpha / (1 + n / half_life)` depends on them |
| shop state: stock, day of the 100-day episode, demand RNG state (`env.get_state()`) | saved | the next day's demand and the end of the episode depend on them |
| agent RNG state (ε-greedy choices) | saved | the next random choice depends on it |
| fee, seed, alpha, half-life, epsilon | saved | needed to continue the same run and to reject a resume with other settings |
| days trained in total | saved | `evaluate` reports it |
| format version and SHA-256 checksum of the state | saved | to reject an old/unknown format or a damaged or edited file |
| `ShopParams`, legal-order mask | recomputed from the fee | cheap and fully defined by the fee |
| greedy policy, score, optimum (value iteration), regret, `q_sha256` | recomputed in `evaluate` | they follow from Q and the fee; saving them could only make them go out of date |

**Why not save only fee, seed and days and replay?** It would work only by repeating every day again, so the
cost of `--resume` would grow with all the days trained before, not with the new days. The task says resuming
must not replay the earlier days. Replay would also break easily: if the learner code, numpy's random stream or
the defaults change, a replay gives a different table, while a saved table stays the table that was learned.

## 2. Tools and storage

- **Checkpoint format: JSON.** Alternative: `numpy.savez` (`.npz`) or `pickle`. JSON is readable, the env and
  RNG states from `get_state()` and `bit_generator.state` are already plain dicts, and Python writes floats with
  `repr`, so they come back bit for bit (tested). `pickle` can run code when it loads a file, so it is not safe
  for files from someone else; `.npz` cannot hold the nested RNG dicts nicely. `inf` / `-inf` are stored as the
  strings `"inf"` / `"-inf"` so the file stays standard JSON.
- **Command line: argparse** (standard library). Alternative: `click` or `typer`. argparse has subcommands and
  custom type checks, prints usage errors to stderr with exit code 2 and no traceback, and needs no extra
  dependency.
- **Tests: pytest.** Alternative: `unittest`. pytest has `tmp_path` for temporary checkpoint files and
  `parametrize` to test many (A, B) splits and bad arguments with little code.
- **Dependency pinning: `requirements.txt` with `==` versions** made by `pip freeze` in a clean Python 3.12
  venv. Alternative: `uv` with `uv.lock`. pip is already there with every Python, so a stranger needs no new tool.
- **CI: GitHub Actions**, on every push and pull request, Ubuntu with Python 3.12: install the pins, run pytest,
  then a short train → resume → evaluate. Alternative: GitLab CI or another service; the code is already on
  GitHub, so Actions needs no extra account.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| checkpoint file missing | `error: checkpoint not found`, exit 1 | `test_missing_file` |
| truncated or not JSON | `error: checkpoint is damaged`, exit 1 | `test_truncated_file`, `test_damaged_checkpoint` |
| file edited by hand | checksum does not match → error, exit 1 | `test_edited_file` |
| unknown format version | `error: unsupported checkpoint format version`, exit 1 | `test_unknown_format_version` |
| argument missing, not a number or out of range | argparse usage error on stderr, exit 2, no traceback | `test_bad_argument` (8 cases) |
| resume with other fee/seed/alpha/half-life/epsilon | `error: --seed is 1, but the checkpoint was trained with 0`, exit 1 | `test_resume_with_other_seed_fails`, `test_resume_with_other_epsilon_fails` |
| crash while writing `--out` | file is written to `*.tmp` and then renamed, so the old checkpoint stays whole | not tested automatically |

In all error cases `--out` is not written (the tests check that the file does not exist).

**One failure not handled:** two programs writing the same checkpoint at the same time. The rename is atomic, so
the file is never half written, but the last writer wins and the other run's days are lost without a warning.
Handling it would need a lock file (or an OS file lock) held from `load` to `save`, and an error if the lock is
already taken.

## 4. AI-use declaration

I used **Claude (Anthropic)** as a coding assistant in this lab.

- `shoplearn/learners.py`: my three functions from Lab 07; Claude helped me write them in that lab.
- `shoplearn/trainer.py`, `shoplearn/__main__.py`, all files in `tests/` and `.github/workflows/tests.yml`:
  produced by Claude, then I put them into the repository step by step, ran them and checked the results on my
  computer (27 tests pass) and on GitHub Actions.
- `README.md` and this `DESIGN.md`: drafted by Claude from my repository; I read and checked them.
- Claude also explained the task, how to set up the venv on Windows and how to commit and push.

I went through the code and can explain how it works: what is saved in the checkpoint and why, why resuming gives
the same table bit for bit, and how the errors are handled.
