"""Command line: python -m shoplearn train | evaluate | compare."""

import argparse
import json
import math
import sys

from lab08_core import ShopParams, compare_strategies, greedy_policy, legal_mask, \
    run_value_iteration, score_policy
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, CheckpointError, load, new_state, q_sha256, save, train

DEFAULTS = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}


def int_at_least(low):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"must be an integer, got {text!r}") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be at least {low}, got {value}")
        return value
    return parse


def float_in(check, rule):
    def parse(text):
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"must be a number, got {text!r}") from None
        if math.isnan(value) or not check(value):
            raise argparse.ArgumentTypeError(f"must be {rule}, got {text}")
        return value
    return parse


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m shoplearn",
                                     description="Q-learning for the Lab 07 shop, with checkpoints.")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train (or continue training) and save a checkpoint")
    t.add_argument("--fee", type=int_at_least(0), required=True)
    t.add_argument("--days", type=int_at_least(1), required=True)
    t.add_argument("--seed", type=int_at_least(0), required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--resume")
    t.add_argument("--alpha", type=float_in(lambda x: 0 < x <= 1, "in (0, 1]"))
    t.add_argument("--half-life", type=float_in(lambda x: x > 0, "above 0 (inf allowed)"))
    t.add_argument("--epsilon", type=float_in(lambda x: 0 <= x <= 1, "in [0, 1]"))

    e = sub.add_parser("evaluate", help="print the score of a checkpoint as JSON")
    e.add_argument("file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07 and print JSON")
    c.add_argument("--fee", type=int_at_least(0), required=True)
    c.add_argument("--days", type=int_at_least(1), required=True)
    c.add_argument("--n-seeds", type=int_at_least(2), required=True)
    return parser


def cmd_train(args):
    settings = {"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if args.resume:
        ts = load(args.resume)
        saved = {"fee": ts.fee, "seed": ts.seed, "alpha": ts.alpha,
                 "half_life": ts.half_life, "epsilon": ts.epsilon}
        given = {"fee": args.fee, "seed": args.seed, **settings}
        for name, value in given.items():
            if value is not None and value != saved[name]:
                raise CheckpointError(f"--{name.replace('_', '-')} is {value}, "
                                      f"but the checkpoint was trained with {saved[name]}")
    else:
        for name, value in DEFAULTS.items():
            if settings[name] is None:
                settings[name] = value
        ts = new_state(args.fee, args.seed, **settings)
    train(ts, args.days)
    save(ts, args.out)
    print(f"trained {args.days} days ({ts.days_trained} in total), saved to {args.out}",
          file=sys.stderr)


def cmd_evaluate(args):
    ts = load(args.file)
    mask = legal_mask(ts.params)
    policy = greedy_policy(ts.q, mask)
    score = score_policy(ts.params, policy, GAMMA)
    optimum = run_value_iteration(ts.params, GAMMA, bellman_backup).score
    print(json.dumps({
        "days_trained": ts.days_trained, "fee": ts.fee, "seed": ts.seed,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(ts.q),
    }))


def cmd_compare(args):
    cmp = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA,
                             backup=bellman_backup, choose_action=epsilon_greedy,
                             update=q_update, q_steps=args.days,
                             seeds=tuple(range(args.n_seeds)))
    routes = [{"route": r["route"], "runs": r["runs"], "regret_mean": r["regret_mean"],
               "score_sd": r["score_sd"]} for r in cmp.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": routes}))


def main(argv=None):
    args = build_parser().parse_args(argv)
    commands = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}
    try:
        commands[args.command](args)
    except CheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: cannot write or read a file: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())