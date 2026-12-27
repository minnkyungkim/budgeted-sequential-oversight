"""Train controllers on collected transitions and run them online on test games.

Writes one JSON line per (method, game, seed) with success, intervention units, stop,
base/helper usage, so that analysis can bootstrap by task group."""
import argparse, json, os, time
import numpy as np
from learn import load, FQI, BSO, Greedy, FreeOnly
from episode import Runner, CONTINUE, HELP, STOP, COST
from env import task_group
import config


class Fixed:
    def __init__(self, fn): self.fn = fn
    def act(self, t, x, b): return np.array([self.fn(t, b)])


class Threshold:
    """Calibrated-failure-style routing: help when the fitted free value is below tau."""
    def __init__(self, bso, tau): self.bso, self.tau = bso, tau
    def act(self, t, x, b):
        x = np.atleast_2d(x)
        return np.array([HELP if (b >= 1 and self.bso.v0(t, x)[0] < self.tau) else CONTINUE])


def run_policy(runner, game, policy, B, seed):
    s, b = runner.new_state(game), B
    C = 0
    while True:
        a = int(policy.act(s["t"], runner.feats(s)[None, :], np.array([b]))[0])
        if a == HELP and b < 1:
            a = CONTINUE  # ledger: never dispatch an unaffordable action
        r, term = runner.decide_step(s, a, seed)
        b -= COST[a]; C += COST[a]
        if term:
            return dict(success=float(s["env"].won), C=C, stopped=int(a == STOP), env_steps=len(s["steps"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_games", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--methods", default="continue,free,periodic,threshold,greedy,fqi,bso")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--split", default="test", help="test (valid_unseen) or calib")
    ap.add_argument("--resume", action="store_true", help="skip (method, game, seed) rows already in --out")
    ap.add_argument("--train_games", type=int, default=None, help="fit on the first N training games only")
    ap.add_argument("--no_stop", action="store_true", help="remove STOP from the menu (fit and act)")
    args = ap.parse_args()
    import learn; learn.set_menu(args.no_stop)
    base, helper = config.make_agents(args.mock)
    runner = Runner(base, helper, K=config.K, max_env_steps=config.MAX_ENV_STEPS)
    D, H = load(args.train, args.train_games)
    bso = BSO(H).fit(D)
    tau = float(np.median(bso.v0(0, D[0]["x"])))
    gr = Greedy(H); gr.m0 = bso.m0; gr.mK = {}
    fo = FreeOnly(H); fo.m0 = bso.m0; fo.mK = {}
    M = dict(continue_=Fixed(lambda t, b: CONTINUE), free=fo,
             periodic=Fixed(lambda t, b: HELP if t in (2, 5) else CONTINUE),
             threshold=Threshold(bso, tau), greedy=gr, fqi=FQI(H).fit(D), bso=bso)
    games = config.split_games(args.split)[: args.n_games]
    done = set()
    if args.resume and os.path.exists(args.out):
        for l in open(args.out):
            try:
                d = json.loads(l); done.add((d["method"], d["game"], d["seed"]))
            except json.JSONDecodeError:
                pass  # a line cut by an interruption
        keep = [l for l in open(args.out).readlines() if l.strip().endswith("}")]
        open(args.out, "w").writelines(keep)
    with open(args.out, "a" if args.resume else "w") as out:
        for name in args.methods.split(","):
            pol = M["continue_" if name == "continue" else name]
            for gi, game in enumerate(games):
                for sd in range(args.seeds):
                    if (name, game, sd) in done:
                        continue
                    t0, hc = time.time(), helper.calls
                    res = run_policy(runner, game, pol, config.B_EVAL, seed=10_000 + gi * 10 + sd)
                    out.write(json.dumps(dict(method=name, game=game, group=task_group(game), seed=sd,
                                              helper_calls=helper.calls - hc, seconds=round(time.time() - t0, 1),
                                              **res)) + "\n"); out.flush()
            print(name, "done", flush=True)
    print(json.dumps(dict(base_calls=base.calls, base_prompt_tokens=base.prompt_tokens,
                          helper_calls=helper.calls, helper_in=helper.input_tokens, helper_out=helper.output_tokens)))


if __name__ == "__main__":
    main()
