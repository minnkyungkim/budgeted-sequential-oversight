"""Collect randomized supervisory transitions with matched-prefix branches.

For each training game: one behaviour episode (help w.p. p_help when budget remains, stop w.p.
p_stop after the first decisions), plus n_branch branches that restore a random decision prefix
and take the alternative action there before following the behaviour policy again.
Writes one JSON line per transition."""
import argparse, json, os, random, time
import numpy as np
from env import list_games, task_group
from episode import Runner, CONTINUE, HELP, STOP, COST
import config


def behaviour(rng, b, t, p_help, p_stop):
    if t >= 2 and rng.random() < p_stop:
        return STOP
    if b >= 1 and rng.random() < p_help:
        return HELP
    return CONTINUE


def rollout(runner, game, s, b, rng, seed, out, meta, p_help, p_stop, first_action=None):
    a_forced = first_action
    while True:
        x = runner.feats(s)
        a = a_forced if a_forced is not None else behaviour(rng, b, s["t"], p_help, p_stop)
        a_forced = None
        t = s["t"]
        r, term = runner.decide_step(s, a, seed)
        nb = b - COST[a]
        out.write(json.dumps(dict(meta, t=t, x=x.tolist(), b=b, a=a, r=r, terminal=term,
                                  nx=runner.feats(s).tolist(), nb=nb, won=s["env"].won)) + "\n")
        b = nb
        if term:
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n_games", type=int, default=20)
    ap.add_argument("--n_branch", type=int, default=2)
    ap.add_argument("--p_help", type=float, default=0.3)
    ap.add_argument("--p_stop", type=float, default=0.05)
    ap.add_argument("--bmax", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="random base agent and helper (pipeline test only)")
    ap.add_argument("--resume", action="store_true", help="keep finished games in --out and continue after them")
    args = ap.parse_args()
    base, helper = config.make_agents(args.mock)
    runner = Runner(base, helper, K=config.K, max_env_steps=config.MAX_ENV_STEPS)
    games = config.split_games(args.split)[: args.n_games]
    audits = []
    t0 = time.time()
    done_path = args.out + ".done"
    done = set()
    if args.resume and os.path.exists(done_path):
        done = set(open(done_path).read().split())
        # drop rows of a game that was interrupted mid-way
        rows = [l for l in open(args.out) if json.loads(l)["game"] in done] if os.path.exists(args.out) else []
        open(args.out, "w").writelines(rows)
    else:
        open(done_path, "w").close()
    with open(args.out, "a") as out, open(done_path, "a") as donef:
        for gi, game in enumerate(games):
            if game in done:
                continue
            rng = random.Random(args.seed * 1_000_003 + gi)  # per-game stream, so a resumed run matches
            b0 = rng.randint(0, args.bmax)
            ep_seed = args.seed * 100000 + gi * 100
            meta = dict(game=game, group=task_group(game), branch=0)
            s = runner.new_state(game)
            snaps = []
            b = b0
            # behaviour episode, keeping snapshots at decision points
            while True:
                snaps.append((runner.snapshot(s), b))
                x = runner.feats(s)
                a = behaviour(rng, b, s["t"], args.p_help, args.p_stop)
                t = s["t"]
                r, term = runner.decide_step(s, a, ep_seed)
                out.write(json.dumps(dict(meta, t=t, x=x.tolist(), b=b, a=a, r=r, terminal=term,
                                          nx=runner.feats(s).tolist(), nb=b - COST[a], won=s["env"].won)) + "\n")
                b -= COST[a]
                if term:
                    break
            # matched-prefix branches
            for k in range(args.n_branch):
                snap, bb = rng.choice(snaps)
                s2, ok = runner.restore(game, snap)
                audits.append(ok)
                alts = [CONTINUE, STOP] + ([HELP] if bb >= 1 else [])
                rollout(runner, game, s2, bb, rng, ep_seed + k + 1, out, dict(meta, branch=k + 1),
                        args.p_help, args.p_stop, first_action=rng.choice(alts))
            print(f"[{gi+1}/{len(games)}] won={s['env'].won} b0={b0} elapsed={time.time()-t0:.0f}s "
                  f"base_calls={base.calls} helper_calls={helper.calls}", flush=True)
            donef.write(game + "\n"); donef.flush()
    print(json.dumps(dict(replay_ok=sum(audits), replay_total=len(audits), base_calls=base.calls,
                          base_seconds=round(base.seconds, 1), base_prompt_tokens=base.prompt_tokens,
                          helper_calls=helper.calls, helper_in=helper.input_tokens,
                          helper_out=helper.output_tokens, helper_failed=helper.failed,
                          wall_seconds=round(time.time() - t0, 1))))


if __name__ == "__main__":
    main()
