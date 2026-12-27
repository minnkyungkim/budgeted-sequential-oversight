"""Supervised episode runner: decisions every K environment steps.

Supervisory actions: 0 continue (K base-agent steps), 1 verify/replan (helper advice, cost 1,
then K base steps), 2 stop (terminate). Remaining budget is enforced by a pathwise ledger.
"""
import numpy as np
from env import AlfEnv, task_type, TASK_TYPES

CONTINUE, HELP, STOP = 0, 1, 2
COST = {CONTINUE: 0, HELP: 1, STOP: 0}


def features(env, steps, advice_step, n_invalid, t):
    acts = [a for a, _ in steps]
    obs = [o for _, o in steps]
    last = acts[-10:]
    f = [t, len(acts) / env.max_env_steps]
    tt = task_type(env.game)
    f += [1.0 if tt == i else 0.0 for i in range(len(TASK_TYPES))]
    f += [n_invalid / max(1, len(acts)),
          (len(last) - len(set(last))) / max(1, len(last)),
          sum("nothing happens" in o.lower() for o in obs[-10:]) / 10.0,
          len({a for a in acts if a.startswith("go to")}),
          sum(a.startswith("take") for a in acts), sum(a.startswith("put") for a in acts),
          sum(a.split(" ")[0] in ("clean", "heat", "cool", "use") for a in acts),
          1.0 if advice_step is not None else 0.0,
          (len(acts) - advice_step) / 10.0 if advice_step is not None else 0.0,
          1.0 if len(obs) >= 3 and obs[-1] == obs[-3] else 0.0]
    return np.array(f, dtype=float)


class Runner:
    def __init__(self, base, helper, K=5, max_env_steps=50):
        self.base, self.helper, self.K, self.max_env_steps = base, helper, K, max_env_steps

    @property
    def H(self):
        return self.max_env_steps // self.K

    def new_state(self, game):
        env = AlfEnv(game, self.max_env_steps)
        obs = env.reset()
        return dict(env=env, steps=[], obs=obs, advice=None, advice_step=None, n_invalid=0, t=0)

    def snapshot(self, s):
        return dict(actions=list(s["env"].actions), steps=list(s["steps"]), obs=s["obs"], advice=s["advice"],
                    advice_step=s["advice_step"], n_invalid=s["n_invalid"], t=s["t"], hash=s["env"].hash())

    def restore(self, game, snap):
        s = self.new_state(game)
        ok = s["env"].restore(snap["actions"], snap["hash"])
        s.update({k: (list(v) if isinstance(v, list) else v) for k, v in snap.items() if k not in ("actions", "hash")})
        return s, ok

    def feats(self, s):
        return features(s["env"], s["steps"], s["advice_step"], s["n_invalid"], s["t"])

    def terminal(self, s):
        return s["env"].done or s["t"] >= self.H

    def decide_step(self, s, a, seed):
        """Apply supervisory action a. Returns (reward, terminal)."""
        env = s["env"]
        if a == STOP:
            s["t"] += 1
            return float(env.won), True
        if a == HELP:
            s["advice"] = self.helper.advise(env.task, s["steps"], s["obs"], env.admissible)
            s["advice_step"] = len(s["steps"])
        for k in range(self.K):
            if env.done:
                break
            cmd, valid = self.base.act(env.task, s["steps"], s["obs"], env.admissible, s["advice"],
                                       seed=None if seed is None else seed * 1000 + len(s["steps"]))
            s["n_invalid"] += 0 if valid else 1
            s["obs"] = env.step(cmd)
            s["steps"].append((cmd, s["obs"]))
        s["t"] += 1
        term = self.terminal(s)
        return (float(env.won) if term else 0.0), term
