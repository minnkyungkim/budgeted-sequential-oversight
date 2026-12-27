"""ALFWorld (TextWorld) wrapper with deterministic replay-based state restoration.

TextWorld transitions are deterministic given the action sequence, so a prefix is
restored by resetting the game and replaying its logged environment actions. Each
restore is audited by comparing a hash of the full world-state facts and the last
observation with the values logged when the prefix was first reached.
"""
import glob, hashlib, os, re
import textworld, textworld.gym
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

TASK_TYPES = ["pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
              "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place"]


def data_root():
    return os.environ.get("ALFWORLD_DATA", os.path.expanduser("~/.cache/alfworld"))


def list_games(split):
    """split in {train, valid_seen, valid_unseen}. Returns sorted game files."""
    return sorted(glob.glob(os.path.join(data_root(), "json_2.1.1", split, "*", "*", "game.tw-pddl")))


def task_group(game):
    """Source-task group used for leakage-free splits: the task directory (type-object-recep-scene)."""
    return game.split(os.sep)[-3]


def task_type(game):
    g = task_group(game)
    return next((i for i, t in enumerate(TASK_TYPES) if g.startswith(t)), -1)


class AlfEnv:
    def __init__(self, game, max_env_steps=50):
        req = textworld.EnvInfos(won=True, admissible_commands=True, facts=True)
        eid = textworld.gym.register_game(game, req, max_episode_steps=max_env_steps + 5,
                                          wrappers=[AlfredDemangler(), AlfredInfos])
        self.env, self.game, self.max_env_steps = textworld.gym.make(eid), game, max_env_steps

    @staticmethod
    def state_hash(info, obs):
        facts = sorted(map(str, info["facts"]))
        return hashlib.md5(("\n".join(facts) + "||" + obs).encode()).hexdigest()

    def reset(self):
        obs, info = self.env.reset()
        self.task = re.search(r"Your task is to: (.*)", obs).group(1).strip()
        self.actions, self.obs, self.info, self.won = [], obs, info, False
        return obs

    def step(self, action):
        obs, _, done, info = self.env.step(action)
        self.actions.append(action)
        self.obs, self.info, self.won = obs, info, bool(info["won"])
        return obs

    @property
    def admissible(self):
        return [a for a in self.info["admissible_commands"] if a not in ("inventory", "look")] + ["inventory", "look"]

    @property
    def done(self):
        return self.won or len(self.actions) >= self.max_env_steps

    def hash(self):
        return self.state_hash(self.info, self.obs)

    def restore(self, actions, expected_hash=None):
        self.reset()
        for a in actions:
            self.step(a)
        ok = expected_hash is None or self.hash() == expected_hash
        return ok
