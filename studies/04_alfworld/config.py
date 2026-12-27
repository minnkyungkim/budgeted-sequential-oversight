"""Experiment configuration. Edit here, not in the scripts."""
import hashlib
from env import list_games, task_group

BASE_MODEL = "qwen3.5:9b"        # Ollama tag, runs locally on the MacBook (Metal)
HELPER_MODEL = "claude-sonnet-5-5"  # paid verify/replan helper via the Claude API
HELPER_EFFORT = "low"
K = 5                  # environment steps per supervisory decision
MAX_ENV_STEPS = 50     # so H = 10 decisions
B_EVAL = 2


def split_of(game):
    """Leakage-free partition by source-task group of the ALFWorld train split
    (train/dev/calib by hash); valid_unseen is the test split."""
    h = int(hashlib.md5(task_group(game).encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("dev" if h < 8 else "calib")


def split_games(name):
    if name == "test":
        return list_games("valid_unseen")
    games = [g for g in list_games("train") if split_of(g) == name]
    # deterministic shuffle so prefixes of the list are a random sample of task groups
    return sorted(games, key=lambda g: hashlib.md5(("order" + g).encode()).hexdigest())


def make_agents(mock=False):
    from llm import OllamaBase, ClaudeHelper, MockBase, MockHelper
    if mock:
        return MockBase(), MockHelper()
    return OllamaBase(BASE_MODEL), ClaudeHelper(HELPER_MODEL, HELPER_EFFORT)
