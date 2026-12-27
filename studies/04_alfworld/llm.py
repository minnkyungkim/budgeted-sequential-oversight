"""Base agent (local open-weight model via Ollama) and helper (Claude API).

The base agent picks one admissible command per environment step. The helper is the
paid verify/replan action: it reads the trajectory and returns a short corrective plan
that is shown to the base agent for the rest of the episode.
"""
import json, os, random, time, difflib
import urllib.request, urllib.error


BASE_SYSTEM = ("You are an agent in a text-based household environment. Reach the goal in as few "
               "steps as possible. Reply with exactly one command copied from the list of valid commands.")
HELPER_SYSTEM = ("You supervise a weaker agent acting in a text-based household environment (ALFWorld). "
                 "Read the task and the trajectory so far, diagnose what is going wrong, and give a short, "
                 "concrete plan of the next commands. Use only command forms that appear in the valid-command list. "
                 "Answer in at most 6 short lines.")


def history_text(task, steps, last_obs, max_steps=12):
    lines = [f"Task: {task}"]
    for a, o in steps[-max_steps:]:
        lines.append(f"> {a}\n{o.strip()[:300]}")
    lines.append(f"Current observation: {last_obs.strip()[:500]}")
    return "\n".join(lines)


def match_command(text, admissible):
    t = text.strip().strip("`'\". ").split("\n")[0].lower()
    if t in admissible:
        return t, True
    best = difflib.get_close_matches(t, admissible, n=1, cutoff=0.0)
    return (best[0] if best else admissible[0]), False


class OllamaBase:
    """Local model through Ollama's HTTP API (http://localhost:11434)."""
    def __init__(self, model="qwen3.5:9b", temperature=0.7, host="http://localhost:11434"):
        self.model, self.temperature, self.host = model, temperature, host
        self.calls, self.prompt_tokens, self.output_tokens, self.seconds = 0, 0, 0, 0.0

    def act(self, task, steps, obs, admissible, advice=None, seed=None):
        prompt = history_text(task, steps, obs)
        if advice:
            prompt += f"\n\nAdvice from your supervisor:\n{advice}"
        prompt += "\n\nValid commands:\n" + "\n".join(admissible) + "\n\nCommand:"
        body = {"model": self.model, "stream": False, "think": False,
                "messages": [{"role": "system", "content": BASE_SYSTEM}, {"role": "user", "content": prompt}],
                "options": {"temperature": self.temperature, "num_predict": 32,
                            **({"seed": seed} if seed is not None else {})}}
        t0 = time.time()
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(4):  # Ollama occasionally returns a transient HTTP 500
            try:
                out = json.loads(urllib.request.urlopen(req, timeout=300).read())
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                if attempt == 3:
                    raise
                print(f"ollama error ({e}); retry {attempt + 1}/3", flush=True)
                time.sleep(5 * (attempt + 1))
        self.seconds += time.time() - t0
        self.calls += 1
        self.prompt_tokens += out.get("prompt_eval_count", 0)
        self.output_tokens += out.get("eval_count", 0)
        return match_command(out["message"]["content"], admissible)


class MockBase:
    """Random admissible commands. Pipeline tests only; never used for reported results."""
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.calls, self.prompt_tokens, self.output_tokens, self.seconds = 0, 0, 0, 0.0

    def act(self, task, steps, obs, admissible, advice=None, seed=None):
        self.calls += 1
        rng = random.Random(seed) if seed is not None else self.rng
        return rng.choice(admissible), True


PRICE_PER_MTOK = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}


class SpendGuard:
    """Historical cost estimate checked before each call.
    Use one process per ledger. A call can exceed the threshold."""
    def __init__(self):
        self.path = os.environ.get("BSO_SPEND_FILE")
        self.cap = float(os.environ.get("BSO_MAX_USD", "inf"))

    def spent(self):
        if self.path and os.path.exists(self.path):
            return json.load(open(self.path))["usd"]
        return 0.0

    def check(self):
        if self.spent() >= self.cap:
            print(f"SPEND CAP REACHED: ${self.spent():.2f} >= ${self.cap:.2f}; stopping.", flush=True)
            raise SystemExit(3)

    def add(self, usd, n_in, n_out):
        if not self.path:
            return
        d = json.load(open(self.path)) if os.path.exists(self.path) else dict(usd=0.0, calls=0, input_tokens=0, output_tokens=0)
        d["usd"] += usd; d["calls"] += 1; d["input_tokens"] += n_in; d["output_tokens"] += n_out
        tmp = self.path + ".tmp"
        json.dump(d, open(tmp, "w")); os.replace(tmp, self.path)


class ClaudeHelper:
    """Paid verify/replan action. Default model: see config.HELPER_MODEL."""
    def __init__(self, model, effort="low"):
        if os.getenv("BSO_ENABLE_PAID_HELPER") != "yes":
            raise RuntimeError("Live helper disabled. Use --mock for offline tests.")
        import math
        if not os.getenv("BSO_SPEND_FILE") or not 0 < float(os.getenv("BSO_MAX_USD", "0")) < math.inf:
            raise RuntimeError("Provide a spend ledger and a finite positive USD limit.")
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort
        self.calls, self.input_tokens, self.output_tokens, self.failed = 0, 0, 0, 0
        self.guard = SpendGuard()
        self.price = PRICE_PER_MTOK.get(model, (4.0, 20.0))

    def advise(self, task, steps, obs, admissible):
        self.guard.check()
        prompt = history_text(task, steps, obs, max_steps=30) + "\n\nValid commands now:\n" + "\n".join(admissible)
        self.calls += 1
        try:
            r = self.client.beta.messages.create(
                model=self.model, max_tokens=4000,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": self.effort},
                system=HELPER_SYSTEM, messages=[{"role": "user", "content": prompt}])
        except Exception as e:  # failed calls still consume the unit (Section 6)
            self.failed += 1
            return f"(helper unavailable: {type(e).__name__})"
        self.input_tokens += r.usage.input_tokens
        self.output_tokens += r.usage.output_tokens
        self.guard.add((r.usage.input_tokens * self.price[0] + r.usage.output_tokens * self.price[1]) / 1e6,
                       r.usage.input_tokens, r.usage.output_tokens)
        if r.stop_reason == "refusal":
            self.failed += 1
            return "(helper declined)"
        return "\n".join(b.text for b in r.content if b.type == "text").strip()


class MockHelper:
    """Pipeline tests only."""
    def __init__(self):
        self.calls, self.input_tokens, self.output_tokens, self.failed = 0, 0, 0, 0

    def advise(self, task, steps, obs, admissible):
        self.calls += 1
        return "(mock advice)"
