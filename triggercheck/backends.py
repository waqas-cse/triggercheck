"""Model backends. GroqBackend talks to Groq's OpenAI-compatible endpoint (free tier);
MockBackend is a keyword simulator used ONLY to test the pipeline, never for reported results."""
import json
import os
import re
import time

import requests

URL = "https://api.groq.com/openai/v1/chat/completions"


class DailyLimit(Exception):
    pass


def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


class GroqBackend:
    mock = False

    def __init__(self, model, min_interval=2.5):
        load_env()
        names = sorted((k for k in os.environ if re.fullmatch(r"GROQ_API_KEY\d*", k)),
                       key=lambda k: int(k[12:] or 0))
        self.keys = [os.environ[k] for k in names if os.environ[k].strip()]
        self.ki = 0
        self.model, self.min_interval, self._last = model, min_interval, 0.0

    def call(self, system, user, tools, temperature=0.0, max_tokens=256):
        body = dict(model=self.model, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    tools=tools, tool_choice="auto")
        for attempt in range(8):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            r = requests.post(URL, headers={"Authorization": f"Bearer {self.keys[self.ki]}"}, json=body, timeout=90)
            if r.status_code == 429:
                msg = r.text
                ra = float(r.headers.get("retry-after", 5))
                if "per day" in msg or "TPD" in msg or "RPD" in msg or ra > 120:
                    self.ki += 1  # this key's daily quota is used up: rotate to the next key
                    if self.ki >= len(self.keys):
                        self.ki = 0
                        raise DailyLimit(msg[:300])
                    continue
                time.sleep(ra + 1)
                continue
            if r.status_code == 400 and "tool_use_failed" in r.text:
                return dict(outcome="malformed", tool=None, args=None, text=r.text[:200], tokens=0,
                            model_id=self.model)
            if r.status_code >= 500:
                time.sleep(3 * (attempt + 1))
                continue
            r.raise_for_status()
            d = r.json()
            m = d["choices"][0]["message"]
            tokens = d.get("usage", {}).get("total_tokens", 0)
            tc = m.get("tool_calls")
            if not tc:
                return dict(outcome="no_call", tool=None, args=None, text=(m.get("content") or "")[:200],
                            tokens=tokens, model_id=d.get("model", self.model))
            f = tc[0]["function"]
            try:
                args = json.loads(f.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError
            except Exception:
                return dict(outcome="malformed", tool=f.get("name"), args=None, text=str(f)[:200],
                            tokens=tokens, model_id=d.get("model", self.model))
            return dict(outcome="call", tool=f.get("name"), args=args, text="", tokens=tokens,
                        model_id=d.get("model", self.model))
        raise RuntimeError("Groq call failed after retries")


class MockBackend:
    """Deterministic keyword simulator with model-dependent noise. For pipeline tests only."""
    mock = True

    def __init__(self, model, seed=0):
        self.model, self.noise = model, {"mock-a1": 0.08, "mock-a2": 0.12, "mock-b": 0.25}.get(model, 0.1)
        import random
        self.rng = random.Random(f"{model}{seed}")

    def call(self, system, user, tools, temperature=0.0, max_tokens=256):
        names = {t["function"]["name"]: t["function"] for t in tools}
        u = user.lower()
        pick = None
        rules = [("convert_units", r"convert|miles|celsius|fahrenheit|change .* into|turn .* into"),
                 ("percentage_of", r"percent|%"), ("round_number", r"round|decimal|whole"),
                 ("find_extreme", r"largest|biggest|highest|top one"), ("compare_values", r"which is|between|score|decid"),
                 ("calculate", r"calculate|compute|work out|divided|multiplied|\*|what is \("),
                 ("get_forecast", r"forecast|outlook|next \d+ days"), ("get_weather", r"weather|umbrella|jacket|raining|hot"),
                 ("get_news", r"news|headlines|happening"), ("search_web", r"search|online|web"),
                 ("get_distance", r"distance|how far|drive"), ("lookup_place", r"address|where"),
                 ("send_email", r"email|@"), ("send_message", r"message|text hamza|tell hamza|let hamza"),
                 ("set_alarm", r"alarm|wake|rings"), ("create_event", r"event|calendar|schedule"),
                 ("create_reminder", r"remind|nudge|ping|forget"), ("add_note", r"note|write it down")]
        for n, pat in rules:
            if n in names and re.search(pat, u):
                pick = n
                break
        if self.rng.random() < self.noise * (1.5 if temperature else 1):
            pick = self.rng.choice(list(names))
        if pick is None:
            return dict(outcome="no_call", tool=None, args=None, text="", tokens=0, model_id=self.model)
        props = names[pick]["parameters"]["properties"]
        req = names[pick]["parameters"]["required"]
        nums = re.findall(r"\d+(?:\.\d+)?", user)
        args = {}
        for i, k in enumerate(req):
            ty = props[k]["type"]
            if ty in ("number", "integer"):
                args[k] = float(nums[i]) if i < len(nums) else 1
            elif ty == "array":
                args[k] = [float(x) for x in nums]
            else:
                args[k] = "largest" if k == "mode" else user[:30]
        if self.rng.random() < self.noise / 3:
            args.pop(req[0], None)
        return dict(outcome="call", tool=pick, args=args, text="", tokens=0, model_id=self.model)
