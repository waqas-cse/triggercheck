"""Baseline B3: DeepEval Tool Use metric scored by Groq-hosted judge models (Phase 2, 3.7 and E5)."""
import json
import re
import time

import requests
from deepeval.metrics import ToolUseMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, ToolCall, Turn

from .backends import URL, DailyLimit, load_env
from .faults import make_config

import os


class GroqJudge(DeepEvalBaseLLM):
    """Judge LLM for DeepEval. Rotates API keys on daily-limit errors and counts tokens."""

    def __init__(self, model, min_interval=1.5):
        load_env()
        names = sorted((k for k in os.environ if re.fullmatch(r"GROQ_API_KEY\d*", k)),
                       key=lambda k: int(k[12:] or 0))
        self.keys = [os.environ[k] for k in names if os.environ[k].strip()]
        self.ki, self.model_name, self.min_interval, self._last = 0, model, min_interval, 0.0
        self.tokens = self.calls = 0
        super().__init__(model)

    def load_model(self):
        return self

    def get_model_name(self):
        return self.model_name

    def generate(self, prompt, schema=None):
        body = dict(model=self.model_name, temperature=0, max_tokens=4000,
                    messages=[{"role": "user", "content": prompt}])
        if "gpt-oss" in self.model_name:
            body["reasoning_effort"] = "low"   # reasoning otherwise consumes the budget and leaves empty output
        if schema is not None:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(10):
            time.sleep(max(0, self.min_interval - (time.time() - self._last)))
            self._last = time.time()
            r = requests.post(URL, headers={"Authorization": f"Bearer {self.keys[self.ki]}"}, json=body, timeout=120)
            if r.status_code == 429:
                ra = float(r.headers.get("retry-after", 5))
                if "per day" in r.text or "TPD" in r.text or ra > 120:
                    self.ki += 1
                    if self.ki >= len(self.keys):
                        self.ki = 0
                        raise DailyLimit(r.text[:200])
                    continue
                time.sleep(ra + 1)
                continue
            if r.status_code == 400 and "response_format" in body:
                body.pop("response_format")   # some models reject JSON mode; DeepEval's prompt already asks for JSON
                continue
            if r.status_code >= 500:
                time.sleep(3)
                continue
            r.raise_for_status()
            d = r.json()
            self.tokens += d.get("usage", {}).get("total_tokens", 0)
            self.calls += 1
            text = d["choices"][0]["message"].get("content") or ""
            if schema is None:
                return text
            m = re.search(r"\{.*\}", text, re.S)
            try:
                return schema(**json.loads(m.group() if m else text))
            except Exception:
                if attempt >= 2:
                    raise
                continue   # empty or malformed judge output: ask again
        raise RuntimeError("judge call failed")

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


def to_case(rec, suite_by_pid):
    """Convert one run record to a DeepEval conversation (user request + the agent's tool call)."""
    p = suite_by_pid[rec["pid"]]
    if rec["outcome"] == "call":
        tools = [ToolCall(name=rec["tool"], input_parameters=rec["args"])]
        content = f"Calling {rec['tool']}."
    else:
        tools, content = None, "(no valid tool call was produced)"
    return ConversationalTestCase(turns=[
        Turn(role="user", content=p["text"]),
        Turn(role="assistant", content=content, tools_called=tools)])


def available_tools(setup, fault=None):
    cfg = make_config(setup, fault)
    out = []
    for name, spec in cfg["tools"].items():
        out.append(ToolCall(name=name, description=spec["desc"],
                            input_parameters={q["name"]: q["desc"] for q in spec["params"]}))
    return out


def score(rec, suite_by_pid, judge, threshold=0.5):
    """Returns (score, passed). Uses DeepEval's default 'llm' eval mode."""
    p = suite_by_pid[rec["pid"]]
    m = ToolUseMetric(available_tools=available_tools(p["setup"], rec.get("fault")), threshold=threshold,
                      model=judge, async_mode=False, include_reason=False)
    m.measure(to_case(rec, suite_by_pid))
    return m.score, bool(m.is_successful())
