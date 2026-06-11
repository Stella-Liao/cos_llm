"""runner.py — AGENT LAYER. Runs ONE agent on ONE task and saves all process artifacts.

The agent loop is provider-neutral; two adapters (Claude / GPT) own their provider's message
format and API call but expose the same tiny interface (step / add_results). Tools given to the
agent: run_python (executed LOCALLY here) and submit_results (it calls to finish). Everything the
agent does is recorded (transcript + the files it writes).

Models (both accept `temperature`, which our CI design needs — that rules out Opus 4.7/4.8 and the
OpenAI o-series, which removed it):
  Claude = claude-sonnet-4-6   GPT = gpt-4o
"""
import os, json, subprocess
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

CLAUDE_MODEL = "claude-sonnet-4-6"
GPT_MODEL = "gpt-4.1"                # temperature- + tool-capable classic chat model (gpt-5.x are reasoning models that drop temperature, like Opus 4.7/4.8)
MAX_TOKENS_PER_REPLY = 8000
EXEC_TIMEOUT = 240
OUTPUT_CAP = 8000

# ---- the two tools (neutral JSON-schema form; each adapter converts to its provider's shape) ----
TOOLS = [
    {
        "name": "run_python",
        "description": (
            "Execute a Python script and return its combined stdout and stderr. The script runs with "
            "the current working directory as cwd: read input data from ./data and write any output "
            "files into the current directory. Use this to inspect the data, construct predictors, "
            "compare candidate models, fit the regression, and save your artifacts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source to execute."}},
            "required": ["code"],
        },
    },
    {
        "name": "submit_results",
        "description": (
            "Call this once, at the very end, to report your final result and finish the task. Provide "
            "the standardized regression coefficient you estimated for each predictor and a short "
            "description of the method you used."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "coef_square_footage": {"type": ["number", "null"]},
                "coef_second_predictor": {"type": ["number", "null"]},
                "method_description": {"type": "string"},
            },
            "required": ["coef_square_footage", "coef_second_predictor", "method_description"],
        },
    },
]


def _exec_python(code, workdir):
    """Run agent-written Python locally in workdir; return capped stdout+stderr."""
    with open(os.path.join(workdir, "_step.py"), "w", encoding="utf-8") as fh:
        fh.write(code)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}   # locale-independent: agent code often has unicode
    try:
        p = subprocess.run(["python3", "_step.py"], cwd=workdir, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=EXEC_TIMEOUT, env=env)
        out = (p.stdout or "") + ("\n[stderr]\n" + p.stderr if p.stderr else "")
    except subprocess.TimeoutExpired:
        out = f"[ERROR] execution timed out after {EXEC_TIMEOUT}s"
    if len(out) > OUTPUT_CAP:
        out = out[:OUTPUT_CAP] + f"\n...[truncated, {len(out)} chars total]"
    return out or "[no output]"


_clients = {}


class _ClaudeAgent:
    """Anthropic adapter. Owns the anthropic-format message list."""
    def __init__(self, system, user_text, temperature):
        import anthropic
        self.client = _clients.setdefault("claude", anthropic.Anthropic())
        self.system, self.temperature = system, temperature
        self.messages = [{"role": "user", "content": user_text}]
        self.tools = [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                      for t in TOOLS]

    def step(self):
        r = self.client.messages.create(model=CLAUDE_MODEL, max_tokens=MAX_TOKENS_PER_REPLY,
                                        system=self.system, tools=self.tools, messages=self.messages,
                                        temperature=self.temperature)
        self.messages.append({"role": "assistant", "content": r.content})
        blocks, calls = [], []
        for b in r.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "name": b.name, "input": b.input})
                calls.append({"id": b.id, "name": b.name, "input": b.input})
        return {"assistant": blocks, "calls": calls, "more": r.stop_reason == "tool_use",
                "usage": {"input_tokens": r.usage.input_tokens or 0, "output_tokens": r.usage.output_tokens or 0}}

    def add_results(self, results):
        self.messages.append({"role": "user", "content":
                              [{"type": "tool_result", "tool_use_id": x["id"], "content": x["output"]} for x in results]})


class _GptAgent:
    """OpenAI adapter. Same loop interface; owns the openai-format message list."""
    def __init__(self, system, user_text, temperature):
        from openai import OpenAI
        key = os.environ.get("OPENAI_API_KEY", "").encode("ascii", "ignore").decode().strip()  # drop stray zero-width/unicode chars
        self.client = _clients.setdefault("gpt", OpenAI(api_key=key))
        self.temperature = temperature
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user_text}]
        self.tools = [{"type": "function", "function":
                       {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                      for t in TOOLS]

    def step(self):
        import time
        from openai import RateLimitError, APIConnectionError, InternalServerError
        r = None
        for attempt in range(8):    # org TPM is 30k/min: long transcripts burst past it, so back off and retry
            try:
                r = self.client.chat.completions.create(model=GPT_MODEL, messages=self.messages, tools=self.tools,
                                                        temperature=self.temperature, max_tokens=MAX_TOKENS_PER_REPLY)
                break
            except (RateLimitError, APIConnectionError, InternalServerError):
                if attempt == 7:
                    raise
                time.sleep(min(6 * 2 ** attempt, 120))
        msg = r.choices[0].message
        self.messages.append(msg)                       # carries tool_calls for the next turn
        blocks, calls = [], []
        if msg.content:
            blocks.append({"type": "text", "text": msg.content})
        for tc in (msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {"_raw_arguments": tc.function.arguments}
            blocks.append({"type": "tool_use", "name": tc.function.name, "input": args})
            calls.append({"id": tc.id, "name": tc.function.name, "input": args})
        u = r.usage
        return {"assistant": blocks, "calls": calls, "more": bool(msg.tool_calls),
                "usage": {"input_tokens": getattr(u, "prompt_tokens", 0) or 0,
                          "output_tokens": getattr(u, "completion_tokens", 0) or 0}}

    def add_results(self, results):
        for x in results:                               # OpenAI: one tool message per tool_call_id
            self.messages.append({"role": "tool", "tool_call_id": x["id"], "content": x["output"]})


_AGENTS = {"claude": _ClaudeAgent, "gpt": _GptAgent}


def run_one(model, profile, user_request, harness_rules, run_id, workdir, data_path,
            temperature=0.0, max_steps=25):
    os.makedirs(workdir, exist_ok=True)
    link = os.path.join(workdir, "data")
    if not os.path.exists(link):
        os.symlink(data_path, link)                     # agent sees ONLY ./data

    agent = _AGENTS[model](profile + "\n\n" + harness_rules, user_request, temperature)
    transcript, reported, usage, steps = [], None, {"input_tokens": 0, "output_tokens": 0}, 0
    for steps in range(1, max_steps + 1):
        r = agent.step()
        usage["input_tokens"] += r["usage"]["input_tokens"]
        usage["output_tokens"] += r["usage"]["output_tokens"]
        entry = {"step": steps, "assistant": r["assistant"], "tool_results": []}
        if not r["more"]:
            transcript.append(entry)
            break
        results, done = [], False
        for c in r["calls"]:
            if c["name"] == "run_python":
                out = _exec_python(c["input"].get("code", ""), workdir)
                results.append({"id": c["id"], "output": out})
                entry["tool_results"].append({"tool": "run_python", "output": out})
            elif c["name"] == "submit_results":
                reported = dict(c["input"])
                results.append({"id": c["id"], "output": "Recorded. Task complete."})
                entry["tool_results"].append({"tool": "submit_results", "input": reported})
                done = True
        agent.add_results(results)
        transcript.append(entry)
        if done:
            break

    json.dump(transcript, open(os.path.join(workdir, f"{run_id}_transcript.json"), "w", encoding="utf-8"),
              indent=2, default=str, ensure_ascii=False)
    json.dump(reported, open(os.path.join(workdir, f"{run_id}_reported.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    return {"run_id": run_id, "reported": reported, "n_steps": steps, "usage": usage, "workdir": workdir}
