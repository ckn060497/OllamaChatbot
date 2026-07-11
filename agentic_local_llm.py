"""
Agentic AI powered by a real local LLM via Ollama — no API keys.

Ollama runs open-source models (Llama, Mistral, Phi, etc.) as a local
server on http://localhost:11434. There is no account, no API key, and
no data leaves your machine. You just need Ollama installed and running:

    1. Install:  https://ollama.com/download
    2. Pull a model:  ollama pull llama3.2
    3. Make sure it's running:  ollama serve   (often runs automatically)

This script replaces the old Markov-chain generator with real calls to
that local model, while keeping the same Plan -> Act -> Observe agent
loop and local tools (calculator, memory) from before.
"""

import json
import re
import urllib.request
import urllib.error


# ============================================================
# LOCAL LLM CLIENT — talks to Ollama on localhost, no API key
# ============================================================
class LocalLLM:
    def __init__(self, model="llama3.2", host="http://localhost:11434"):
        self.model = model
        self.url = f"{host}/api/generate"

    def is_available(self):
        try:
            urllib.request.urlopen(self.url.replace("/api/generate", ""), timeout=1)
            return True
        except Exception:
            return False

    def generate(self, prompt, max_tokens=200):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result.get("response", "").strip()
        except urllib.error.URLError:
            return (
                "[Ollama isn't reachable at localhost:11434 — "
                "make sure it's installed and running: `ollama serve`, "
                "and that you've pulled a model, e.g. `ollama pull llama3.2`]"
            )
        except Exception as e:
            return f"[Local LLM error: {e}]"


# ============================================================
# AGENTIC AI — plan -> act -> observe loop with local tools + local LLM
# ============================================================
class Agent:
    def __init__(self, name="Agent", model="llama3.2"):
        self.name = name
        self.memory = {}
        self.llm = LocalLLM(model=model)
        self.trace = []

    # ---- Tools ----
    def tool_calculator(self, step):
        match = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", step)
        if not match:
            return "Calculator: couldn't find a valid expression."
        a, op, b = float(match.group(1)), match.group(2), float(match.group(3))
        result = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else float("nan")}[op]
        result = int(result) if result == int(result) else result
        return f"Calculated result: {result}"

    def tool_memory_write(self, step):
        match = re.search(r"remember (?:that )?(.+)", step, re.IGNORECASE)
        if match:
            fact = match.group(1).strip()
            key = f"fact_{len(self.memory) + 1}"
            self.memory[key] = fact
            return f"Stored in memory: '{fact}'"
        return "Memory: nothing usable to store."

    def tool_memory_recall(self, step):
        if not self.memory:
            return "Memory is empty — nothing stored yet."
        facts = "; ".join(self.memory.values())
        return f"Recalled from memory: {facts}"

    def tool_generate_text(self, step):
        # This now calls the real local LLM instead of a Markov chain.
        prompt_match = re.search(r"(?:generate|write)(?: a)? (.+)", step, re.IGNORECASE)
        prompt = prompt_match.group(1) if prompt_match else step
        response = self.llm.generate(f"Write {prompt}. Keep it brief.")
        return f"Generated text: {response}"

    def tool_llm_answer(self, step):
        # General-purpose fallback: ask the local LLM to just answer/reason.
        response = self.llm.generate(step)
        return f"LLM response: {response}"

    # ---- Planning ----
    def plan(self, goal):
        parts = re.split(r"\band then\b|\bthen\b|\band\b|,", goal, flags=re.IGNORECASE)
        return [p.strip() for p in parts if p.strip()]

    # ---- Tool selection ----
    def choose_tool(self, step):
        low = step.lower()
        if re.search(r"\d+\s*[+\-*/]\s*\d+", step):
            return self.tool_calculator
        if "remember" in low:
            return self.tool_memory_write
        if "recall" in low or "what do you remember" in low:
            return self.tool_memory_recall
        if "generate" in low or "write" in low or "story" in low or "sentence" in low:
            return self.tool_generate_text
        # Anything else -> let the real local LLM handle it (reasoning,
        # open questions, explanations) instead of skipping the step.
        return self.tool_llm_answer

    # ---- Main loop ----
    def run(self, goal):
        self.trace = []
        steps = self.plan(goal)
        results = []
        for step in steps:
            tool = self.choose_tool(step)
            observation = tool(step)
            self.trace.append((step, tool.__name__, observation))
            results.append(observation)
        return results

    def report(self):
        lines = [f"{self.name} — execution trace:"]
        for i, (step, tool, result) in enumerate(self.trace, 1):
            lines.append(f"  Step {i}: \"{step}\"")
            lines.append(f"    tool: {tool}")
            lines.append(f"    result: {result}")
        return "\n".join(lines)


def main():
    print("Checking for a local model (Ollama on localhost:11434)...")
    agent = Agent(name="LocalAgent", model="llama3.2")  # change model name if you pulled a different one

    if not agent.llm.is_available():
        print(
            "\n⚠️  Ollama doesn't seem to be running.\n"
            "   1) Install it: https://ollama.com/download\n"
            "   2) Run:  ollama pull llama3.2\n"
            "   3) Make sure it's running:  ollama serve\n"
            "   The agent will still work for calculator/memory steps either way.\n"
        )

    print(f"{agent.name} ready. Try a multi-part goal, e.g.:")
    print("  'calculate 12 * 7 and remember that the meeting is at 3pm and write a short poem about rain'")
    print("Type 'quit' to exit.\n")

    while True:
        goal = input("Goal: ").strip()
        if not goal:
            continue
        if goal.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        agent.run(goal)
        print(agent.report())
        print()


if __name__ == "__main__":
    main()
