"""
Chief Agent — orchestrates specialized sub-agents to handle complex tasks.

The chief agent receives a high-level goal, reasons about how to break it
down, and delegates work to specialized sub-agents (research, code, analysis).
Each sub-agent is a separate Claude API call with its own system prompt and
tool set. Results are collected and synthesized by the chief.

Usage:
    pip install anthropic
    export ANTHROPIC_API_KEY=...
    python chief_agent.py
"""

import json
import anthropic

client = anthropic.Anthropic()

MODEL = "claude-opus-4-7"


# ---------------------------------------------------------------------------
# Sub-agents
# ---------------------------------------------------------------------------

def run_research_agent(topic: str) -> str:
    """Sub-agent specialized for research and information gathering."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=(
            "You are a research specialist. Given a topic, provide a thorough, "
            "factual summary covering key concepts, current state, and important "
            "considerations. Be concise but comprehensive."
        ),
        messages=[{"role": "user", "content": f"Research topic: {topic}"}],
    )
    return next(b.text for b in response.content if b.type == "text")


def run_code_agent(task: str, context: str = "") -> str:
    """Sub-agent specialized for writing and explaining code."""
    user_content = f"Task: {task}"
    if context:
        user_content += f"\n\nContext:\n{context}"

    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=(
            "You are a software engineering specialist. Write clean, well-structured "
            "code with brief inline comments only where the WHY is non-obvious. "
            "Return code in markdown fenced blocks with the language tag."
        ),
        messages=[{"role": "user", "content": user_content}],
    )
    return next(b.text for b in response.content if b.type == "text")


def run_analysis_agent(data: str, question: str) -> str:
    """Sub-agent specialized for analysis and structured reasoning."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=(
            "You are an analytical specialist. Given data or findings, answer the "
            "posed question with clear, structured reasoning. Support conclusions "
            "with evidence from the provided data."
        ),
        messages=[
            {
                "role": "user",
                "content": f"Data / findings:\n{data}\n\nQuestion: {question}",
            }
        ],
    )
    return next(b.text for b in response.content if b.type == "text")


# ---------------------------------------------------------------------------
# Tool definitions exposed to the chief agent
# ---------------------------------------------------------------------------

TOOLS: list[anthropic.types.ToolParam] = [
    {
        "name": "research_agent",
        "description": (
            "Delegate a research task to a specialist sub-agent. Use this when you "
            "need factual background, context, or a broad overview of a topic."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "The topic or question to research.",
                }
            },
            "required": ["topic"],
        },
    },
    {
        "name": "code_agent",
        "description": (
            "Delegate a coding task to a specialist sub-agent. Use this when you "
            "need code written, reviewed, or explained."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear description of the coding task.",
                },
                "context": {
                    "type": "string",
                    "description": "Optional background or prior research to inform the code.",
                },
            },
            "required": ["task"],
        },
    },
    {
        "name": "analysis_agent",
        "description": (
            "Delegate an analytical question to a specialist sub-agent. Use this "
            "when you have gathered data or findings that need structured reasoning."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "The data, findings, or text to analyse.",
                },
                "question": {
                    "type": "string",
                    "description": "The specific question to answer from the data.",
                },
            },
            "required": ["data", "question"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool dispatcher
# ---------------------------------------------------------------------------

def dispatch_tool(name: str, tool_input: dict) -> str:
    if name == "research_agent":
        return run_research_agent(tool_input["topic"])
    if name == "code_agent":
        return run_code_agent(
            tool_input["task"], tool_input.get("context", "")
        )
    if name == "analysis_agent":
        return run_analysis_agent(tool_input["data"], tool_input["question"])
    return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# Chief agent loop
# ---------------------------------------------------------------------------

CHIEF_SYSTEM = """You are the Chief Agent — a senior orchestrator responsible for \
completing complex, multi-step goals by delegating to specialist sub-agents.

Your responsibilities:
1. Decompose the user's goal into sub-tasks.
2. Delegate each sub-task to the appropriate specialist tool.
3. Synthesise the results into a coherent final answer.

Always use tools for research, coding, and analysis rather than answering \
from memory. After all sub-tasks are done, produce a clear, consolidated \
response for the user."""


def run_chief_agent(goal: str, verbose: bool = True) -> str:
    """
    Run the chief orchestrator on a high-level goal.
    Returns the final synthesised answer.
    """
    messages: list[anthropic.types.MessageParam] = [
        {"role": "user", "content": goal}
    ]

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=8192,
            thinking={"type": "adaptive"},
            system=CHIEF_SYSTEM,
            tools=TOOLS,
            messages=messages,
        )

        # Collect any text the chief emitted this turn
        for block in response.content:
            if block.type == "text" and verbose and block.text.strip():
                print(f"[chief] {block.text.strip()}\n")

        # Done — no more tool calls
        if response.stop_reason == "end_turn":
            final = next(
                (b.text for b in response.content if b.type == "text"), ""
            )
            return final

        # Chief wants to call tools — execute them
        if response.stop_reason == "tool_use":
            # Append chief's turn (includes tool_use blocks)
            messages.append({"role": "assistant", "content": response.content})

            # Execute every requested tool and collect results
            tool_results: list[anthropic.types.ToolResultBlockParam] = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                if verbose:
                    print(
                        f"[chief → {block.name}] "
                        f"{json.dumps(block.input, ensure_ascii=False)}\n"
                    )
                result = dispatch_tool(block.name, block.input)
                if verbose:
                    preview = result[:200] + ("…" if len(result) > 200 else "")
                    print(f"[{block.name} result] {preview}\n")
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    }
                )

            messages.append({"role": "user", "content": tool_results})
            continue

        # Unexpected stop reason — surface it
        break

    return "[chief agent stopped unexpectedly]"


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    DEMO_GOAL = (
        "I want to build a simple Python script that fetches the current "
        "Bitcoin price from a public API and prints it. "
        "Research which free APIs are available, then write the script, "
        "and finally analyse whether the chosen approach has any limitations."
    )

    print("=" * 60)
    print("GOAL:", DEMO_GOAL)
    print("=" * 60, "\n")

    answer = run_chief_agent(DEMO_GOAL, verbose=True)

    print("=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(answer)
