from __future__ import annotations

import asyncio
import json
import operator
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


# Load credentials and settings from .env
load_dotenv()


MAX_TOOL_STEPS = 6


class ResearchState(TypedDict, total=False):
    question: str
    scratchpad: str

    action: str
    action_input: dict[str, Any]

    final_answer: str
    steps: int

    # operator.add keeps appending logs instead of replacing them.
    trace: Annotated[list[str], operator.add]


def make_log_file() -> Path:
    """Create timestamped log file."""

    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return logs_dir / f"mcp_research_trace_{timestamp}.txt"


def write_log(log_file: Path, text: str) -> None:
    """Append text to log file."""

    with log_file.open("a", encoding="utf-8") as file:
        file.write(text + "\n")


def now() -> str:
    """Current readable time."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_model() -> ChatGroq:
    """Create Groq model from .env."""

    model_name = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

    return ChatGroq(
        model=model_name,
        temperature=0,
        max_retries=2,
    )


llm = get_model()


def extract_json(text: str) -> dict[str, Any]:
    """
    Extract JSON safely from LLM response.

    The LLM is asked to return only JSON, but this function also handles
    accidental markdown fences.
    """

    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Handle ```json { ... } ```
    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "action": "final_answer",
        "final_answer": "I could not parse my planning response correctly.",
        "action_input": {},
    }


def normalize_action(action: str) -> str:
    """Normalize similar tool names."""

    action = action.strip()

    aliases = {
        "search": "search_web",
        "web_search": "search_web",
        "search_tool": "search_web",
        "file": "read_file",
        "read": "read_file",
        "file_read": "read_file",
        "final": "final_answer",
        "answer": "final_answer",
    }

    return aliases.get(action, action)


def prepare_action_input(
    action: str,
    action_input: Any,
    question: str,
) -> dict[str, Any]:
    """Make sure tool arguments are in correct dictionary format."""

    if isinstance(action_input, dict):
        prepared = action_input
    elif isinstance(action_input, str):
        if action == "search_web":
            prepared = {"query": action_input}
        elif action == "read_file":
            prepared = {"path": action_input}
        else:
            prepared = {}
    else:
        prepared = {}

    if action == "search_web" and "query" not in prepared:
        prepared["query"] = question

    if action == "read_file" and "path" not in prepared:
        prepared["path"] = "langgraph_notes.txt"

    return prepared


def build_graph(tools_by_name: dict[str, Any], log_file: Path):
    """
    Build a simple ReAct-style LangGraph.

    Flow:
    planner -> tool_executor -> planner -> ... -> END
    """

    async def planner_node(state: ResearchState) -> ResearchState:
        """
        Planner node:
        Decides whether to call a tool or produce final answer.
        """

        question = state["question"]
        scratchpad = state.get("scratchpad", "")
        steps = state.get("steps", 0)

        available_tools = ", ".join(tools_by_name.keys())

        # Safety cap so graph cannot loop forever.
        if steps >= MAX_TOOL_STEPS:
            prompt = f"""
You are a research agent.

The maximum number of tool steps has been reached.
Use the information below to write the best final answer.

Question:
{question}

Tool observations:
{scratchpad}

Return ONLY valid JSON:

{{
  "action": "final_answer",
  "final_answer": "your final answer here",
  "action_input": {{}}
}}
"""
        else:
            prompt = f"""
You are a careful research agent.

Your job:
Answer the user's research question by deciding which MCP tool to use.

Available tools:
{available_tools}

Tool descriptions:
- search_web(query): Search mock web results from search_results.json.
- read_file(path): Read a local note file from allowed_files folder.
  Useful file names may include:
  - ai_notes.txt
  - langgraph_notes.txt

Rules:
1. Think step by step, but return ONLY JSON.
2. Do not write markdown.
3. Do not invent tool results.
4. If you need web-style information, use search_web.
5. If local notes may help, use read_file.
6. When you have enough information, use final_answer.
7. You may call tools in any order.
8. Do not call the same exact tool with the same exact input again.

User question:
{question}

Previous tool observations:
{scratchpad}

Return ONLY valid JSON in one of these formats:

For tool call:
{{
  "action": "search_web",
  "action_input": {{"query": "your search query"}},
  "final_answer": ""
}}

or:

{{
  "action": "read_file",
  "action_input": {{"path": "file_name.txt"}},
  "final_answer": ""
}}

For final answer:
{{
  "action": "final_answer",
  "action_input": {{}},
  "final_answer": "your final synthesized answer"
}}
"""

        response = await llm.ainvoke(
            [
                SystemMessage(content="You are a JSON-only research planner."),
                HumanMessage(content=prompt),
            ]
        )

        parsed = extract_json(str(response.content))

        action = normalize_action(str(parsed.get("action", "final_answer")))
        action_input = prepare_action_input(
            action=action,
            action_input=parsed.get("action_input", {}),
            question=question,
        )
        final_answer = str(parsed.get("final_answer", "")).strip()

        if action not in tools_by_name and action != "final_answer":
            final_answer = (
                f"I tried to call an unknown tool: {action}. "
                f"Available tools are: {available_tools}."
            )
            action = "final_answer"
            action_input = {}

        if action == "final_answer" and not final_answer:
            final_answer = "I do not have enough information to produce a final answer."

        planner_log = f"""
[{now()}] PLANNER DECISION
Action: {action}
Action Input: {action_input}
""".strip()

        write_log(log_file, planner_log)

        return {
            "action": action,
            "action_input": action_input,
            "final_answer": final_answer,
            "trace": [planner_log],
        }

    async def tool_executor_node(state: ResearchState) -> ResearchState:
        """
        Tool executor node:
        Runs the MCP tool selected by the planner.
        """

        action = state["action"]
        action_input = state.get("action_input", {})
        steps = state.get("steps", 0) + 1

        tool = tools_by_name.get(action)

        if tool is None:
            result = f"Tool not found: {action}"
        else:
            try:
                result = await tool.ainvoke(action_input)
            except Exception as error:
                result = f"Tool execution error: {error}"

        tool_call_text = f"""
TOOL CALL
Tool: {action}
Args: {action_input}
""".strip()

        tool_result_text = f"""
TOOL RESULT
Tool: {action}
Result:
{result}
""".strip()

        print("\n" + tool_call_text)
        print("\n" + tool_result_text)

        write_log(log_file, tool_call_text)
        write_log(log_file, tool_result_text)

        old_scratchpad = state.get("scratchpad", "")

        new_observation = f"""
Step {steps}
Tool: {action}
Args: {action_input}
Result:
{result}
""".strip()

        new_scratchpad = old_scratchpad + "\n\n" + new_observation

        return {
            "scratchpad": new_scratchpad.strip(),
            "steps": steps,
            "trace": [tool_call_text, tool_result_text],
        }

    def route_after_planner(state: ResearchState):
        """
        Conditional edge:
        If planner says final_answer, stop.
        Otherwise go to tool executor.
        """

        if state.get("action") == "final_answer":
            return END

        return "tool_executor"

    builder = StateGraph(ResearchState)

    builder.add_node("planner", planner_node)
    builder.add_node("tool_executor", tool_executor_node)

    builder.add_edge(START, "planner")

    builder.add_conditional_edges(
        "planner",
        route_after_planner,
    )

    builder.add_edge("tool_executor", "planner")

    return builder.compile()


async def main() -> None:
    print("=" * 70)
    print("MCP-Powered Research Agent")
    print("=" * 70)

    question = input("\nEnter your research question: ").strip()

    if not question:
        print("Question cannot be empty.")
        return

    log_file = make_log_file()

    write_log(log_file, "MCP-POWERED RESEARCH AGENT TRACE")
    write_log(log_file, "=" * 80)
    write_log(log_file, f"Started at: {now()}")
    write_log(log_file, f"Research question: {question}")
    write_log(log_file, "=" * 80)

    root_dir = Path(__file__).parent.resolve()
    python_executable = sys.executable

    search_server_path = str(root_dir / "search_server.py")
    file_server_path = str(root_dir / "file_server.py")

    # MultiServerMCPClient starts both MCP servers as local subprocesses.
    client = MultiServerMCPClient(
        {
            "search": {
                "command": python_executable,
                "args": [search_server_path],
                "transport": "stdio",
            },
            "files": {
                "command": python_executable,
                "args": [file_server_path],
                "transport": "stdio",
            },
        }
    )

    tools = await client.get_tools()
    tools_by_name = {tool.name: tool for tool in tools}

    print("\nLoaded MCP tools:")
    write_log(log_file, "\nLoaded MCP tools:")

    for tool in tools:
        print(f"- {tool.name}")
        write_log(log_file, f"- {tool.name}")

    graph = build_graph(
        tools_by_name=tools_by_name,
        log_file=log_file,
    )

    print("\nAgent is researching...")
    print("-" * 70)

    initial_state: ResearchState = {
        "question": question,
        "scratchpad": "",
        "steps": 0,
        "trace": [],
    }

    try:
        final_state = await graph.ainvoke(
            initial_state,
            config={"recursion_limit": 30},
        )

    except Exception as error:
        error_text = f"\nERROR:\n{error}"
        print(error_text)
        write_log(log_file, error_text)
        return

    final_answer = final_state.get("final_answer", "No final answer found.")

    print("\n" + "=" * 70)
    print("FINAL SYNTHESISED ANSWER")
    print("=" * 70)
    print(final_answer)

    write_log(log_file, "\nFINAL SYNTHESISED ANSWER")
    write_log(log_file, "=" * 80)
    write_log(log_file, final_answer)

    print(f"\nTrace log saved to: {log_file}")


if __name__ == "__main__":
    asyncio.run(main())