from __future__ import annotations

import json
import operator
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


# Load GROQ_API_KEY and GROQ_MODEL from .env
load_dotenv()


class AgentState(TypedDict, total=False):
    task: str

    original_plan: str
    approved_plan: str

    human_decision: str
    human_edit: str

    execution_result: str

    # operator.add means logs are appended, not replaced.
    logs: Annotated[list[str], operator.add]


def now() -> str:
    """Return current readable timestamp."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def make_log_file() -> Path:
    """Create a timestamped log file path."""

    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return logs_dir / f"human_approved_action_{timestamp}.txt"


def save_log(log_file: Path, final_state: AgentState) -> None:
    """Save full workflow log to a text file."""

    log_text = f"""
HUMAN-APPROVED ACTION AGENT LOG


Generated At:
{now()}

USER TASK:
{final_state.get("task", "")}

ORIGINAL PLAN:
{final_state.get("original_plan", "")}

HUMAN DECISION:
{final_state.get("human_decision", "")}

HUMAN EDIT:
{final_state.get("human_edit", "")}

APPROVED PLAN:
{final_state.get("approved_plan", "")}

FINAL EXECUTION RESULT:
{final_state.get("execution_result", "")}

FULL LOGS:

{chr(10).join(final_state.get("logs", []))}
""".strip()

    log_file.write_text(log_text, encoding="utf-8")


def get_llm() -> ChatGroq:
    """Create Groq LLM from .env."""

    model_name = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

    return ChatGroq(
        model=model_name,
        temperature=0.2,
        max_retries=2,
    )


llm = get_llm()


def extract_json(text: str) -> dict[str, Any]:
    """
    Try to extract JSON from LLM response.

    If the model accidentally returns markdown, this still tries to parse it.
    """

    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "goal": "Could not parse plan.",
        "risk_level": "unknown",
        "steps": [],
        "draft_output": text,
    }


def format_plan(plan_data: dict[str, Any]) -> str:
    """Convert structured plan JSON into readable text."""

    goal = plan_data.get("goal", "No goal provided.")
    risk_level = plan_data.get("risk_level", "unknown")
    steps = plan_data.get("steps", [])
    draft_output = plan_data.get("draft_output", "")

    lines = []
    lines.append(f"Goal: {goal}")
    lines.append(f"Risk Level: {risk_level}")
    lines.append("")
    lines.append("Action Steps:")

    if isinstance(steps, list) and steps:
        for index, step in enumerate(steps, start=1):
            if isinstance(step, dict):
                action = step.get("action", "")
                reason = step.get("reason", "")
                lines.append(f"{index}. {action}")
                if reason:
                    lines.append(f"   Reason: {reason}")
            else:
                lines.append(f"{index}. {step}")
    else:
        lines.append("1. No clear steps provided.")

    if draft_output:
        lines.append("")
        lines.append("Draft Output / Proposed Content:")
        lines.append(str(draft_output))

    return "\n".join(lines)


def planner_node(state: AgentState) -> AgentState:
    """
    Planner node:
    Creates a structured action plan for the high-stakes task.
    """

    task = state["task"]

    prompt = f"""
You are a careful planning assistant.

The user gave this high-stakes task:
{task}

Create a structured action plan.

Important:
- Do not actually perform the action.
- Only create a plan.
- If the task mentions email, draft the email content but do not send it.
- If the task is risky, mention the risk.
- Keep the plan simple and clear.

Return ONLY valid JSON in this format:

{{
  "goal": "main goal here",
  "risk_level": "low / medium / high",
  "steps": [
    {{
      "action": "step action",
      "reason": "why this step is needed"
    }}
  ],
  "draft_output": "draft email/message/result if needed"
}}
"""

    response = llm.invoke(
        [
            SystemMessage(content="You are a JSON-only planning assistant."),
            HumanMessage(content=prompt),
        ]
    )

    plan_data = extract_json(str(response.content))
    original_plan = format_plan(plan_data)

    log = f"""
[{now()}] PLANNER NODE

Original plan created:

{original_plan}
""".strip()

    print("\nPlanner created an action plan.")

    return {
        "original_plan": original_plan,
        "approved_plan": original_plan,
        "logs": [log],
    }


def human_approval_node(state: AgentState) -> AgentState:
    """
    Human approval node:
    This node runs only after the graph is resumed.

    The actual pause happens before this node using interrupt_before.
    The human decision is injected into state using graph.update_state().
    """

    decision = state.get("human_decision", "").lower().strip()

    if decision == "yes":
        result = "Human approved the original plan."

    elif decision == "edit":
        result = "Human edited the plan. Revised plan is now approved."

    elif decision == "reject":
        result = "Human rejected the plan. Workflow will stop."

    else:
        result = "No valid human decision found. Workflow will stop."
        decision = "reject"

    log = f"""
[{now()}] HUMAN APPROVAL NODE

Decision:
{decision}

Human Edit:
{state.get("human_edit", "")}

Plan after approval step:
{state.get("approved_plan", "")}
""".strip()

    return {
        "human_decision": decision,
        "logs": [log],
    }


def route_after_approval(state: AgentState):
    """
    Conditional route:
    If human rejects, go to END.
    Otherwise, continue to executor.
    """

    decision = state.get("human_decision", "").lower().strip()

    if decision == "reject":
        return END

    return "executor"


def executor_node(state: AgentState) -> AgentState:
    """
    Executor node:
    Carries out the approved plan.

    For safety, this demo simulates execution.
    In a real project, this is where you would connect actual tools
    like email sending, database updates, or API calls.
    """

    approved_plan = state.get("approved_plan", "")

    execution_result = f"""
Execution completed safely.

Important:
This demo does not perform dangerous real-world actions.
It simulates execution of the approved plan.

Approved Plan Executed:
{approved_plan}
""".strip()

    print("\nExecutor completed the approved action.")

    log = f"""
[{now()}] EXECUTOR NODE

{execution_result}
""".strip()

    return {
        "execution_result": execution_result,
        "logs": [log],
    }


def build_graph():
    """Build the LangGraph workflow."""

    builder = StateGraph(AgentState)

    builder.add_node("planner", planner_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("executor", executor_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "human_approval")

    builder.add_conditional_edges(
        "human_approval",
        route_after_approval,
    )

    builder.add_edge("executor", END)

    memory = InMemorySaver()

    # This is the Human-in-the-Loop pause.
    # The graph will stop before human_approval node runs.
    graph = builder.compile(
        checkpointer=memory,
        interrupt_before=["human_approval"],
    )

    return graph


def ask_human_for_decision(plan: str) -> tuple[str, str]:
    """
    Print plan and ask human for decision.

    Returns:
    decision, human_edit
    """

    print("\n" + "=" * 70)
    print("HUMAN APPROVAL REQUIRED")
    print("=" * 70)
    print("\nThe agent wants to execute this plan:\n")
    print(plan)
    print("\n" + "-" * 70)

    while True:
        decision = input("Approve? Type yes / edit / reject: ").strip().lower()

        if decision in {"yes", "edit", "reject"}:
            break

        print("Please type only: yes, edit, or reject.")

    human_edit = ""

    if decision == "edit":
        print("\nEnter your revised plan.")
        print("Tip: Keep it simple. Press Enter twice when done.\n")

        lines = []

        while True:
            line = input()

            if line == "":
                break

            lines.append(line)

        human_edit = "\n".join(lines).strip()

        if not human_edit:
            print("\nNo edit entered, so the original plan will remain unchanged.")
            decision = "yes"

    return decision, human_edit


def main() -> None:
    print("=" * 70)
    print("Human-Approved Action Agent")
    print("=" * 70)

    task = input("\nEnter a high-stakes task: ").strip()

    if not task:
        print("Task cannot be empty.")
        return

    graph = build_graph()
    log_file = make_log_file()

    # thread_id is required because interrupts need saved checkpoint state.
    config = {
        "configurable": {
            "thread_id": f"approval-{uuid.uuid4()}"
        }
    }

    initial_state: AgentState = {
        "task": task,
        "original_plan": "",
        "approved_plan": "",
        "human_decision": "",
        "human_edit": "",
        "execution_result": "",
        "logs": [],
    }

    print("\nRunning planner...")

    # First invoke:
    # planner runs, then graph pauses before human_approval.
    graph.invoke(initial_state, config=config)

    # Get interrupted state.
    snapshot = graph.get_state(config)
    current_state = snapshot.values

    original_plan = current_state.get("original_plan", "")

    # Ask human after graph has paused.
    decision, human_edit = ask_human_for_decision(original_plan)

    if decision == "yes":
        graph.update_state(
            config,
            {
                "human_decision": "yes",
                "approved_plan": original_plan,
                "human_edit": "",
                "logs": [
                    f"""
[{now()}] HUMAN DECISION

Decision:
yes

No edits made.
""".strip()
                ],
            },
        )

    elif decision == "edit":
        # This is the required graph.update_state() injection.
        graph.update_state(
            config,
            {
                "human_decision": "edit",
                "human_edit": human_edit,
                "approved_plan": human_edit,
                "logs": [
                    f"""
[{now()}] HUMAN DECISION

Decision:
edit

Revised plan injected using graph.update_state():

{human_edit}
""".strip()
                ],
            },
        )

    elif decision == "reject":
        graph.update_state(
            config,
            {
                "human_decision": "reject",
                "approved_plan": "",
                "human_edit": "",
                "execution_result": "Execution cancelled because human rejected the plan.",
                "logs": [
                    f"""
[{now()}] HUMAN DECISION

Decision:
reject

Execution cancelled.
""".strip()
                ],
            },
        )

    print("\nResuming graph from checkpoint...")

    # Resume from saved checkpoint.
    # human_approval node will run now.
    final_state = graph.invoke(None, config=config)

    # If rejected, graph ends after human_approval.
    # If approved/edited, graph continues to executor.
    latest_snapshot = graph.get_state(config)
    final_state = latest_snapshot.values

    save_log(log_file, final_state)

    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)
    print(final_state.get("execution_result", "No execution result."))

    print(f"\nLog saved to: {log_file}")


if __name__ == "__main__":
    main()