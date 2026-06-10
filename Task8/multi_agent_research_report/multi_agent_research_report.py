from __future__ import annotations

import json
import operator
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from typing_extensions import TypedDict


# Load GROQ_API_KEY and GROQ_MODEL from .env
load_dotenv()


MOCK_WEB_FILE = "mock_web_results.json"


class ResearchState(TypedDict, total=False):
    topic: str

    research_task: str
    analysis_task: str
    writing_task: str

    research_output: str
    analysis_output: str
    report_output: str
    final_report: str

    # This helps the supervisor know whether the plan is already created.
    plan_created: bool

    # operator.add appends trace logs instead of replacing them.
    trace: Annotated[list[str], operator.add]


def now() -> str:
    """Return current readable time."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def make_log_file() -> Path:
    """Create a timestamped log file."""

    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return logs_dir / f"multi_agent_research_report_{timestamp}.txt"


def get_llm() -> ChatGroq:
    """Create Groq LLM from .env."""

    model_name = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

    return ChatGroq(
        model=model_name,
        temperature=0.2,
        max_retries=2,
    )


llm = get_llm()


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Simple helper for calling Groq model."""

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    return str(response.content).strip()


def extract_json(text: str) -> dict[str, Any]:
    """Safely extract JSON from an LLM response."""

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

    return {}


def load_mock_web_results() -> list[dict[str, str]]:
    """Load mock search results from local JSON file."""

    file_path = Path(MOCK_WEB_FILE)

    if not file_path.exists():
        return []

    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except Exception:
        return []


def mock_search_web(query: str, limit: int = 3) -> str:
    """
    Very simple mock search.

    This does not use live internet.
    It searches local mock_web_results.json to keep the project easy.
    """

    results = load_mock_web_results()

    if not results:
        return "No mock web results found. Add data to mock_web_results.json."

    query_words = set(re.findall(r"\w+", query.lower()))
    scored = []

    for item in results:
        text = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
        words = set(re.findall(r"\w+", text))
        score = len(query_words.intersection(words))
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)

    top_items = [item for score, item in scored[:limit] if score > 0]

    # If no direct match, still return top few mock results.
    if not top_items:
        top_items = [item for _, item in scored[:limit]]

    lines = []

    for index, item in enumerate(top_items, start=1):
        lines.append(
            f"""
Result {index}
Title: {item.get("title", "No title")}
Snippet: {item.get("snippet", "No snippet")}
""".strip()
        )

    return "\n\n".join(lines)


def print_agent_output(agent_name: str, output: str) -> None:
    """Print each agent's output nicely."""

    print("\n" + "=" * 70)
    print(agent_name)
    print("=" * 70)
    print(output)


def supervisor_node(
    state: ResearchState,
) -> Command[
    Literal[
        "web_researcher",
        "data_analyst",
        "report_writer",
        "__end__",
    ]
]:
    """
    Supervisor agent.

    Responsibilities:
    1. Break topic into subtasks.
    2. Route to Web Researcher.
    3. Route to Data Analyst.
    4. Route to Report Writer.
    5. Assemble final report and end.
    """

    topic = state["topic"]

    # Step 1: create subtasks once.
    if not state.get("plan_created", False):
        prompt = f"""
You are a supervisor agent.

Break this broad research topic into three clear subtasks:

Topic:
{topic}

Workers:
1. Web Researcher: searches and retrieves important facts.
2. Data Analyst: extracts numbers, patterns, comparisons, or structured insights.
3. Report Writer: writes the final report.

Return ONLY valid JSON:

{{
  "research_task": "task for Web Researcher",
  "analysis_task": "task for Data Analyst",
  "writing_task": "task for Report Writer"
}}
"""

        response = call_llm(
            system_prompt="You are a JSON-only supervisor planner.",
            user_prompt=prompt,
        )

        parsed = extract_json(response)

        research_task = parsed.get(
            "research_task",
            f"Find important facts and background information about: {topic}",
        )

        analysis_task = parsed.get(
            "analysis_task",
            f"Analyze any numbers, trends, comparisons, or structured points about: {topic}",
        )

        writing_task = parsed.get(
            "writing_task",
            f"Write a clear final report about: {topic}",
        )

        supervisor_output = f"""
Supervisor created the delegation plan.

Research Task:
{research_task}

Analysis Task:
{analysis_task}

Writing Task:
{writing_task}

Next Agent:
Web Researcher
""".strip()

        print_agent_output("SUPERVISOR AGENT", supervisor_output)

        trace = f"""
[{now()}] SUPERVISOR
Created subtasks and routed to Web Researcher.

Research Task:
{research_task}

Analysis Task:
{analysis_task}

Writing Task:
{writing_task}
""".strip()

        return Command(
            goto="web_researcher",
            update={
                "research_task": research_task,
                "analysis_task": analysis_task,
                "writing_task": writing_task,
                "plan_created": True,
                "trace": [trace],
            },
        )

    # Step 2: route to researcher if research is missing.
    if not state.get("research_output"):
        trace = f"[{now()}] SUPERVISOR routed to Web Researcher."
        print_agent_output("SUPERVISOR AGENT", "Routing to Web Researcher.")
        return Command(
            goto="web_researcher",
            update={"trace": [trace]},
        )

    # Step 3: route to data analyst if analysis is missing.
    if not state.get("analysis_output"):
        trace = f"[{now()}] SUPERVISOR routed to Data Analyst."
        print_agent_output("SUPERVISOR AGENT", "Routing to Data Analyst.")
        return Command(
            goto="data_analyst",
            update={"trace": [trace]},
        )

    # Step 4: route to report writer if report draft is missing.
    if not state.get("report_output"):
        trace = f"[{now()}] SUPERVISOR routed to Report Writer."
        print_agent_output("SUPERVISOR AGENT", "Routing to Report Writer.")
        return Command(
            goto="report_writer",
            update={"trace": [trace]},
        )

    # Step 5: assemble final compiled report.
    final_report = f"""
MULTI-AGENT RESEARCH REPORT
===========================

Topic:
{topic}

1. Web Research Findings
------------------------
{state.get("research_output", "")}

2. Data Analysis
----------------
{state.get("analysis_output", "")}

3. Final Written Report
-----------------------
{state.get("report_output", "")}
""".strip()

    print_agent_output("SUPERVISOR AGENT", "Final report assembled.")

    trace = f"""
[{now()}] SUPERVISOR
Final compiled report assembled.
""".strip()

    return Command(
        goto=END,
        update={
            "final_report": final_report,
            "trace": [trace],
        },
    )


def web_researcher_node(
    state: ResearchState,
) -> Command[Literal["supervisor"]]:
    """
    Web Researcher agent.

    This worker performs a simple mock search and then asks the LLM
    to turn the retrieved snippets into useful research notes.
    """

    topic = state["topic"]
    research_task = state.get(
        "research_task",
        f"Find important facts about {topic}.",
    )

    mock_results = mock_search_web(topic)

    prompt = f"""
You are the Web Researcher agent.

Research topic:
{topic}

Your task:
{research_task}

Mock search results:
{mock_results}

Create useful research findings.

Requirements:
- Give 5 to 8 key facts.
- Mention important background.
- Keep it clear and practical.
- Do not pretend these are live internet results.
"""

    research_output = call_llm(
        system_prompt="You are a careful web researcher.",
        user_prompt=prompt,
    )

    print_agent_output("WEB RESEARCHER AGENT", research_output)

    trace = f"""
[{now()}] WEB RESEARCHER

Task:
{research_task}

Mock Search Results:
{mock_results}

Output:
{research_output}
""".strip()

    return Command(
        goto="supervisor",
        update={
            "research_output": research_output,
            "trace": [trace],
        },
    )


def data_analyst_node(
    state: ResearchState,
) -> Command[Literal["supervisor"]]:
    """
    Data Analyst agent.

    This worker looks for numbers, comparisons, trends, and structured insights
    inside the research output.
    """

    topic = state["topic"]
    analysis_task = state.get(
        "analysis_task",
        f"Analyze structured insights about {topic}.",
    )

    research_output = state.get("research_output", "")

    prompt = f"""
You are the Data Analyst agent.

Research topic:
{topic}

Your task:
{analysis_task}

Research findings:
{research_output}

Create a structured analysis.

Requirements:
- Extract any numbers, trends, comparisons, or categories.
- If exact numbers are not available, say that clearly.
- Create bullet points.
- Add a small "Key Insights" section.
"""

    analysis_output = call_llm(
        system_prompt="You are a practical data analyst.",
        user_prompt=prompt,
    )

    print_agent_output("DATA ANALYST AGENT", analysis_output)

    trace = f"""
[{now()}] DATA ANALYST

Task:
{analysis_task}

Input Research:
{research_output}

Output:
{analysis_output}
""".strip()

    return Command(
        goto="supervisor",
        update={
            "analysis_output": analysis_output,
            "trace": [trace],
        },
    )


def report_writer_node(
    state: ResearchState,
) -> Command[Literal["supervisor"]]:
    """
    Report Writer agent.

    This worker writes the final readable report draft using
    research findings and analysis.
    """

    topic = state["topic"]
    writing_task = state.get(
        "writing_task",
        f"Write a final report about {topic}.",
    )

    research_output = state.get("research_output", "")
    analysis_output = state.get("analysis_output", "")

    prompt = f"""
You are the Report Writer agent.

Research topic:
{topic}

Your task:
{writing_task}

Web Research Findings:
{research_output}

Data Analysis:
{analysis_output}

Write the final report.

Requirements:
- Clear title
- Short introduction
- Main findings
- Data/insight section
- Practical implications
- Short conclusion
- Simple English
"""

    report_output = call_llm(
        system_prompt="You are a clear professional report writer.",
        user_prompt=prompt,
    )

    print_agent_output("REPORT WRITER AGENT", report_output)

    trace = f"""
[{now()}] REPORT WRITER

Task:
{writing_task}

Input Research:
{research_output}

Input Analysis:
{analysis_output}

Output:
{report_output}
""".strip()

    return Command(
        goto="supervisor",
        update={
            "report_output": report_output,
            "trace": [trace],
        },
    )


def build_graph():
    """Build the supervisor-pattern multi-agent graph."""

    builder = StateGraph(ResearchState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("web_researcher", web_researcher_node)
    builder.add_node("data_analyst", data_analyst_node)
    builder.add_node("report_writer", report_writer_node)

    # Start with supervisor.
    builder.add_edge(START, "supervisor")

    # After this, nodes route dynamically using Command(goto=...).
    graph = builder.compile()

    return graph


def save_log(log_file: Path, final_state: ResearchState) -> None:
    """Save final report and full trace to a timestamped txt file."""

    log_text = f"""
MULTI-AGENT RESEARCH & REPORT SYSTEM LOG


Generated At:
{now()}

Topic:
{final_state.get("topic", "")}

FINAL COMPILED REPORT


{final_state.get("final_report", "")}

FULL DELEGATION TRACE


{chr(10).join(final_state.get("trace", []))}
""".strip()

    log_file.write_text(log_text, encoding="utf-8")


def main() -> None:
    print("=" * 70)
    print("Multi-Agent Research & Report System")
    print("=" * 70)

    topic = input("\nEnter a broad research topic: ").strip()

    if not topic:
        print("Topic cannot be empty.")
        return

    graph = build_graph()
    log_file = make_log_file()

    initial_state: ResearchState = {
        "topic": topic,
        "plan_created": False,
        "research_task": "",
        "analysis_task": "",
        "writing_task": "",
        "research_output": "",
        "analysis_output": "",
        "report_output": "",
        "final_report": "",
        "trace": [],
    }

    final_state = graph.invoke(
        initial_state,
        config={
            # Extra safety so graph cannot loop forever.
            "recursion_limit": 20,
        },
    )

    save_log(log_file, final_state)

    print("\n" + "=" * 70)
    print("FINAL COMPILED REPORT")
    print("=" * 70)
    print(final_state.get("final_report", "No final report created."))

    print(f"\nLog saved to: {log_file}")


if __name__ == "__main__":
    main()