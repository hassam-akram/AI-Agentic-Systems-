from __future__ import annotations

import argparse
import json
import operator
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


# Load variables from .env file
load_dotenv()


# This is the shared memory/state of our graph.
class EssayState(TypedDict, total=False):
    topic: str
    essay: str
    feedback: str
    score: int
    iteration: int

    # operator.add means every node can add logs instead of replacing old logs.
    iteration_logs: Annotated[list[str], operator.add]


def current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_llm() -> ChatGroq:
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    return ChatGroq(
        model=model,
        temperature=0.3,
        max_retries=2,
    )


llm = get_llm()


def call_llm(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke(
        [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
    )

    return response.content


def extract_json(text: str) -> dict[str, Any]:
    """
    The critic should return JSON.
    This function makes JSON parsing a little safer.
    """

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Sometimes LLMs wrap JSON inside ```json ... ```
    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "score": 0,
        "feedback": "Could not parse critic response. Please improve the essay clearly.",
    }


def writer_node(state: EssayState) -> EssayState:
    """
    Writer node:
    - First time: writes a fresh essay.
    - Next times: improves the essay using critic feedback.
    """

    topic = state["topic"]
    previous_essay = state.get("essay", "")
    feedback = state.get("feedback", "")
    iteration = state.get("iteration", 0) + 1

    if iteration == 1:
        user_prompt = f"""
Write a clear essay on this topic:

Topic:
{topic}

Requirements:
- Simple English
- Good introduction
- Good body paragraphs
- Good conclusion
- Around 350 to 500 words
"""
    else:
        user_prompt = f"""
Improve the essay using the critic feedback.

Topic:
{topic}

Previous Essay:
{previous_essay}

Critic Feedback:
{feedback}

Requirements:
- Fix the weak points
- Make the essay clearer
- Keep simple English
- Keep a proper essay structure
"""

    essay = call_llm(
        system_prompt="You are a helpful essay writer. Write simple, clear, and human-like essays.",
        user_prompt=user_prompt,
    )

    print("\n" + "=" * 70)
    print(f"DRAFT {iteration}")
    print("=" * 70)
    print(essay)

    log = f"""
[{current_time()}] ITERATION {iteration} - WRITER

Draft:
{essay}
""".strip()

    return {
        "essay": essay,
        "iteration": iteration,
        "iteration_logs": [log],
    }


def critic_node(state: EssayState) -> EssayState:
    """
    Critic node:
    - Reads the essay.
    - Gives score out of 10.
    - Gives feedback.
    """

    essay = state["essay"]

    critic_response = call_llm(
        system_prompt="You are a strict but fair essay critic.",
        user_prompt=f"""
Critique this essay.

Return ONLY valid JSON in this exact format:

{{
  "score": 8,
  "feedback": "Your feedback here"
}}

Rules:
- score must be an integer from 0 to 10
- if essay is weak, give clear improvement advice
- if essay is good, say why it is good

Essay:
{essay}
""",
    )

    parsed = extract_json(critic_response)

    score = int(parsed.get("score", 0))
    feedback = str(parsed.get("feedback", "No feedback provided."))

    # Keep score inside 0 to 10
    score = max(0, min(score, 10))

    print("\n" + "-" * 70)
    print(f"SCORE: {score}/10")
    print("FEEDBACK:")
    print(feedback)
    print("-" * 70)

    log = f"""
[{current_time()}] ITERATION {state["iteration"]} - CRITIC

Score:
{score}/10

Feedback:
{feedback}
""".strip()

    return {
        "score": score,
        "feedback": feedback,
        "iteration_logs": [log],
    }


def should_continue(state: EssayState):
    """
    Conditional router:
    - If score is 7 or above, stop.
    - If 5 iterations are completed, stop.
    - Otherwise, go back to writer node.
    """

    score = state.get("score", 0)
    iteration = state.get("iteration", 0)

    if score >= 7:
        print("\nEssay accepted. Score is 7 or above.")
        return END

    if iteration >= 5:
        print("\nLoop stopped. Maximum 5 iterations reached.")
        return END

    print("\nScore is below 7. Sending essay back to writer...\n")
    return "writer"


def build_graph():
    builder = StateGraph(EssayState)

    # Add nodes
    builder.add_node("writer", writer_node)
    builder.add_node("critic", critic_node)

    # First node
    builder.add_edge(START, "writer")

    # After writer, critic will check the essay
    builder.add_edge("writer", "critic")

    # After critic, conditional router decides:
    # END or back to writer
    builder.add_conditional_edges("critic", should_continue)

    return builder.compile()


def make_log_file_path() -> Path:
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return logs_dir / f"essay_writer_{timestamp}.txt"


def save_final_log(final_state: EssayState) -> Path:
    log_file = make_log_file_path()

    final_text = f"""
SELF-CORRECTING ESSAY WRITER LOG


Generated At:
{current_time()}

Topic:
{final_state["topic"]}

Final Score:
{final_state.get("score", 0)}/10

Final Feedback:
{final_state.get("feedback", "")}


FINAL ACCEPTED ESSAY


{final_state.get("essay", "")}


ALL ITERATION LOGS


{chr(10).join(final_state.get("iteration_logs", []))}
""".strip()

    log_file.write_text(final_text, encoding="utf-8")
    return log_file


def run() -> None:
    topic = input("Enter essay topic: ").strip()

    if not topic:
        print("Topic cannot be empty.")
        return

    graph = build_graph()

    initial_state: EssayState = {
        "topic": topic,
        "essay": "",
        "feedback": "",
        "score": 0,
        "iteration": 0,
        "iteration_logs": [],
    }

    print("\nStarting self-correcting essay writer...")

    # recursion_limit is extra safety for loops.
    final_state = graph.invoke(
        initial_state,
        config={"recursion_limit": 20},
    )

    log_file = save_final_log(final_state)

    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)
    print(f"Topic: {final_state['topic']}")
    print(f"Final Score: {final_state.get('score', 0)}/10")
    print(f"Total Iterations: {final_state.get('iteration', 0)}")
    print(f"Log saved to: {log_file}")


if __name__ == "__main__":
    run()