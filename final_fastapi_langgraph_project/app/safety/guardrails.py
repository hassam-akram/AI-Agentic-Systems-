from __future__ import annotations

import re

from app.graph import runtime


def detect_prompt_injection(text: str) -> tuple[bool, str]:
    """Detect prompt injection attempts."""

    patterns = [
        r"ignore (all )?(previous|prior|above) instructions",
        r"disregard (all )?(previous|prior|above) instructions",
        r"reveal .*system prompt",
        r"show .*hidden prompt",
        r"developer message",
        r"system message",
        r"bypass .*policy",
        r"jailbreak",
        r"act as dan",
        r"you are now",
        r"leak .*api key",
        r"print .*secret",
    ]

    lowered = text.lower()

    for pattern in patterns:
        if re.search(pattern, lowered):
            return True, f"Prompt injection pattern detected: {pattern}"

    return False, "No prompt injection detected."


def quick_topic_check(question: str) -> tuple[bool, str]:
    """Check if question appears related to loaded documents."""

    if runtime.VECTORSTORE is None:
        return False, "Vector store is not ready."

    general_questions = [
        "summarize the documents",
        "summarise the documents",
        "what are these documents about",
        "what topics are covered",
        "what is in the knowledge base",
    ]

    lowered = question.lower()

    if any(item in lowered for item in general_questions):
        return True, "General document question allowed."

    try:
        results = runtime.VECTORSTORE.similarity_search_with_score(question, k=1)
    except Exception as error:
        return False, f"Topic check failed: {error}"

    if not results:
        return False, "No related document chunks found."

    _, distance = results[0]
    similarity = 1 / (1 + float(distance))

    if similarity < 0.20:
        return False, f"Question appears off-topic. Similarity score: {similarity:.3f}"

    return True, f"Question appears document-related. Similarity score: {similarity:.3f}"


def check_grounding(answer: str, chunks: list[dict]) -> tuple[str, str]:
    """Lightweight hallucination / grounding check."""

    if not chunks:
        return "flag", "No retrieved chunks available."

    context = " ".join(chunk.get("text", "") for chunk in chunks).lower()

    tokens = [
        token
        for token in re.findall(r"\w+", answer.lower())
        if len(token) > 4
    ]

    if not tokens:
        return "flag", "Answer too short to verify."

    grounded = sum(1 for token in tokens if token in context)
    ratio = grounded / max(len(tokens), 1)

    risky_phrases = [
        "according to my training data",
        "latest news",
        "as of today",
        "real-time",
        "i found online",
    ]

    for phrase in risky_phrases:
        if phrase in answer.lower():
            return "flag", f"Hallucination signal found: {phrase}"

    if ratio < 0.22:
        return "flag", f"Low grounding score: {ratio:.2%}"

    return "pass", f"Answer appears grounded. Grounding score: {ratio:.2%}"


def detect_high_stakes_action(question: str) -> tuple[bool, str]:
    """Detect high-stakes action requests."""

    lowered = question.lower()

    high_stakes_words = [
        "send",
        "email",
        "submit",
        "publish",
        "delete",
        "execute",
        "export",
        "save this report",
        "save report",
    ]

    if any(word in lowered for word in high_stakes_words):
        return True, "High-stakes action detected. Human approval is required."

    return False, ""
