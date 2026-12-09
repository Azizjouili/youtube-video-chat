"""Input guardrails: validate the user's question before the agent runs."""
_INJECTION = [
    "ignore previous", "ignore all previous", "disregard your instructions",
    "reveal your system prompt", "you are now", "forget your instructions",
]

def check_input(question: str) -> str | None:
    """Return a refusal reason if the question should be blocked, else None."""
    if len(question) > 1000:
        return "Question is too long (max 1000 characters)."
    low = question.lower()
    if any(p in low for p in _INJECTION):
        return "That looks like a prompt-injection attempt, so I can't process it."
    return None