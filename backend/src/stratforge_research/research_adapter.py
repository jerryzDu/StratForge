"""Versioned model messages and a local human-in-the-loop adapter. No credentials."""

import json
from typing import Protocol


class ModelAdapter(Protocol):
    def next_action(self, context: dict, tools: dict) -> dict:
        """Return exactly one tool and arguments object."""
        ...


def model_request(context: dict, tools: dict) -> dict:
    """Detach the transport document from execution state before dispatch."""
    packet = {"version": 1, "context": context, "tools": tools}
    return json.loads(json.dumps(packet, allow_nan=False))


class InteractiveModel:
    """A trusted human may inspect, accept or replace a suggested JSON request."""

    def __init__(self, suggested: ModelAdapter):
        self.suggested = suggested

    def next_action(self, context, tools):
        packet = model_request(context, tools)
        suggested = self.suggested.next_action(packet["context"], packet["tools"])
        print(json.dumps({"request": packet, "suggestion": suggested}, indent=2, allow_nan=False))
        try:
            reply = input("Enter to accept, JSON to replace, or q to stop > ").strip()
        except (EOFError, KeyboardInterrupt):
            reply = "q"
        if not reply:
            return suggested
        if reply == "q":
            return {"tool": "finish", "arguments": {"reason": "review_required"}}
        if len(reply) > 16384:
            return None
        try:
            return json.loads(reply)
        except (ValueError, RecursionError):
            return None
