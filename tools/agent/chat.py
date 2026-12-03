"""Run a gufo HTTP conversation with optional local history search.

Agent callers can use Conversation to retain Chat Completions message objects,
including assistant tool calls and tool outputs, between requests.
"""

import argparse
from collections import defaultdict
import json
import os
import re
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


Message = dict[str, Any]
_TERMS = re.compile(r"[^\W_]+", re.UNICODE)
_ROLES = {"system", "developer", "user", "assistant", "tool"}


def _terms(text: str) -> set[str]:
    return set(_TERMS.findall(text.casefold()))


def _encode(message: Message) -> str:
    role = message.get("role") if isinstance(message, dict) else None
    if not isinstance(role, str) or role not in _ROLES:
        raise ValueError("Expected a Chat Completions message with a supported role")
    if "content" not in message and (
        role != "assistant" or not message.get("tool_calls")
    ):
        raise ValueError("Expected message content or assistant tool calls")
    return json.dumps(message, ensure_ascii=False, allow_nan=False)


class Conversation:
    """Keep confirmed messages and a session-local index of their text."""

    def __init__(self, *, index_history: bool):
        self._messages: list[str] = []
        self._index: dict[str, set[int]] | None = (
            defaultdict(set) if index_history else None
        )

    def append(self, *messages: Message) -> None:
        """Commit messages in order after the caller confirms the turn."""
        encoded = [_encode(message) for message in messages]
        for message in encoded:
            if self._index is not None:
                content = json.loads(message).get("content")
                parts = [content] if isinstance(content, str) else []
                if isinstance(content, list):
                    parts = [
                        part["text"]
                        for part in content
                        if isinstance(part, dict)
                        and part.get("type") == "text"
                        and isinstance(part.get("text"), str)
                    ]
                for term in _terms(" ".join(parts)):
                    self._index[term].add(len(self._messages))
            self._messages.append(message)

    def messages(self, *pending: Message) -> list[Message]:
        """Return a detached request history, optionally followed by pending messages."""
        return [json.loads(message) for message in self._messages] + [
            json.loads(_encode(message)) for message in pending
        ]

    def search(self, query: str, *, limit: int) -> list[tuple[int, Message]]:
        """Return recent messages containing every query term without changing history."""
        if self._index is None:
            raise ValueError("Enable append-only history to search the local index")
        terms = _terms(query)
        if not terms or limit < 1:
            raise ValueError("Enter search terms and a positive result limit")
        matches = set.intersection(*(self._index.get(term, set()) for term in terms))
        return [
            (position + 1, json.loads(self._messages[position]))
            for position in sorted(matches, reverse=True)[:limit]
        ]


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep the API key and conversation at the configured endpoint.
        return None


def _complete(endpoint: str, model: str, messages: list[Message]) -> Message:
    headers = {"Content-Type": "application/json"}
    if api_key := os.environ.get("GUFO_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(
        endpoint,
        data=json.dumps({"model": model, "messages": messages}).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with build_opener(_RejectRedirects()).open(request, timeout=600) as response:
        message = json.load(response)["choices"][0]["message"]
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("Expected an assistant response from gufo")
    return message


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions",
                        help="Chat Completions URL of the gufo server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--append-only-history", action=argparse.BooleanOptionalAction,
                        default=os.environ.get("GUFO_AGENT_APPEND_ONLY_HISTORY", "1") == "1",
                        help="Enable local /search without rewriting conversation history")
    args = parser.parse_args()
    history = Conversation(index_history=args.append_only_history)
    while True:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            return 0
        if line in {"/exit", "/quit"}:
            return 0
        if not line.strip():
            continue
        command, _, query = line.partition(" ")
        if args.append_only_history and command == "/search":
            try:
                matches = history.search(query, limit=5)
                if not matches:
                    print("No matching messages.")
                for position, message in matches:
                    print(f"{position} {message['role']}: {message['content']!r}")
            except ValueError as error:
                print(error, file=sys.stderr)
            continue
        user = {"role": "user", "content": line}
        try:
            assistant = _complete(args.endpoint, args.model, history.messages(user))
            if not isinstance(assistant.get("content"), str) or assistant.get("tool_calls"):
                raise ValueError("Interactive mode expects a text reply; agent callers handle tools")
            history.append(user, assistant)
        except HTTPError as error:
            print(f"gufo returned HTTP {error.code}: "
                  f"{error.read().decode('utf-8', errors='replace')}", file=sys.stderr)
            continue
        except (URLError, OSError, ValueError, TypeError, KeyError, IndexError) as error:
            print(f"gufo request failed: {error}", file=sys.stderr)
            continue
        print(assistant["content"])


if __name__ == "__main__":
    raise SystemExit(main())
