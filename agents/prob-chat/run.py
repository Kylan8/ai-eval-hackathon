"""prob-chat: send one {system, user} conversation to an OpenAI-compatible endpoint and save the reply.

The task instruction (problem statement) is a JSON object {"system": str, "user": str}. If it is not
JSON, the whole text is sent as the user message. The reply is written to answer.json in several
places so the separate verifier can find it whichever way the harness hands files across.
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT_DIRS = [Path("/logs/prob-chat"), Path("/logs/agent"), Path.cwd()]


def load_messages(text: str) -> list[dict]:
    try:
        data = json.loads(text)
        messages = []
        if data.get("system"):
            messages.append({"role": "system", "content": data["system"]})
        messages.append({"role": "user", "content": data["user"]})
        return messages
    except (ValueError, KeyError, AttributeError, TypeError):
        return [{"role": "user", "content": text}]


def chat(base_url: str, model: str, messages: list[dict], temperature: float, max_tokens: int) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    ).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    last_error = ""
    for attempt in range(8):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            last_error = f"HTTP {error.code}: {error.read()[:500].decode(errors='replace')}"
            if error.code not in (408, 409, 429) and error.code < 500:
                break
            retry_after = error.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(60, 2**attempt)
        except (urllib.error.URLError, TimeoutError) as error:
            last_error = f"{type(error).__name__}: {error}"
            delay = min(60, 2**attempt)
        print(f"attempt {attempt + 1} failed ({last_error}); retrying in {delay:.0f}s", file=sys.stderr)
        time.sleep(delay + random.random())
    raise RuntimeError(last_error)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("problem_statement_path", type=Path)
    parser.add_argument("task_id")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=16384)
    args = parser.parse_args()

    messages = load_messages(args.problem_statement_path.read_text())
    try:
        response = chat(args.base_url, args.model, messages, args.temperature, args.max_tokens)
        reply = response["choices"][0]["message"].get("content") or ""
    except Exception as error:  # noqa: BLE001 - report any failure to Valkyrie and exit nonzero
        error_path = os.environ.get("VALKYRIE_ERROR_PATH")
        if error_path:
            Path(error_path).write_text(f"AgentError: {str(error)[:1900]}\n")
        print(f"AgentError: {error}", file=sys.stderr)
        sys.exit(1)

    record = {
        "task_id": args.task_id,
        "model": args.model,
        "messages": messages,
        "reply": reply,
        "usage": response.get("usage"),
    }
    for out_dir in OUT_DIRS:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "answer.json").write_text(json.dumps(record, indent=2))
        except OSError:
            pass
    print(reply)


if __name__ == "__main__":
    main()
