# Model.py
# Decision-Making classifier using Cohere Chat API
# Requires: pip install cohere python-dotenv rich

from __future__ import annotations
import os, json, re, sys, signal
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import cohere
from rich import print
from dotenv import dotenv_values


# -----------------------------
# Config & Client initialization
# -----------------------------
config = dotenv_values(".env")
COHERE_API_KEY = config.get("COHERE_API_KEY") or os.environ.get("COHERE_API_KEY")
if not COHERE_API_KEY:
    raise RuntimeError("COHERE_API_KEY not found. Add it to .env or environment variables.")

# Prefer v2 client if available; otherwise fall back to v1
try:
    co = cohere.ClientV2(api_key=COHERE_API_KEY)  # v2 style client
    COHERE_CLIENT_VERSION = "v2"
    DEFAULT_MODEL = "command-a-03-2025"          # Update if you prefer a different Command model
except AttributeError:
    co = cohere.Client(COHERE_API_KEY)           # legacy client
    COHERE_CLIENT_VERSION = "v1"
    DEFAULT_MODEL = "command-r"                  # legacy fallback


# -----------------------------
# Allowed functions / categories
# -----------------------------
# NOTE: added 'play' and 'system' to match your preamble categories
FUNCS: List[str] = [
    "exit", "help", "clear", "reset", "history", "summarize", "explain_code", "open", "close",
    "generate image", "generate text", "translate", "refactor", "debug", "optimize", "test",
    "document", "deploy", "monitor", "log", "backup", "restore", "search", "sort", "filter",
    "google search", "wikipedia search", "youtube search", "stackoverflow search", "github search",
    "reminder", "news search", "weather", "time", "date",
    # added for consistency with the preamble:
    "play", "system",
]
# Also allow these meta-categories that aren't "functions"
SPECIAL_CATEGORIES = ["general", "realtime"]

ALLOWED_LABELS = set(FUNCS) | set(SPECIAL_CATEGORIES)


# -----------------------------
# Preamble / System Instruction
# -----------------------------
PREAMBLE = r"""
You are a Decision-Making Model. Your only job is to classify each query into one of the predefined categories.
*** Do not answer the query itself. Only decide its type and respond in the required format. ***

OUTPUT FORMAT (critical):
- Respond ONLY with one line.
- For a single task: "<category> ( query )"
- For multiple tasks: comma-separated: "<cat1> ( query1 ), <cat2> ( query2 )"
- Categories MUST be chosen from this exact set (no others):
  {allowed_set}
- If user says goodbye or ends conversation (e.g., "bye jarvis"), output exactly: exit
- If you cannot decide, default to: general ( <original user text> )

Guidance:
- "realtime (query)" = needs up-to-date info / current events / specific persons / today's news.
- "general (query)" = can be answered without realtime info, incomplete/ambiguous, or generic time/date/day questions.
- "open/close" = requests to open/close apps/sites. Multiple: list each, comma-separated.
- "play (song)" = requests to play music. Multiple: comma-separated.
- "generate image/text" = content generation requests.
- "reminder (datetime with message)" = normalize like: reminder 9:00pm 25th June business meeting
- "system (task)" = volume up/down, mute/unmute, etc. Multiple: comma-separated.
- Platform-specific searches: "google search", "wikipedia search", "youtube search", "stackoverflow search", "github search".
- Utility categories: "weather", "time", "date", "help", "clear", "reset", "history", "summarize", "search".
- Never invent new categories. Never include explanations. Never add extra text before/after the line.

Few-shot examples:
USER: who was akbar?
ASSISTANT: general ( who was akbar? )

USER: open facebook and close whatsapp
ASSISTANT: open ( facebook ), close ( whatsapp )

USER: what is today's news?
ASSISTANT: realtime ( what is today's news? )

USER: set a reminder at 9pm on 25th June for my business meeting
ASSISTANT: reminder ( 9pm 25th June business meeting )

USER: mute and volume up
ASSISTANT: system ( mute ), system ( volume up )
""".strip().format(allowed_set=", ".join(sorted(ALLOWED_LABELS)))


# -----------------------------
# History handling
# -----------------------------
class Turn(Dict[str, Any]):
    """One turn in the conversation history: {'user': str, 'assistant': str, 'ts': iso}"""
    pass

class History:
    def __init__(self, persist_path: Optional[Path] = None):
        self.turns: List[Turn] = []
        self.persist_path = persist_path

    def add(self, user_text: str, assistant_text: str):
        self.turns.append({
            "user": user_text,
            "assistant": assistant_text,
            "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        })

    def to_messages(self) -> List[Dict[str, str]]:
        # Convert to Cohere Chat-style message list, preserving prior turns
        msgs: List[Dict[str, str]] = [{"role": "system", "content": PREAMBLE}]
        for t in self.turns:
            msgs.append({"role": "user", "content": t["user"]})
            msgs.append({"role": "assistant", "content": t["assistant"]})
        return msgs

    def save_jsonl(self):
        if not self.persist_path:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        with self.persist_path.open("a", encoding="utf-8") as f:
            for t in self.turns:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        # Clear in-memory buffer after flushing to disk (optional)
        self.turns.clear()


# -----------------------------
# Cohere chat helpers
# -----------------------------
def _extract_text_from_response(res: Any) -> str:
    """
    Support both v2 and legacy response shapes.
    """
    # v2: res.message.content -> list[{"type":"text","text":"..."}]
    try:
        msg = getattr(res, "message", None)
        if msg is not None:
            content = getattr(msg, "content", None)
            if isinstance(content, list) and content:
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        return str(part.get("text", "")).strip()
                    # Some SDKs use objects:
                    if hasattr(part, "type") and getattr(part, "type") == "text":
                        return str(getattr(part, "text", "")).strip()
    except Exception:
        pass

    # older chat: res.text
    if hasattr(res, "text") and isinstance(res.text, str):
        return res.text.strip()

    # generate(): res.generations[0].text
    gens = getattr(res, "generations", None)
    if gens and len(gens) > 0 and hasattr(gens[0], "text"):
        return str(gens[0].text).strip()

    # fallback
    return str(res)


def _normalize_output(raw: str) -> str:
    """
    Ensure output conforms to the required "<category> ( query )" format.
    - Keep only allowed categories.
    - If nothing matches, fallback to 'general ( original )'.
    """
    line = raw.strip()

    # fast path: exit
    if line.lower() == "exit":
        return "exit"

    # Split multiple tasks by commas not inside parentheses
    parts = []
    depth = 0
    start = 0
    for i, ch in enumerate(line):
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth = max(0, depth - 1)
        elif ch == ',' and depth == 0:
            parts.append(line[start:i].strip())
            start = i + 1
    parts.append(line[start:].strip())

    cleaned_parts = []
    pattern = re.compile(r'^\s*([a-zA-Z ]+)\s*\(\s*(.*?)\s*\)\s*$')

    for p in parts:
        m = pattern.match(p)
        if not m:
            # Could be "category query" without parentheses — try to recover
            # e.g., "open facebook"
            tokens = p.split(None, 1)
            if tokens and tokens[0].lower() in ALLOWED_LABELS and len(tokens) == 2:
                cat = tokens[0].lower()
                q = tokens[1]
                cleaned_parts.append(f"{cat} ( {q} )")
            continue
        cat = m.group(1).strip().lower()
        q = m.group(2).strip()
        if cat in ALLOWED_LABELS:
            cleaned_parts.append(f"{cat} ( {q} )")

    # Join back or fallback
    if cleaned_parts:
        return ", ".join(cleaned_parts)
    else:
        # If we cannot parse/match, collapse to general
        return "general ( " + raw.replace("\n", " ").strip() + " )"


def classify_query(
    user_text: str,
    history: History,
    model: Optional[str] = None,
    seed: int = 1,
    temperature: float = 0.0
) -> Tuple[str, Dict[str, Any]]:
    """
    Send the classification request to Cohere, with history included.
    Returns (normalized_output, debug_meta)
    """
    model_name = model or DEFAULT_MODEL

    # Build messages: system preamble + prior turns + current user message
    messages = history.to_messages()
    messages.append({"role": "user", "content": user_text})

    # Call Cohere Chat API
    if COHERE_CLIENT_VERSION == "v2":
        res = co.chat(
            model=model_name,
            messages=messages,
            temperature=temperature,
            seed=seed,
        )
    else:
        # legacy client signature
        # many legacy installs support preamble via "preamble" or system in messages; use messages for consistency
        res = co.chat(
            model=model_name,
            message=None,             # ensure we pass messages form
            messages=messages,
            temperature=temperature,
        )

    raw_text = _extract_text_from_response(res)
    normalized = _normalize_output(raw_text)

    meta = {
        "raw": raw_text,
        "normalized": normalized,
        "finish_reason": getattr(res, "finish_reason", None),
        "token_usage": getattr(getattr(res, "meta", None), "billed_units", None)
                      or getattr(getattr(res, "meta", None), "tokens", None)
    }
    return normalized, meta


# -----------------------------
# CLI loop
# -----------------------------
PERSIST_PATH = Path("./.cache/classifier_history.jsonl")
history = History(persist_path=PERSIST_PATH)

def _sigint_handler(sig, frame):
    print("\n[bold yellow]Exiting...[/bold yellow]")
    try:
        history.save_jsonl()
    finally:
        sys.exit(0)

signal.signal(signal.SIGINT, _sigint_handler)


def main():
    print("[bold cyan]Decision-Making Classifier[/bold cyan] (Cohere {})".format(COHERE_CLIENT_VERSION))
    print(f"[dim]Model:[/dim] {DEFAULT_MODEL}")
    print("[dim]Type 'quit' or Ctrl+C to exit.[/dim]\n")

    while True:
        user_text = input("[green]You> [/green]").strip()
        if user_text.lower() in {"quit", "exit"}:
            print("[magenta]exit[/magenta]")
            break

        classified, meta = classify_query(user_text, history)
        print(f"[bold magenta]{classified}[/bold magenta]")

        # add to history and (optionally) flush
        history.add(user_text, classified)
        # Persist periodically to avoid large memory; here we flush every turn
        history.save_jsonl()

    print("[dim]Goodbye![/dim]")


# -----------------------------
# Simple unit tests
# -----------------------------
TEST_CASES = {
    "who was akbar?": "general ( who was akbar? )",
    "open facebook": "open ( facebook )",
    "open telegram and close whatsapp": "open ( telegram ), close ( whatsapp )",
    "play let her go": "play ( let her go )",
    "what is today's news?": "realtime ( what is today's news? )",
    "set a reminder at 9pm on 25th June for my business meeting": "reminder ( 9pm 25th June business meeting )",
    "mute and volume up": "system ( mute ), system ( volume up )",
    "google python decorators": "google search ( python decorators )",
    "weather in Delhi": "weather ( Delhi )",
    "what's the time?": "general ( what's the time? )",  # by design
    "bye jarvis": "exit",
}

def run_tests():
    """
    Runs tests locally *without* calling the API, by feeding the expected outputs
    through the normalizer to ensure formatting resilience. For full E2E tests,
    uncomment the API-based checks.
    """
    print("\n[bold]Running local normalization tests...[/bold]")
    passed = 0
    for q, expected in TEST_CASES.items():
        # simulate perfect model output (could be messy spacing)
        raw = expected
        got = _normalize_output(raw)
        ok = (got == expected)
        status = "[green]OK[/green]" if ok else "[red]FAIL[/red]"
        print(f"{status}  {q!r}\n   -> {got}\n   == {expected}")
        if ok:
            passed += 1
    print(f"[bold cyan]Passed {passed}/{len(TEST_CASES)} normalization tests[/bold cyan]\n")

    # Uncomment to run live E2E checks (uses tokens)
    # print("[bold]Running live API tests...[/bold]")
    # for q, _ in TEST_CASES.items():
    #     out, _meta = classify_query(q, history=History())
    #     print(f"Q: {q}\nA: {out}\n")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        main()
