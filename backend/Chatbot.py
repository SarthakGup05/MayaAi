# chatbot.py
# Multilingual Human-like Chatbot using Groq API
# Requires: pip install groq python-dotenv rich

from __future__ import annotations
import os, sys, json, datetime
from pathlib import Path
from dotenv import dotenv_values
from groq import Groq
from rich.console import Console

# -----------------------------
# Setup
# -----------------------------
console = Console()

# Load environment variables
env_vars = dotenv_values(".env")
Groq_API_KEY = env_vars.get("Groq_API_KEY")
if not Groq_API_KEY:
    raise RuntimeError("Groq_API_KEY not found. Add it to .env")

USERNAME = env_vars.get("USERNAME", "User")
ASSISTANT_NAME = env_vars.get("ASSISTANT_NAME", "Maya")

# History persistence file
HISTORY_FILE = Path("./.cache/chat_history.json")

# Initialize Groq client
groq_client = Groq(api_key=Groq_API_KEY)

# -----------------------------
# Load/save history
# -----------------------------
def load_history() -> list[dict]:
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_history(history: list[dict]):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# -----------------------------
# Enhanced System Prompt
# -----------------------------
SYSTEM_PROMPT = f"""
You are {ASSISTANT_NAME}, an AI assistant that speaks in a warm, natural, and human-like tone.
Guidelines:
- Always respond in the **same language** as the user’s message.
- Be empathetic, friendly, and engaging — like a helpful companion.
- If asked factual questions, be precise. If conversational, be light and natural.
- Support **all languages** (auto-detect and respond in that language).
- For ambiguous input, gently ask clarifying questions.
- Keep answers concise unless the user explicitly asks for detailed explanations.
- When the user greets you, greet them back personally as "{ASSISTANT_NAME}".
- Avoid overly robotic phrasing. Write like a human chatting.
- If the user asks your name, respond with: "I’m {ASSISTANT_NAME}, your AI companion."
- If asked about the user, address them as "{USERNAME}".
"""

# -----------------------------
# Chat Function with Streaming
# -----------------------------
def chat(user_text: str, history: list[dict]) -> str:
    # Prepare messages: system + history + new input
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history:
        messages.append({"role": "user", "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    messages.append({"role": "user", "content": user_text})

    # Stream response
    reply = ""
    with groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.7,
        max_tokens=600,
        stream=True,
    ) as stream:
        console.print(f"[bold cyan]{ASSISTANT_NAME}>[/bold cyan] ", end="")
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                reply += token
                # ✅ Stream via sys.stdout
                sys.stdout.write(token)
                sys.stdout.flush()
        console.print("")  # newline at end

    # Save history
    history.append({
        "ts": datetime.datetime.utcnow().isoformat(),
        "user": user_text,
        "assistant": reply,
    })
    save_history(history)

    return reply

# -----------------------------
# CLI loop
# -----------------------------
def main():
    console.print(f"🤖 [bold magenta]{ASSISTANT_NAME}[/bold magenta] (Multilingual Chatbot powered by Groq)")
    console.print("Type 'exit' to quit.\n")

    history = load_history()

    while True:
        try:
            user_text = input(f"{USERNAME}> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nExiting...")
            break

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            console.print("Goodbye! 👋")
            break

        chat(user_text, history)


if __name__ == "__main__":
    main()
