# RealtimeSearchEngine.py
# Real-time streaming search engine with Google Search + Groq summarization (with snippets)
# Author: Sarthak + MayaAI

from googlesearch import search
from dotenv import dotenv_values
from groq import Groq
from bs4 import BeautifulSoup
import requests

# -----------------------------
# Load API Key from .env
# -----------------------------
config = dotenv_values(".env")
Groq_API_KEY = config.get("Groq_API_KEY")

if not Groq_API_KEY:
    raise RuntimeError("Groq_API_KEY missing. Please add it to .env")

# Initialize Groq client
groq_client = Groq(api_key=Groq_API_KEY)

# -----------------------------
# Function: Google Search
# -----------------------------
def google_search(query: str, num_results: int = 5):
    """Fetch top N search results from Google."""
    return list(search(query, num_results=num_results, lang="en"))

# -----------------------------
# Function: Fetch Page Title & Snippet
# -----------------------------
def fetch_snippet(url: str, max_chars: int = 500) -> str:
    """Fetch page title + snippet from URL (lightweight)."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=5)
        soup = BeautifulSoup(resp.text, "html.parser")

        title = soup.title.string.strip() if soup.title else url
        # Grab first <p> tags as snippet
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        snippet = " ".join(paragraphs[:3])  # first 3 <p> tags
        snippet = snippet[:max_chars] + "..." if len(snippet) > max_chars else snippet

        return f"{title} - {snippet}"
    except Exception as e:
        return f"{url} (content unavailable: {e})"

# -----------------------------
# Function: Stream Summarization with Groq
# -----------------------------
def stream_summary(query: str, results: list[str]):
    """Stream Groq LLM response live while summarizing search results."""
    
    # Enrich links with titles/snippets
    enriched_results = [fetch_snippet(url) for url in results]
    joined_results = "\n\n".join(enriched_results)

    system_prompt = """
    You are Maya, a real-time AI search assistant.
    - You get Google search results (titles + snippets + links).
    - Your job is to summarize and present findings in a **human-like, multilingual way**.
    - If the user writes in Hindi, respond in Hindi. If in Spanish, respond in Spanish, etc.
    - Always provide:
      1. A short clear summary
      2. Key points
      3. List of relevant sources
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Query: {query}\nSearch Results:\n{joined_results}"}
    ]

    # ✅ Use create with stream=True
    with groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.7,
        max_tokens=700,
        stream=True,
    ) as stream:
        print("")  # spacing
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print("\n")  # final newline

# -----------------------------
# Main CLI
# -----------------------------
def main():
    print("🔎 MayaAI Streaming Search Engine (Groq-Powered)")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Search> ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break

        results = google_search(query, num_results=5)
        stream_summary(query, results)


if __name__ == "__main__":
    main()
