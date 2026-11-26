import math
import re
from collections import Counter
from pathlib import Path

from google import genai

# Use the same flash model name you gave to `deepeval set-gemini`.
# Names get retired, so check the docs if you get a "model not found" error.
MODEL = "gemini-3.1-flash-lite"  # or "gemini-3.1-flash-16k" if you want a bigger context window
TOP_K = 2

DOCS_DIR = Path(__file__).parent / "docs"  # expects .txt files in this folder

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
    "had", "has", "have", "how", "if", "in", "is", "it", "its", "of", "on", "or",
    "our", "that", "the", "their", "then", "there", "this", "to", "was", "we",
    "were", "what", "when", "which", "who", "will", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP_WORDS]


# --- Load and chunk: one chunk per paragraph ---
chunks = []
for f in sorted(DOCS_DIR.glob("*.txt")):
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:
            chunks.append(para)

if not chunks:
    raise SystemExit(f"No chunks loaded. Check that {DOCS_DIR} contains .txt files.")

# --- Pure-Python TF-IDF (same smoothed IDF formula as scikit-learn) ---
chunk_tokens = [tokenize(c) for c in chunks]
N = len(chunks)
df = Counter()
for toks in chunk_tokens:
    df.update(set(toks))
idf = {term: math.log((1 + N) / (1 + d)) + 1 for term, d in df.items()}


def to_vector(tokens: list[str]) -> dict[str, float]:
    tf = Counter(t for t in tokens if t in idf)  # ignore words never seen in the docs
    vec = {t: count * idf[t] for t, count in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values()))
    return {t: v / norm for t, v in vec.items()} if norm else {}


chunk_vectors = [to_vector(toks) for toks in chunk_tokens]


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(t, 0.0) for t, v in a.items())


client = genai.Client()  # reads GOOGLE_API_KEY from the environment

PROMPT = """You are a QA handbook assistant. Answer the question using ONLY the context below.
If the context does not contain the answer, reply exactly: "I don't have that information in the handbook."

Context:
{context}

Question: {question}
"""


def retrieve(question: str, k: int = TOP_K) -> list[str]:
    q_vec = to_vector(tokenize(question))
    scores = [cosine(q_vec, cv) for cv in chunk_vectors]
    top = sorted(range(N), key=lambda i: scores[i], reverse=True)[:k]
    return [chunks[i] for i in top]


def ask(question: str) -> tuple[str, list[str]]:
    """Returns (answer, retrieved_chunks). Both are needed for DeepEval test cases."""
    context = retrieve(question)
    prompt = PROMPT.format(context="\n\n".join(context), question=question)
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return (response.text or "").strip(), context


if __name__ == "__main__":
    questions = [
        "How long do we have to quarantine a flaky test?",       # answerable
        "What is our code coverage target?",                      # not in the docs
        "What happens if a quarantined test isn't fixed in time?" # answerable, lives in one chunk
    ]
    for q in questions:
        answer, ctx = ask(q)
        print("Q:", q)
        print("A:", answer)
        print("Retrieved:", [c[:60] + "..." for c in ctx])
        print("-" * 60)