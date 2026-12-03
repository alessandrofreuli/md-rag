"""
Minimal RAG over Markdown files.

    python src/rag.py index                  # build the index
    python src/rag.py ask "Your question"    # ask a question
"""
import os
import re
import sys
from pathlib import Path

import chromadb
import yaml
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

CONFIG = yaml.safe_load((BASE_DIR / "config.yaml").read_text(encoding="utf-8"))
LLM = CONFIG["llm"]
EMB = CONFIG["embeddings"]
RETRIEVAL = CONFIG["retrieval"]
KB_DIR = BASE_DIR / CONFIG["paths"]["knowledge"]
SYSTEM_PROMPT = CONFIG["assistant"]["system_prompt"]

embedder = SentenceTransformer(EMB["model"])
db = chromadb.PersistentClient(path=str(BASE_DIR / CONFIG["paths"]["database"]))
llm = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=LLM["base_url"],
             timeout=LLM["timeout"])


def get_collection():
    return db.get_or_create_collection(
        RETRIEVAL["collection"], metadata={"hnsw:space": "cosine"})


def load_chunks():
    """One chunk per '## ' section, prefixed with the file title."""
    chunks = []
    for path in sorted(KB_DIR.rglob("*.md")):
        if path.name.startswith("_"):        # files starting with _ are skipped
            continue
        text = path.read_text(encoding="utf-8-sig")
        text = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
        intro, *sections = re.split(r"(?m)^## ", text.strip())

        title = f"# {path.stem}"
        if intro.startswith("# "):
            title, _, intro = intro.partition("\n")
        name = path.relative_to(KB_DIR).as_posix()

        if intro.strip():
            chunks.append((name, "intro", f"{title}\n{intro.strip()}"))
        for section in sections:
            section = section.strip()
            if section:
                heading = section.splitlines()[0]
                chunks.append((name, heading, f"{title}\n## {section}"))
    return chunks


def embed(texts, prefix):
    return embedder.encode([prefix + t for t in texts],
                           normalize_embeddings=True).tolist()


def build_index():
    chunks = load_chunks()
    if not chunks:
        sys.exit(f"No content found in {KB_DIR}")
    documents = [text for _, _, text in chunks]
    embeddings = embed(documents, EMB["passage_prefix"])

    get_collection()                                 # make sure it exists
    db.delete_collection(RETRIEVAL["collection"])    # rebuild from scratch
    get_collection().add(
        ids=[f"{name}#{i}" for i, (name, _, _) in enumerate(chunks)],
        documents=documents,
        embeddings=embeddings,
        metadatas=[{"file": name, "section": heading} for name, heading, _ in chunks],
    )
    print(f"Indexed {len(chunks)} chunks.")


def retrieve(question):
    """Return the closest chunks as (text, metadata) pairs."""
    result = get_collection().query(
        query_embeddings=embed([question], EMB["query_prefix"]),
        n_results=RETRIEVAL["top_k"])
    return list(zip(result["documents"][0], result["metadatas"][0]))


def ask_llm(messages, max_tokens=None):
    response = llm.chat.completions.create(
        model=LLM["model"],
        messages=messages,
        max_tokens=max_tokens or LLM["max_tokens"],
        temperature=LLM["temperature"],
        extra_body=LLM.get("extra_body") or {},
    )
    return (response.choices[0].message.content or "").strip()


def answer(question, history=None):
    """Retrieve context, query the LLM and return (answer, hits)."""
    hits = retrieve(question)
    context = "\n\n".join(f"[{meta['file']}]\n{text}" for text, meta in hits)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"},
    ]
    return ask_llm(messages), hits


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "index":
        build_index()
    elif command == "ask" and len(sys.argv) > 2:
        text, hits = answer(sys.argv[2])
        print(text)
        print("Sources:", ", ".join(sorted({m["file"] for _, m in hits})))
    else:
        print(__doc__)