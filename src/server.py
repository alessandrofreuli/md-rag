"""
HTTP API.  Run with: python src/server.py
Interactive docs at /docs
"""
import logging
import uuid
from collections import OrderedDict

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import rag

SERVER = rag.CONFIG["server"]
logger = logging.getLogger("md-rag")

app = FastAPI(title="md-rag")
sessions = OrderedDict()    # session_id -> latest conversation messages


class Question(BaseModel):
    question: str
    session_id: str = ""    # empty on the first question: the server creates it


def rewrite(question, history):
    """Turn a follow-up question into a standalone one."""
    if not history:
        return question
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    prompt = (f"Conversation:\n{chat}\n\nLast question: {question}\n\n"
              "Rewrite the last question so that it is understandable on its own, "
              "replacing pronouns and references with explicit names. If it is "
              "already clear, repeat it unchanged. Keep its original language. "
              "Reply with the question only.")
    try:
        return rag.ask_llm([{"role": "user", "content": prompt}], max_tokens=300) or question
    except Exception:
        logger.exception("Rewrite failed, using the original question")
        return question


@app.post("/ask")
def ask(req: Question):
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="empty_question")

    session_id = req.session_id or str(uuid.uuid4())
    history = sessions.get(session_id, [])
    standalone = rewrite(req.question, history)

    try:
        text, hits = rag.answer(standalone, history)
    except Exception:
        logger.exception("Could not answer the question")
        raise HTTPException(status_code=503, detail="llm_unavailable")

    history = history + [{"role": "user", "content": req.question},
                         {"role": "assistant", "content": text}]
    sessions[session_id] = history[-SERVER["max_messages"]:]
    sessions.move_to_end(session_id)
    while len(sessions) > SERVER["max_sessions"]:
        sessions.popitem(last=False)    # drop the least recently used session

    sources = sorted({meta["file"] for _, meta in hits})
    return {"answer": text, "session_id": session_id, "sources": sources}


@app.delete("/session/{session_id}")
def reset(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "reset"}


if __name__ == "__main__":
    uvicorn.run(app, host=SERVER["host"], port=SERVER["port"])