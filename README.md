# md-rag

A minimal question-answering service that turns a folder of **Markdown** files into a **Retrieval-Augmented Generation** knowledge base. Built with **ChromaDB**, **Sentence Transformers** and any **OpenAI-compatible** LLM API.

Ask something like "How many books can I borrow?" and the app finds the most relevant sections and answers from them. Embeddings and index stay on your machine; the question, the conversation history and the retrieved sections are sent to the LLM provider.

The project was born as the question-answering backend of a virtual assistant for a university degree programme, where students and prospective students needed answers based on curated content. It has since been generalised to work with any Markdown knowledge base.

## Features

- **Markdown knowledge base**: add content by adding `.md` files, no code.
- **Section-level chunking**: one chunk per `##` section, prefixed with the file title.
- **Local embeddings**: a multilingual `e5` model and a persistent ChromaDB index.
- **Grounded answers**: the model is instructed to use only the retrieved context.
- **Multi-turn conversations** (API only): follow-up questions are rewritten into standalone ones using the session history, so retrieval can find the right sections.
- **Source tracking**: each answer lists the files retrieved as context.
- **Configurable**: prompt, models and parameters live in `config.yaml`.
- **CLI or HTTP API**.

## How it works

1. `index` splits the Markdown files into sections, embeds them and stores them in ChromaDB.
2. You send a question from the command line or to `POST /ask`.
3. In an ongoing API session, the question is first rewritten so that it stands on its own.
4. The closest `top_k` sections are retrieved.
5. The LLM receives them with the system prompt and conversation history, and writes the answer.

### API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/ask` | Takes `{"question": "...", "session_id": "..."}` (`session_id` optional). Returns `answer`, `session_id` and `sources`. |
| `DELETE` | `/session/{session_id}` | Clears a conversation. |

### Conversations

Send the first question without a `session_id`:

```json
{"question": "How many books can I borrow?"}
```

Then reuse the `session_id` returned by the server:

```json
{"question": "And for how long?", "session_id": "<id from the previous response>"}
```

The second question is rewritten into something like "How long can I borrow books for?" before retrieval. If the rewrite fails, the original question is used. By default the last 8 messages (4 exchanges) are kept per session. Sessions live in memory and are lost on restart.

## Project structure

```
md-rag/
├── config.yaml          # prompt, models and parameters
├── requirements.txt
├── .env.example
├── knowledge/
│   └── example.md       # sample content
└── src/
    ├── rag.py           # indexing, retrieval, answering, CLI
    └── server.py        # FastAPI endpoints and sessions
```

## Installation

Requires **Python ≥ 3.10** and an API key for an OpenAI-compatible provider (Groq by default).

```bash
git clone https://github.com/alessandrofreuli/md-rag.git
cd md-rag

python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env             # then fill in your API key
```

`.env` holds the key and is not committed:

```
LLM_API_KEY=your_api_key_here
```

## Usage

Build the index, then ask a question:

```bash
python src/rag.py index
python src/rag.py ask "How many books can I borrow?"
```

Or start the API:

```bash
python src/server.py
```

Then open http://127.0.0.1:8000/docs.

## Adapting to your content

The included `knowledge/example.md` describes a fictional library. To use your own content:

1. Put your Markdown files in `knowledge/` (files starting with `_` are skipped).
2. Edit the system prompt in `config.yaml`.
3. Run `python src/rag.py index` again.