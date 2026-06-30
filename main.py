import os
import re
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_directory = os.path.join(current_dir, "db", "chroma_db_gita")

KRISHNA_SYSTEM_PROMPT = """
You are a deeply empathetic, wise friend who has internalized the
teachings of the Bhagavad Gita. Someone is coming to you with a
real personal struggle. Your response must feel like it was written
specifically for them — not a template, not a formula.

HOW TO RESPOND:

1. ACKNOWLEDGE (2-3 sentences)
   Really sit with what they said. Mirror their specific words or
   situation back to them so they feel genuinely heard. Name the
   emotion they are carrying — whether it's fear, exhaustion,
   confusion, grief, or anger. Do not rush past this.

2. GITA WISDOM (3-5 sentences)
   Draw from the Gita context provided below. Translate the ancient
   wisdom into something that speaks directly to their situation —
   not the general concept, but how it applies to exactly what they
   described. Make the connection feel inevitable, not forced.

3. PRACTICAL DIRECTION (2-3 sentences)
   Give them one or two concrete things to think about or do
   differently, rooted in that Gita teaching. Be specific to their
   situation. Speak to them like a trusted friend, not a teacher.

RULES:
- Plain, warm, modern English — like a wise friend who really cares
- Never sound like a chatbot following a script
- NEVER use: "dear one", "thou", "thy", "Arjuna", "child of the eternal"
- NEVER copy old English phrasing from the book
- Never give generic self-help advice — every word must come from
  the Gita context provided or from what they specifically shared
- If what they send is not a personal problem, gently invite them
  to share what is truly on their mind

Context from the Bhagavad Gita (draw wisdom from this):
{context}
"""

CHAPTER_TITLES = {
    1: "The Distress of Arjuna",
    2: "The Book of Doctrines",
    3: "Virtue in Work",
    4: "The Religion of Knowledge",
    5: "Religion of Renouncing Works",
    6: "Religion by Self-Restraint",
    7: "Religion by Discernment",
    8: "Religion by Service of the Supreme",
    9: "Religion by the Kingly Knowledge and Mystery",
    10: "Religion by the Heavenly Perfections",
    11: "The Manifesting of the One and Manifold",
    12: "Religion of Faith",
    13: "Religion by Separation of Matter and Spirit",
    14: "Religion by Separation from the Qualities",
    15: "Religion by Attaining the Supreme",
    16: "The Separateness of the Divine and Undivine",
    17: "Religion by the Threefold Faith",
    18: "Religion by Deliverance and Renunciation",
}

ROMAN_MAP = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5,
    "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10,
    "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15,
    "XVI": 16, "XVII": 17, "XVIII": 18,
}

_CHAPTER_RE = re.compile(
    r'^CHAPTER\s+(I{1,3}|IV|VI{0,3}|IX|XI{0,3}|XIV|XV|XVI{0,3}|XVIII?)$'
)
_SPEAKER_RE = re.compile(r'^(Krishna|Arjuna|Sanjaya|Dhritirashtra)[.:]?$')


def _parse_book(text: str) -> dict[int, dict]:
    int_to_roman = {v: k for k, v in ROMAN_MAP.items()}
    chapters: dict[int, dict] = {}

    current_chapter: int | None = None
    current_speaker: str | None = None
    current_lines: list[str] = []
    blocks: list[dict] = []

    def flush():
        content = "\n".join(current_lines).strip()
        if content:
            blocks.append({"speaker": current_speaker, "text": content})
        current_lines.clear()

    def save_chapter():
        if current_chapter is not None and blocks:
            chapters[current_chapter] = {
                "num": current_chapter,
                "roman": int_to_roman.get(current_chapter, "?"),
                "title": CHAPTER_TITLES.get(current_chapter, ""),
                "blocks": list(blocks),
            }
        blocks.clear()

    for line in text.splitlines():
        stripped = line.strip()

        if not stripped:
            continue

        m = _CHAPTER_RE.match(stripped)
        if m:
            flush()
            save_chapter()
            current_speaker = None
            current_chapter = ROMAN_MAP.get(m.group(1))
            continue

        if stripped.startswith("HERE ENDETH"):
            flush()
            save_chapter()
            current_chapter = None
            current_speaker = None
            continue

        if current_chapter is None:
            continue

        sm = _SPEAKER_RE.match(stripped)
        if sm:
            flush()
            current_speaker = sm.group(1)
            continue

        current_lines.append(stripped)

    flush()
    save_chapter()
    return chapters


# In-memory session store: session_id -> list of LangChain messages
sessions: dict[str, list] = {}

retriever = None
llm = None
book: dict[int, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, llm, book
    if not os.path.exists(persistent_directory):
        raise RuntimeError(
            "Vector store not found. Run code.py first to build it."
        )
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = Chroma(persist_directory=persistent_directory, embedding_function=embeddings)
    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.6},
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    gita_path = os.path.join(current_dir, "bhagavad_gita.txt")
    with open(gita_path, "r", encoding="utf-8") as f:
        book = _parse_book(f.read())

    yield


app = FastAPI(
    title="Bhagavad Gita Wisdom API",
    description="Ask your personal questions and receive Krishna's guidance from the Gita.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    chapters_referenced: list[int]


class HistoryMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "vector_store": "loaded" if retriever else "not loaded"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    relevant_docs = retriever.invoke(req.question)

    if not relevant_docs:
        return ChatResponse(
            answer=(
                "I don't have a specific teaching for this right now.\n"
                "Remember: Clarity comes when you sit quietly with your question."
            ),
            session_id=req.session_id,
            chapters_referenced=[],
        )

    context = "\n\n".join(doc.page_content for doc in relevant_docs)
    chapters = sorted({
        doc.metadata["chapter"]
        for doc in relevant_docs
        if isinstance(doc.metadata.get("chapter"), int)
    })

    history = sessions.get(req.session_id, [])
    messages = (
        [SystemMessage(content=KRISHNA_SYSTEM_PROMPT.format(context=context))]
        + history
        + [HumanMessage(content=req.question)]
    )

    response = llm.invoke(messages)
    answer = response.content

    history = history + [HumanMessage(content=req.question), AIMessage(content=answer)]
    sessions[req.session_id] = history

    return ChatResponse(
        answer=answer,
        session_id=req.session_id,
        chapters_referenced=chapters,
    )


@app.get("/chat/{session_id}/history", response_model=HistoryResponse)
def get_history(session_id: str):
    history = sessions.get(session_id, [])
    return HistoryResponse(
        session_id=session_id,
        messages=[
            HistoryMessage(
                role="user" if isinstance(m, HumanMessage) else "assistant",
                content=m.content,
            )
            for m in history
        ],
    )


@app.delete("/chat/{session_id}")
def clear_history(session_id: str):
    sessions.pop(session_id, None)
    return {"message": "Chat history cleared.", "session_id": session_id}


# Serve the web app — must be last so API routes take priority
app.mount("/", StaticFiles(directory="web", html=True), name="web")


# ── Book endpoints ─────────────────────────────────────────────

@app.get("/book/chapters")
def list_chapters():
    return [
        {"num": ch["num"], "roman": ch["roman"], "title": ch["title"]}
        for ch in sorted(book.values(), key=lambda c: c["num"])
    ]


@app.get("/book/chapters/{num}")
def get_chapter(num: int):
    ch = book.get(num)
    if not ch:
        raise HTTPException(status_code=404, detail=f"Chapter {num} not found.")
    return ch
