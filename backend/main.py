"""Serve the MDN Docs Agent with FastAPI."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from agent import AgentReply, ConversationTurn, MDNAgent
from config import CORPUS_PATH, RAW_ROOT
from data.markdown import read_page
from rag import open_session


FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


NonBlank = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1)]


class ChatRequest(BaseModel):
    question: NonBlank
    conversation_id: NonBlank | Literal[""] | None = None


class ChatReply(AgentReply):
    conversation_id: str


class SourceDocument(BaseModel):
    title: str | None
    text: str


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[dict[str, MDNAgent], None]:
    with open_session(), MDNAgent() as agent:
        yield {"agent": agent}


app = FastAPI(title="MDN Docs Agent API", lifespan=lifespan)


async def get_agent(request: Request) -> MDNAgent:
    return request.state.agent


AgentDep = Annotated[MDNAgent, Depends(get_agent)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/api/chat",
    responses={status.HTTP_404_NOT_FOUND: {"description": "Conversation not found"}},
)
def chat(body: ChatRequest, agent: AgentDep) -> ChatReply:
    conversation_id = body.conversation_id
    if not conversation_id:
        conversation_id = str(uuid4())
    elif not agent.get_history(conversation_id, limit=1):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")

    reply = agent.answer(body.question, conversation_id=conversation_id)
    return ChatReply(conversation_id=conversation_id, **reply)


@app.get("/api/history")
def history(
    agent: AgentDep,
    conversation_id: Annotated[NonBlank, Query()],
    limit: Annotated[int | None, Query(ge=0)] = None,
) -> list[ConversationTurn]:
    return agent.get_history(conversation_id, limit=limit)


@app.get("/api/source")
def source_document(source_path: Annotated[NonBlank, Query()]) -> SourceDocument:
    relative = Path(source_path)
    if (
        relative.is_absolute()
        or relative.name != "index.md"
        or ".." in relative.parts
        or "\x00" in source_path
    ):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Source file not found")

    # Fall back to the corpus and its ancestors for exports using --source-root.
    for root in dict.fromkeys((RAW_ROOT, CORPUS_PATH, *CORPUS_PATH.parents)):
        try:
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(RAW_ROOT) or path.name != "index.md" or not path.is_file():
                continue
            title, text = read_page(path)
        except (OSError, RuntimeError):
            continue
        except ValueError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid Markdown file") from error
        return SourceDocument(title=title, text=text)

    raise HTTPException(status.HTTP_404_NOT_FOUND, "Source file not found")


if (FRONTEND_DIST / "index.html").is_file() and (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="frontend-assets")

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def frontend() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")
