"""Serve the MDN Docs Agent with FastAPI."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, StringConstraints

from agent import AgentReply, ConversationTurn, MDNAgent
from rag import open_session


NonBlank = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1)]


class ChatRequest(BaseModel):
    question: NonBlank
    conversation_id: NonBlank | Literal[""] | None = None


class ChatReply(AgentReply):
    conversation_id: str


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
