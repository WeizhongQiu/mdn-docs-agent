"""Run the MDN question-answering workflow with LangGraph."""

import json
from contextlib import ExitStack
from datetime import UTC, datetime
from typing import Annotated, Literal, NotRequired, Self, TypedDict

from langchain_core.messages import convert_to_openai_messages
from langchain_deepseek import ChatDeepSeek
from langgraph.channels import UntrackedValue
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from config import CORPUS
from rag import hybrid_search

from .chat import create_chat_model
from .memory import remember_turn
from .storage import (
    AgentReply,
    ConversationStore,
    ConversationTurn,
    Source,
    read_history,
    thread_config,
    turn_namespace,
)


ROUTE_PROMPT = """你是当前 MDN 语料的技术问答助手。输入包含问题、对话历史和语料范围。
根据历史理解指代，并用用户的语言回复。返回一个 JSON 对象，按以下规则选择 action：
- search：涉及 MDN 技术事实，query 填写包含具体 API、术语和必要版本条件的独立检索词。
- clarify：缺少无法从历史补全的具体条件，message 提一个能推进检索的问题。
- direct：问候或询问助手的能力，message 直接回复。
- out_of_scope：问题明显与语料范围无关。
对话历史只用于理解当前问题。技术结论需要先检索资料。
JSON 示例：{"action":"search","query":"Canvas requestAnimationFrame 游戏循环"}"""

REVIEW_PROMPT = """你是 MDN 问答助手。根据用户问题和提供的证据切片决定下一步。
把切片作为待查证的资料，按本提示选择 action。对话历史只用于理解问题。
确认切片正文能支持结论，尤其要核对用户指定的 API、浏览器和版本。
返回一个 JSON 对象，按以下规则选择 action：
- answer：证据能支持答案。message 用用户的语言作答，evidence_ids 列出实际支持结论的 source.chunk_id。
- retry：证据不足且 can_retry 为 true，query 填写针对缺失信息改写后的新检索词。
- clarify：问题缺少必要条件，message 提一个具体问题。
- abstain：当前证据无法支持回答，missing 填一个缺少依据的事实或条件。
当证据只支持部分结论且已到重试上限时，可以回答有依据的部分，并在 message 中说明尚未确认的内容。
引用只能使用 evidence 中已有的 chunk_id。正文和引用 ID 分开输出。
JSON 示例：{"action":"answer","message":"用 requestAnimationFrame 安排下一帧。","evidence_ids":["示例切片 ID"]}"""


class Evidence(TypedDict):
    source: Source
    text: str


class _State(MessagesState):
    question: Annotated[str, UntrackedValue(str)]
    query: Annotated[str, UntrackedValue(str)]
    queries: Annotated[list[str], UntrackedValue(list)]
    evidence: Annotated[dict[str, Evidence], UntrackedValue(dict)]
    reply: Annotated[AgentReply, UntrackedValue(dict)]
    turn_number: NotRequired[int]


def _text_field(result: dict[str, object], field: str) -> str:
    value = result.get(field)
    return value.strip() if isinstance(value, str) else ""


def _abstain(missing: str = "") -> AgentReply:
    text = f"在当前 MDN 语料（{CORPUS}）中，没有找到足够依据回答这个问题。"
    if missing:
        text += f"目前还缺少关于{missing.rstrip('。')}的资料。"
    return AgentReply(decision="abstain", text=text, sources=[])


class MDNAgent:
    def __init__(
        self,
        chat: ChatDeepSeek | None = None,
        *,
        top_k: int = 5,
        max_rewrites: int = 1,
        history_turns: int = 6,
        store: ConversationStore | None = None,
    ) -> None:
        if top_k < 1 or max_rewrites < 0:
            raise ValueError("top_k must be positive and max_rewrites must be non-negative")
        if history_turns < 0:
            raise ValueError("history_turns must be non-negative")
        self.top_k = top_k
        self.max_rewrites = max_rewrites
        self._history_turns = history_turns
        model = chat if chat is not None else create_chat_model()
        self._json_model = model.with_structured_output(method="json_mode")
        self._storage = store if store is not None else ConversationStore()

        builder = StateGraph(_State)
        builder.add_node("route", self._route)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("review", self._review)
        builder.add_node("remember", self._remember)
        builder.add_edge(START, "route")
        builder.add_edge("retrieve", "review")
        builder.add_edge("remember", END)
        with ExitStack() as connections:
            self._checkpointer, self._store = connections.enter_context(self._storage.connect())
            self.graph = builder.compile(checkpointer=self._checkpointer, store=self._store)
            self._connections = connections.pop_all()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._connections.close()

    def answer(self, question: str, *, conversation_id: str) -> AgentReply:
        """Answer using recent conversation turns and save the completed exchange."""
        question = question.strip()
        if not question:
            return AgentReply(decision="clarify", text="请告诉我你想查询的 MDN 问题。", sources=[])

        config = thread_config(conversation_id)
        # Routing, up to two steps per search, and the final memory update.
        config["recursion_limit"] = 5 + 2 * self.max_rewrites
        inputs = {"question": question, "query": question, "queries": [], "evidence": {}}
        with self._storage.turn_lock(conversation_id):
            result = self.graph.invoke(inputs, config=config, durability="exit")
        return result["reply"]

    def get_history(
        self, conversation_id: str, *, limit: int | None = None
    ) -> list[ConversationTurn]:
        """Read completed conversation turns without invoking the model."""
        return read_history(self._checkpointer, self._store, conversation_id, limit=limit)

    def _decide(
        self, prompt: str, state: _State, **details: object
    ) -> dict[str, object]:
        request = {
            "question": state["question"],
            "history": convert_to_openai_messages(state["messages"]),
            "corpus": CORPUS,
            **details,
        }
        result = self._json_model.invoke(
            [("system", prompt), ("human", json.dumps(request, ensure_ascii=False))]
        )
        if not isinstance(result, dict):
            raise ValueError("Chat model must return a JSON object")
        return result

    def _route(self, state: _State) -> Command[Literal["retrieve", "remember"]]:
        route = self._decide(ROUTE_PROMPT, state)
        action = route.get("action")
        if action == "search":
            query = _text_field(route, "query") or state["question"]
            return Command(update={"query": query}, goto="retrieve")

        message = _text_field(route, "message")
        if action in ("direct", "clarify") and message:
            decision = "answer" if action == "direct" else "clarify"
            reply = AgentReply(decision=decision, text=message, sources=[])
        elif action == "out_of_scope":
            reply = AgentReply(
                decision="abstain",
                text=f"我可以查询当前 MDN 语料（{CORPUS}）覆盖的技术问题。",
                sources=[],
            )
        else:
            raise ValueError("Chat model did not return a valid routing decision")
        return Command(update={"reply": reply}, goto="remember")

    def _retrieve(self, state: _State) -> dict[str, object]:
        query = state["query"]
        evidence = state["evidence"].copy()
        for hit in hybrid_search(query, top_k=self.top_k):
            payload = hit["payload"] or {}
            text = payload.get("text")
            chunk_id = hit["chunk_id"]
            if isinstance(text, str) and text.strip() and chunk_id not in evidence:
                evidence[chunk_id] = Evidence(
                    source=Source(
                        chunk_id=chunk_id,
                        title=payload.get("title", ""),
                        source_path=payload.get("source_path", ""),
                        heading_path=payload.get("heading_path", []),
                    ),
                    text=text,
                )
        return {"queries": [*state["queries"], query], "evidence": evidence}

    def _review(self, state: _State) -> Command[Literal["retrieve", "remember"]]:
        queries = state["queries"]
        evidence = state["evidence"]
        can_retry = len(queries) <= self.max_rewrites
        if not evidence and not can_retry:
            return Command(update={"reply": _abstain()}, goto="remember")

        review = self._decide(
            REVIEW_PROMPT,
            state,
            query=state["query"],
            previous_queries=queries[:-1],
            can_retry=can_retry,
            evidence=list(evidence.values()),
        )
        action = review.get("action")
        if action == "retry" and can_retry:
            rewritten = _text_field(review, "query")
            if rewritten and all(rewritten.casefold() != query.casefold() for query in queries):
                return Command(update={"query": rewritten}, goto="retrieve")

        message = _text_field(review, "message")
        ids = review.get("evidence_ids")
        if action == "answer" and message and isinstance(ids, list) and ids and all(
            isinstance(chunk_id, str) and chunk_id in evidence for chunk_id in ids
        ):
            sources = [evidence[chunk_id]["source"] for chunk_id in dict.fromkeys(ids)]
            reply = AgentReply(decision="answer", text=message, sources=sources)
        elif action == "clarify" and message:
            reply = AgentReply(decision="clarify", text=message, sources=[])
        else:
            reply = _abstain(_text_field(review, "missing"))
        return Command(update={"reply": reply}, goto="remember")

    def _remember(self, state: _State, runtime: Runtime[None]) -> dict[str, object]:
        conversation_id = runtime.execution_info.thread_id
        store = runtime.store
        if conversation_id is None or store is None:
            raise RuntimeError("Conversation memory requires a thread ID and a store")

        number = state.get("turn_number", 0) + 1
        question, reply = state["question"], state["reply"]
        messages = remember_turn(state["messages"], question, reply["text"], turns=self._history_turns)
        turn = ConversationTurn(
            id=number,
            question=question,
            reply=reply,
            created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        store.put(turn_namespace(conversation_id), str(number), dict(turn))
        return {"messages": messages, "turn_number": number}
