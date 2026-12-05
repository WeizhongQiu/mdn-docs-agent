"""Keep the recent messages in LangGraph's checkpointed message state."""

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, trim_messages
from langgraph.graph.message import REMOVE_ALL_MESSAGES


def remember_turn(
    messages: list[AnyMessage], question: str, answer: str, *, turns: int
) -> list[AnyMessage]:
    recent = trim_messages(
        [*messages, HumanMessage(question), AIMessage(answer)],
        max_tokens=2 * turns,
        token_counter=len,
        strategy="last",
        start_on="human",
    )
    return [RemoveMessage(id=REMOVE_ALL_MESSAGES), *recent]
