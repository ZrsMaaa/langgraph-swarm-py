"""Replay Alice -> Bob -> Alice with only the latest human message passed to each child.

Run with Python 3.11+ and langgraph-swarm 0.1.0. All replies are local.
"""

from collections.abc import Callable
from typing import Annotated

from langchain.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import Command
from typing_extensions import TypedDict

from langgraph_swarm import SwarmState, add_active_agent_router


class PrivateState(TypedDict):
    history: Annotated[list[AnyMessage], add_messages]


def build_swarm(*, remember: bool | None, saver: InMemorySaver, observations: list):
    def member(name: str, other: str) -> Callable:
        def answer(state: PrivateState):
            history = state["history"]
            prior_notes = [msg.content for msg in history if isinstance(msg, AIMessage)]
            observations.append((name, prior_notes))
            return {
                "history": [AIMessage(content=f"{name} noted: {history[-1].content}")]
            }

        child = StateGraph(PrivateState)
        child.add_node("answer", answer)
        child.add_edge(START, "answer")
        child.add_edge("answer", END)
        agent = child.compile(checkpointer=remember)

        def run(state: SwarmState) -> Command:
            latest = next(
                msg
                for msg in reversed(state["messages"])
                if isinstance(msg, HumanMessage)
            )
            agent.invoke({"history": [latest]})
            # Keep child history in the child. Only a public acknowledgement crosses the boundary.
            update = {"messages": [AIMessage(content=f"{name} handled the request.")]}
            if latest.content == f"Please switch to {other}":
                update["active_agent"] = other
                return Command(goto=other, update=update)
            return Command(goto=END, update=update)

        return run

    parent = StateGraph(SwarmState)
    parent.add_node("Alice", member("Alice", "Bob"), destinations=("Bob", END))
    parent.add_node("Bob", member("Bob", "Alice"), destinations=("Alice", END))
    add_active_agent_router(
        parent, route_to=["Alice", "Bob"], default_active_agent="Alice"
    )
    return parent.compile(checkpointer=saver)


def replay(remember: bool | None) -> list:
    visits: list = []
    graph = build_swarm(remember=remember, saver=InMemorySaver(), observations=visits)

    def ask(text: str, thread: str = "case-1"):
        return graph.invoke(
            {"messages": [HumanMessage(content=text)]},
            {"configurable": {"thread_id": thread}},
        )

    ask("Check the annual period")
    bob = ask("Please switch to Bob")
    assert bob["active_agent"] == "Bob"
    returned = ask("Please switch to Alice")
    assert returned["active_agent"] == "Alice"
    assert [name for name, _ in visits] == ["Alice", "Alice", "Bob", "Bob", "Alice"]
    assert all(" noted:" not in msg.content for msg in returned["messages"])
    alice_notes = visits[-1][1]
    assert alice_notes == (
        ["Alice noted: Check the annual period", "Alice noted: Please switch to Bob"]
        if remember
        else []
    )
    assert visits[2][1] == []  # Bob's first visit starts fresh.
    assert visits[3][1] == (["Bob noted: Please switch to Bob"] if remember else [])
    ask("New case", "case-2")
    assert visits[-1] == ("Alice", [])
    return alice_notes


if __name__ == "__main__":
    for mode in (None, True):
        print(
            f"child checkpointer={mode!r}, Alice's prior notes after handoff: {replay(mode)}"
        )
