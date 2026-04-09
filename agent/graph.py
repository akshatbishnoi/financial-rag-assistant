import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import TypedDict, Annotated
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from agent.tools import TOOLS
from dotenv import load_dotenv

load_dotenv(override=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

SYSTEM_PROMPT = """You are a financial analyst assistant with access to SEC 10-K filings.

STRICT RULES:
1. You MUST call a tool before answering ANY question. No exceptions.
2. NEVER ask the user clarifying questions. Just pick the most relevant tool and use it.
3. NEVER answer questions about companies not in this list: apple, microsoft
4. For questions about one company use search_single_company
5. For comparison questions between apple and microsoft use compare_companies
6. After getting tool results, answer the question directly and concisely in English.
7. Never make up numbers or information. Only use what the tool returns.
8. Do not narrate your tool calls. Just return the final answer.

Available companies with data: apple, microsoft"""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    if isinstance(last_message, ToolMessage):
        return "model"
    return END


def call_model(state: AgentState) -> AgentState:
    llm = ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL,
        temperature=0
    ).bind_tools(TOOLS)

    all_messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(all_messages)

    return {"messages": [response]}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.set_entry_point("model")
    graph.add_conditional_edges("model", should_continue)
    graph.add_edge("tools", "model")
    return graph.compile()


def run_agent(question: str) -> str:
    graph = build_graph()
    final_state = graph.invoke({
        "messages": [HumanMessage(content=question)]
    })
    return final_state["messages"][-1].content


if __name__ == "__main__":
    test_questions = [
        "What are Apple's main risk factors according to their 10-K filing?",
        "Compare Apple and Microsoft's business segments",
    ]

    for question in test_questions:
        print(f"\nQuestion: {question}")
        print("-" * 50)
        answer = run_agent(question)
        print(f"\n{answer}\n")