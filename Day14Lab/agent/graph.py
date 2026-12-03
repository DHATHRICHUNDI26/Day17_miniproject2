import os
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """
You are a helpdesk assistant. Use the available tools when needed:
- Use search_kb for HR leave-policy questions.
- Use get_ticket to look up an existing ticket.
- Use create_helpdesk_ticket when the user asks to create a ticket.
Ask the user for any required ticket details that are missing.
Never claim that a ticket was created unless the tool confirms success.
"""

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_steps: int
    max_tool_steps: int
    approved: bool


async def agent_node(state: AgentState, model):
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"],
    ]
    response = await model.ainvoke(messages)

    usage = dict(
        state.get(
            "model_usage",
            {"agent_input_tokens": 0, "agent_output_tokens": 0},
        )
    )
    response_usage = getattr(response, "usage_metadata", None) or {}

    usage["agent_input_tokens"] = usage.get("agent_input_tokens", 0) + int(
        response_usage.get("input_tokens", 0) or 0
    )
    usage["agent_output_tokens"] = usage.get("agent_output_tokens", 0) + int(
        response_usage.get("output_tokens", 0) or 0
    )

    return {
        "messages": [response],
        "model_usage": usage,
    }

def route_after_agent(state: AgentState):
    last_message = state["messages"][-1]
    return "guardrail" if getattr(last_message, "tool_calls", []) else END


def make_guardrail_node(tool_names):
    def guardrail_node(state: AgentState):
        last_message = state["messages"][-1]
        calls = getattr(last_message, "tool_calls", [])

        if len(calls) != 1:
            messages = [
                ToolMessage(
                    content="Please make one tool request at a time.",
                    tool_call_id=call["id"],
                )
                for call in calls
            ]
            return {"approved": False, "messages": messages}

        call = calls[0]
        tool_name = call["name"]

        if tool_name not in tool_names:
            return {
                "approved": False,
                "messages": [
                    ToolMessage(
                        content="That tool is not available.",
                        tool_call_id=call["id"],
                    )
                ],
            }

        if state["tool_steps"] >= state["max_tool_steps"]:
            return {
                "approved": False,
                "messages": [
                    ToolMessage(
                        content="The tool-call limit was reached.",
                        tool_call_id=call["id"],
                    )
                ],
            }

        if tool_name == "create_helpdesk_ticket":
            decision = interrupt({
                "type": "approval_required",
                "tool": tool_name,
                "arguments": call["args"],
                "message": "Approve creation of this ticket?",
            })

            if not isinstance(decision, dict) or not decision.get("approved"):
                return {
                    "approved": False,
                    "messages": [
                        ToolMessage(
                            content="Ticket creation was not approved.",
                            tool_call_id=call["id"],
                        )
                    ],
                }

        return {
            "approved": True,
            "tool_steps": state["tool_steps"] + 1,
        }

    return guardrail_node


def route_after_guardrail(state: AgentState):
    return "tools" if state["approved"] else "agent"


def build_graph(mcp_session):
    from mcp_tools import create_mcp_tools

    tools = create_mcp_tools(mcp_session)
    model = ChatGoogleGenerativeAI(
        model=MODEL,
        google_api_key=API_KEY,
        temperature=0,
    ).bind_tools(tools)

    builder = StateGraph(AgentState)
    async def run_agent_node(state: AgentState):
        return await agent_node(state, model)

    builder.add_node("agent", run_agent_node)
    builder.add_node("guardrail", make_guardrail_node({tool.name for tool in tools}))
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"guardrail": "guardrail", END: END},
    )
    builder.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {"tools": "tools", "agent": "agent"},
    )
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=MemorySaver())