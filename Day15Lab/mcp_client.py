
import os
import sys
import time
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langfuse import get_client
from requests import session
import json
from contextvars import ContextVar

ACTIVE_REQUEST_USAGE = ContextVar("active_request_usage", default=None)



BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

SERVER_PATH = BASE_DIR / "mcp_server.py"

load_dotenv(ROOT_DIR / ".env")

AUTH_TOKEN = os.getenv("MCP_AUTH_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

if not AUTH_TOKEN:
    raise ValueError("MCP_AUTH_TOKEN is missing")

if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
    raise ValueError("Langfuse credentials are missing")

langfuse = get_client()


server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(SERVER_PATH)],
    env={
        **os.environ,
        "MCP_AUTH_TOKEN": AUTH_TOKEN,
        "GEMINI_API_KEY": GEMINI_API_KEY
    }
)


@asynccontextmanager
async def run_mcp_client():

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            tools = await session.list_tools()

            print("Connected to MCP server")
            print("Available tools:")

            for tool in tools.tools:
                print("-", tool.name)

            yield session


async def call_mcp_tool(session, tool_name, arguments):
    start_time = time.perf_counter()

    with langfuse.start_as_current_observation(
        as_type="tool",
        name=f"mcp-{tool_name}",
        input=arguments,
    ) as observation:
        try:
            result = await session.call_tool(
                tool_name,
                arguments={
                    **arguments,
                    "token": AUTH_TOKEN,
                },
            )

            if result.isError:
                raise RuntimeError(str(result.content))

            latency_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )

            metadata = {
                "tool_name": tool_name,
                "latency_ms": latency_ms,
            }

            # Add RAG usage to this chatbot request's usage totals.
            if tool_name == "search_kb":
                active_usage = ACTIVE_REQUEST_USAGE.get()

                if active_usage is not None:
                    for item in result.content:
                        text_value = getattr(item, "text", None)
                        if not text_value:
                            continue

                        try:
                            payload = json.loads(text_value)
                        except (TypeError, json.JSONDecodeError):
                            continue

                        rag_usage = payload.get("usage", {})
                        cache = payload.get("embedding_cache", {})

                        active_usage["rag_input_tokens"] += int(
                            rag_usage.get("generation_input_tokens", 0) or 0
                        )
                        active_usage["rag_output_tokens"] += int(
                            rag_usage.get("generation_output_tokens", 0) or 0
                        )
                        active_usage["embedding_input_tokens"] += int(
                            rag_usage.get("embedding_input_tokens", 0) or 0
                        )
                        active_usage["cache_hits"] += int(
                            cache.get("hits", 0) or 0
                        )
                        active_usage["cache_misses"] += int(
                            cache.get("misses", 0) or 0
                        )

                        metadata["rag_usage"] = rag_usage
                        metadata["embedding_cache"] = cache
                        metadata["estimated_cost_usd"] = payload.get(
                            "estimated_cost_usd",
                            0.0,
                        )
                        break

            observation.update(
                output=str(result.content),
                metadata=metadata,
            )

            print(f"\n{tool_name} latency: {latency_ms} ms")
            return result.content

        except Exception as exc:
            observation.update(
                level="ERROR",
                status_message=str(exc),
                metadata={"tool_name": tool_name},
            )
            raise


async def main():
    from langgraph.types import Command

    day14_path = BASE_DIR.parent / "Day14Lab"
    if str(day14_path) not in sys.path:
        sys.path.insert(0, str(day14_path))

    from agent.graph import build_graph

    try:
        async with run_mcp_client() as session:
            graph = build_graph(session)
            config = {
                "configurable": {
                    "thread_id": "day15-helpdesk-chat"
                }
            }

            print("Helpdesk chatbot is ready. Type 'exit' to quit.")

            while True:
                user_input = input("\nYou: ").strip()

                if user_input.lower() in {"exit", "quit"}:
                    print("Exiting helpdesk chatbot.")
                    break

                if not user_input:
                    continue

                request_started = time.perf_counter()
                request_usage = {
                    "rag_input_tokens": 0,
                    "rag_output_tokens": 0,
                    "embedding_input_tokens": 0,
                    "cache_hits": 0,
                    "cache_misses": 0,
                }
                usage_context = ACTIVE_REQUEST_USAGE.set(request_usage)

                try:
                    with langfuse.start_as_current_observation(
                        as_type="generation",
                        name="helpdesk-request",
                        model=os.getenv(
                            "GEMINI_MODEL",
                            "gemini-3.5-flash-lite",
                        ),
                        input={"question": user_input},
                    ) as request_observation:
                        try:
                            result = await graph.ainvoke(
                                {
                                    "messages": [
                                        {
                                            "role": "user",
                                            "content": user_input,
                                        }
                                    ],
                                    "tool_steps": 0,
                                    "max_tool_steps": 5,
                                    "approved": False,
                                    "trajectory": [],
                                    "model_usage": {
                                        "agent_input_tokens": 0,
                                        "agent_output_tokens": 0,
                                    },
                                },
                                config=config,
                            )

                            while "__interrupt__" in result:
                                for item in result["__interrupt__"]:
                                    print("\nApproval required:")
                                    print(item.value)

                                approved = (
                                    input(
                                        "Approve this ticket creation? (yes/no): "
                                    )
                                    .strip()
                                    .lower()
                                    in {"yes", "y"}
                                )

                                result = await graph.ainvoke(
                                    Command(resume={"approved": approved}),
                                    config=config,
                                )

                            answer = result["messages"][-1].content or ""
                            agent_usage = result.get("model_usage", {})

                            agent_input_tokens = int(
                                agent_usage.get("agent_input_tokens", 0) or 0
                            )
                            agent_output_tokens = int(
                                agent_usage.get("agent_output_tokens", 0) or 0
                            )

                            total_input_tokens = (
                                agent_input_tokens
                                + request_usage["rag_input_tokens"]
                            )
                            total_output_tokens = (
                                agent_output_tokens
                                + request_usage["rag_output_tokens"]
                            )
                            embedding_tokens = request_usage[
                                "embedding_input_tokens"
                            ]

                            # Paid-tier estimate in USD.
                            input_cost = total_input_tokens * 0.30 / 1_000_000
                            output_cost = total_output_tokens * 2.50 / 1_000_000
                            embedding_cost = embedding_tokens * 0.15 / 1_000_000
                            total_cost = input_cost + output_cost + embedding_cost

                            request_observation.update(
                                output=answer,
                                usage_details={
                                    "input": total_input_tokens,
                                    "output": total_output_tokens,
                                    "embedding_input": embedding_tokens,
                                    "total": (
                                        total_input_tokens
                                        + total_output_tokens
                                        + embedding_tokens
                                    ),
                                },
                                cost_details={
                                    "input": input_cost,
                                    "output": output_cost,
                                    "embedding_input": embedding_cost,
                                    "total": total_cost,
                                },
                                metadata={
                                    "success": True,
                                    "latency_ms": round(
                                        (
                                            time.perf_counter()
                                            - request_started
                                        ) * 1000,
                                        2,
                                    ),
                                    "estimated_cost_usd": total_cost,
                                    "cost_basis": "published_paid_tier_estimate",
                                    "embedding_cache_hits": request_usage[
                                        "cache_hits"
                                    ],
                                    "embedding_cache_misses": request_usage[
                                        "cache_misses"
                                    ],
                                },
                            )

                            print(f"\nHelpdesk: {answer}")

                        except Exception as exc:
                            request_observation.update(
                                level="ERROR",
                                status_message=str(exc),
                                metadata={"success": False},
                            )
                            raise
                finally:
                    ACTIVE_REQUEST_USAGE.reset(usage_context)

    finally:
        langfuse.flush()
if __name__ == "__main__":
    import asyncio
    sys.modules.setdefault("mcp_client", sys.modules[__name__])
    asyncio.run(main())
