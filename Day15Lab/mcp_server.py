import os
import secrets
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field


# Load Day 15 environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Existing project locations
DAY13_PATH = BASE_DIR.parent / "Day13Lab"
DAY14_PATH = BASE_DIR.parent / "Day14Lab"

if not DAY13_PATH.exists():
    raise FileNotFoundError(f"Day 13 folder not found: {DAY13_PATH}")

if not DAY14_PATH.exists():
    raise FileNotFoundError(f"Day 14 folder not found: {DAY14_PATH}")

sys.path.insert(0, str(DAY13_PATH))
sys.path.insert(0, str(DAY14_PATH))

# Existing Day 13 and Day 14 functions
from rag_v2 import search_kb as day13_search_kb
from tools.it_tools import check_ticket, create_ticket


mcp = FastMCP("Helpdesk MCP Server")


def require_auth(token: str) -> None:
    expected = os.getenv("MCP_AUTH_TOKEN")

    if not expected or not token:
        raise PermissionError("Authentication required")

    if not secrets.compare_digest(token, expected):
        raise PermissionError("Invalid authentication token")


class TicketInput(BaseModel):
    requester: str = Field(min_length=3, max_length=64)
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=1000)
    priority: str = Field(default="Medium")


@mcp.tool()
def search_kb(question: str, token: str) -> dict:
    """Search the HR Leave Policy knowledge base."""
    require_auth(token)

    question = question.strip()
    if not question or len(question) > 1000:
        raise ValueError("Question must contain 1-1000 characters")

    return day13_search_kb(question, k=3)


@mcp.tool()
def get_ticket(ticket_id: int, token: str) -> dict:
    """Retrieve an existing helpdesk ticket."""
    require_auth(token)

    if ticket_id <= 0:
        raise ValueError("Ticket ID must be positive")

    return check_ticket(ticket_id)


@mcp.tool()
def create_helpdesk_ticket(
    requester: str,
    title: str,
    description: str,
    priority: str,
    approved: bool,
    token: str,
) -> dict:
    """Create a helpdesk ticket after explicit user approval."""
    require_auth(token)

    if approved is not True:
        return {
            "status": "approval_required",
            "message": "Explicit user approval is required.",
        }

    ticket = TicketInput(
        requester=requester.strip(),
        title=title.strip(),
        description=description.strip(),
        priority=priority.strip(),
    )

    if ticket.priority not in {"Low", "Medium", "High"}:
        raise ValueError("Priority must be Low, Medium or High")

    return create_ticket(
        requester=ticket.requester,
        title=ticket.title,
        description=ticket.description,
        priority=ticket.priority,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")