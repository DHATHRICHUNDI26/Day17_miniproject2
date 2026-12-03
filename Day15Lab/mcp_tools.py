
from langchain_core.tools import tool
from mcp_client import call_mcp_tool


def create_mcp_tools(session):

    @tool
    async def search_kb(question: str) -> str:
        """Search the HR Leave Policy knowledge base."""

        result = await call_mcp_tool(
            session,
            "search_kb",
            {"question": question}
        )

        return str(result)

    @tool
    async def get_ticket(ticket_id: int) -> str:
        """Retrieve an existing helpdesk ticket using its ID."""

        result = await call_mcp_tool(
            session,
            "get_ticket",
            {"ticket_id": ticket_id}
        )

        return str(result)

    @tool
    async def create_helpdesk_ticket(
        requester: str,
        title: str,
        description: str,
        priority: str
    ) -> str:
        """Request creation of a helpdesk ticket. Human approval is required."""

        result = await call_mcp_tool(
            session,
            "create_helpdesk_ticket",
            {
                "requester": requester,
                "title": title,
                "description": description,
                "priority": priority,
                "approved": True
            }
        )

        return str(result)

    return [
        search_kb,
        get_ticket,
        create_helpdesk_ticket
    ]
