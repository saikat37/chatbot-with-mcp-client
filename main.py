import asyncio
from dotenv import load_dotenv

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langchain.agents import create_agent

load_dotenv()

SERVERS = {
    "expense": {
        "transport": "streamable_http",
        "url": "https://expanse-tracker.fastmcp.app/mcp"
    }
}

async def main():
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()
    print("Available tools:", [t.name for t in tools])

    llm = ChatGroq(
        model="openai/gpt-oss-20b",  
        temperature=0,
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are an AI assistant that must use MCP tools whenever relevant.\n"
            "VALID tool names are: add_expense, list_expenses, summarize.\n"
            "Do NOT rename or modify tool names.\n"
            "For any expense-related question, call summarize.\n"
            "ALWAYS produce valid JSON function arguments."
        ),
    )

    result = await agent.ainvoke(
        {
            "messages": [
                {"role": "user", "content": "What is my total expense in food and dining?"}
            ]
        }
    )

    print("\nRaw agent result:\n", result)
    print("\nFinal response:\n", result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
