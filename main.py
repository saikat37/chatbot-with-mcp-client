import asyncio
from dotenv import load_dotenv

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langchain.agents import create_agent  # ⬅️ v1-style agent

load_dotenv()

SERVERS = { 
    "expense": {
        "transport": "streamable_http",  # or "sse"
        "url": "https://expanse-tracker.fastmcp.app/mcp"
    }
}


async def main():
    # 1️⃣ Connect to MCP servers and get tools
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()   # returns LangChain tools
    print("Available tools:", [t.name for t in tools])

    # 2️⃣ Your Groq LLM
    llm = ChatGroq(
        model="openai/gpt-oss-20b",  # or whichever Groq model you’re actually using
        temperature=0,
    )

    # 3️⃣ Create the agent (this is the v1 replacement for a ReAct agent)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are an AI assistant that helps the user with their expenses. "
            "Whenever the user asks about expenses, budgets, or reports, "
            "you MUST call the appropriate MCP expense tools and then explain the result."
        ),
    )

    # 4️⃣ Ask your question – agent will decide when/how to call tools
    query = "what is my total expense in food and dining?"

    result = await agent.ainvoke(
        {
            "messages": [
                {"role": "user", "content": query}
            ]
        }
    )

    # 5️⃣ See whole agent state (for debugging)
    print("\nRaw agent result:\n", result)

    # 6️⃣ Just final answer text
    final_msg = result["messages"][-1]
    print("\nFinal response:\n", final_msg.content)


if __name__ == "__main__":
    asyncio.run(main())
