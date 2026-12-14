from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
import asyncio
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage,HumanMessage

load_dotenv()
api=os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    api_key=api,
    model="openai/gpt-oss-20b",
    temperature=0
)


SERVERS = {
    # custom build by me
    # local mcp server
    "Calculator MCP Server": {
        "transport": "stdio",
        "command": "C:/Users/LENOVO/.local/bin/uv.exe",
        "args": [
            "run",
            "fastmcp",
            "run",
            "D:/Ai-Engineering/mcp/local_mcp_server/calculator_mcp_server/main.py"
        ]
    },
    # remote mcp server
    "Expense Tracker":{
        "transport":"http",
        "url":"https://difficult-orange-finch.fastmcp.app/mcp"
    },

    # remote mcp server ( not built by me )
    "manim-server": {
        "transport": "stdio",   # required by MultiServerMCPClient
        "command": "C:/Users/LENOVO/anaconda3/envs/manim2/python.exe",
        "args": [
            "D:/Ai-Engineering/mcp/manim-mcp-server/src/manim_server.py"   # real path to the cloned repo
        ],
        "env": {
            "MANIM_EXECUTABLE": "C:/Users/LENOVO/anaconda3/envs/manim2/Scripts/manim.exe"
        },
    },
}



async def main():

    # created multiserver mcp client
    client = MultiServerMCPClient(SERVERS)

    # extracted the mcp server tools
    tools = await client.get_tools()

    # arranged the tools in a name key dict
    tools_by_name = {tool.name: tool for tool in tools}
    print("\n-------------------------------------------------\n")
    print(tools_by_name)
    print("\n-------------------------------------------------\n")

    # bind the model with the tools
    llm_with_tools = llm.bind_tools(tools)

    # message 
    messages = [HumanMessage(content="draw a rotating triangle in 3d coordinate system")]

    response = await llm_with_tools.ainvoke(messages)
    messages.append(response)  # the AI message that holds the tool call
    print("\n---------------------------------------------------------------\n")
    print(response)
    print("\n---------------------------------------------------------------\n")

    # if no tool call needed
    if not getattr(response,"tool_calls",None):
        print(response.content)
        return

    # for all the tool_calls -> we would invoke our tools by name and args and preserve the tool_messages
    for call in response.tool_calls:

        tool_result = await tools_by_name[call["name"]].ainvoke(call["args"])

        messages.append(
            ToolMessage(content=str(tool_result), tool_call_id=call["id"])
        )

        print("\n---------------------------------------------------------------\n")
        print(tool_result)
        print("\n---------------------------------------------------------------\n")

    final = await llm_with_tools.ainvoke(messages)
    print("Answer after tool calling : ",final)

if __name__ == "__main__":
    asyncio.run(main())


