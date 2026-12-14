import os
import aiosqlite
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
import requests
import httpx

# async
import asyncio
import threading   # NEW
import queue       # NEW

from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch

from langchain_mcp_adapters.client import MultiServerMCPClient

# -------------------- setting up the llm model and api key ---------------------
load_dotenv()
api=os.getenv("GROQ_API_KEY")
tavily_api_key=os.getenv("TAVILY_API_KEY")
weather_api_key=os.getenv("WEATHER_API_KEY")


llm = ChatGroq(
    api_key=api,
    model="openai/gpt-oss-20b",
    temperature=0.25,
    reasoning_effort="low"
)

# ---------------------------------- tools ------------------------------------
search_tool=TavilySearch(max_results=5)

@tool
def calculator(first_num:float,last_num:float,operation:str)->dict:
    """
    Perform a basic arithmatic operation on two numbers supported add,substraction,multiplication,division
    """
    try:
        if operation=="add":
            result=first_num+last_num
        elif operation=="substraction":
            result=first_num-last_num
        elif operation=="multiplication":
            result=first_num*last_num
        elif operation=="division":
            if last_num==0:
                return {"error":f"can not perform {operation}"}
            result=first_num/last_num
        else:
            return {"error":f"unsupported operation : {operation}"}

        return {"first_num":first_num,"last_num":last_num,"operation":operation,"result":result}
    except Exception as e:
        return {"error":f"error {str(e)}"}


@tool
async def get_weather_data(city: str) -> str:
    """Get the current weather for a city. Input: the city name only, e.g. 'Dhaka'."""
    url = "http://api.weatherstack.com/current"
    params = {"access_key": weather_api_key, "query": city}

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(url, params=params)
    data = resp.json()

    if "current" not in data:
        return f"Weather lookup failed: {data.get('error', data)}"

    c = data["current"]
    return (
        f"{data['location']['name']}, {data['location']['country']}: "
        f"{c['temperature']}°C, {', '.join(c['weather_descriptions'])}, "
        f"feels like {c['feelslike']}°C, humidity {c['humidity']}%, "
        f"wind {c['wind_speed']} km/h"
    )

tools=[search_tool,calculator,get_weather_data]


# ------------------------------------- MCP client ----------------------------------------
SERVERS = {
    "Expense Tracker MCP Server": {
        "transport": "stdio",
        "command": "D:/Ai-Engineering/mcp/local_mcp_server/expense_tracker_server/.venv/Scripts/python.exe",
        "args": [
            "D:/Ai-Engineering/mcp/local_mcp_server/expense_tracker_server/main.py"
        ],
    },
}

client=MultiServerMCPClient(SERVERS)


# ----------------------------- defining the state -------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def build_graph():

    # ---------------mcp tools and binding with llm
    mcp_tools=await client.get_tools()
    all_tools=tools+mcp_tools

    print([t.name for t in all_tools])
    llm_with_tools=llm.bind_tools(tools=all_tools)

    #----------------------------- function of node------------------------------------
    async def chat_model(state: ChatState):
        output = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [output]}

    tool_node = ToolNode(tools=all_tools)

    # -----------------------------checkpointer with database-----------------------------------
    conn = await aiosqlite.connect("basic_chatbot.db")
    checkpointer = AsyncSqliteSaver(conn)

    #----------------------------graph building------------------------------
    graph = StateGraph(ChatState)
    graph.add_node("chat_model", chat_model)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_model")
    graph.add_conditional_edges("chat_model", tools_condition)
    graph.add_edge("tools", "chat_model")

    return graph.compile(checkpointer=checkpointer), checkpointer


# =====================================================================================
# NEW: bridge between sync Streamlit and the async graph
# =====================================================================================

# 1) one event loop that runs forever in a background thread
_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()

# 2) run any async function on that loop and wait for its result
def run_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()

# 3) build the graph ONCE when this file is first imported
chatbot, checkpointer = run_async(build_graph())
workflow = chatbot   # the frontend uses the name "workflow"

# 4) turn the async stream into a normal (sync) generator for Streamlit
def stream_sync(inputs, config):
    q = queue.Queue()
    DONE = object()

    async def producer():
        try:
            async for item in chatbot.astream(inputs, config=config, stream_mode="messages"):
                q.put(item)
        except Exception as e:
            q.put(e)
        q.put(DONE)

    asyncio.run_coroutine_threadsafe(producer(), _loop)

    while True:
        item = q.get()
        if item is DONE:
            break
        if isinstance(item, Exception):
            raise item
        yield item


# CHANGED: no argument now, and it is a normal function (the frontend calls it without await)
def retrieve_all_threads():
    async def _get():
        all_threads = set()
        async for ckpt in checkpointer.alist(None):
            all_threads.add(ckpt.config["configurable"]["thread_id"])
        return list(all_threads)
    return run_async(_get())


# CHANGED: quick test without Streamlit:  python backend_with_sqlite_tools_mcp.py
if __name__=="__main__":
    config = {"configurable": {"thread_id": "thread-test"}}
    response = run_async(chatbot.ainvoke(
        {"messages": [HumanMessage(content="what is the product of 5 and 5")]},
        config=config,
    ))
    print(response["messages"][-1].content)
    run_async(checkpointer.conn.close())