import os
import tempfile
import asyncio
import threading
import queue
import requests
import httpx
import aiosqlite

from pathlib import Path
from typing import Optional, TypedDict, Annotated

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig      # NEW: lets a tool see the thread_id
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage
)

from langchain_tavily import TavilySearch
from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


# HITL for a specific tool task
from langgraph.types import interrupt,Command


# -------------------- setting up the llm model and api key ---------------------
load_dotenv()
api=os.getenv("GROQ_API_KEY")
tavily_api_key=os.getenv("TAVILY_API_KEY")
weather_api_key=os.getenv("WEATHER_API_KEY")
stock_api_key=os.getenv("STOCK_API_KEY")


llm = ChatGroq(
    api_key=api,
    model="openai/gpt-oss-20b",
    temperature=0.25,
    reasoning_effort="low"
)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# ----------------------------------- RAG: one PDF per chat thread -------------------------------
# NEW: a dictionary that remembers the vector store of each chat.
#      key = thread_id, value = the Chroma vector store of the PDF uploaded in that chat
#      (rag_tool uses this later to find the right PDF)
_THREAD_STORES = {}


def ingest_pdf(file_bytes:bytes,thread_id:str,filename:Optional[str]=None)->dict:

    if not file_bytes:
        raise ValueError("No file byte found")

    # PyPDFLoader needs a file path, so save the uploaded bytes in a temporary file first
    with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path=temp_file.name

    try:

        # load pdf
        loader=PyPDFLoader(temp_path)
        docs=loader.load()

        #splitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks=splitter.split_documents(docs)

        # NEW: if this chat already had a PDF, delete the old one (otherwise the two PDFs get mixed)
        old_store=_THREAD_STORES.get(str(thread_id))
        if old_store is not None:
            old_store.delete_collection()

        #vector store
        # CHANGED: every chat gets its own collection name, so PDFs of different chats never mix
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=f"thread_{thread_id}",
        )

        # NEW: remember the vector store, so rag_tool can use it later
        # (before, the retriever was created here and then thrown away)
        _THREAD_STORES[str(thread_id)]=vector_store

        return {"filename":filename,"pages":len(docs),"chunks":len(chunks)}   # NEW: info for the frontend

    except Exception as e:
        raise ValueError(f"Error while storing the document in vector store : {str(e)}")

    finally:
        Path(temp_path).unlink(missing_ok=True)   # NEW: delete the temporary file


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


# CHANGED: the tool gets a `config` argument. The LLM never fills it,
#          LangGraph passes it automatically, and it tells us which chat is asking.
@tool
def rag_tool(query:str, config:RunnableConfig)->dict:
    """
    Search the PDF that the user uploaded in this chat and return the most relevant passages.
    Use this tool when the user asks factual or conceptual questions
    that might be answered from the uploaded document.
    """
    thread_id=str(config["configurable"]["thread_id"])   # NEW: which chat is calling
    vector_store=_THREAD_STORES.get(thread_id)           # NEW: that chat's PDF

    # NEW: no PDF uploaded in this chat yet
    if vector_store is None:
        return {"query":query,"error":"No PDF has been uploaded in this chat yet."}

    retriever=vector_store.as_retriever(search_type="similarity",search_kwargs={"k": 4})   # CHANGED: search_type (was "search")
    result=retriever.invoke(query)

    # CHANGED: return plain text and page numbers (before it returned Document objects)
    return {
        "query":query,
        "content":[doc.page_content for doc in result],
        "pages":[doc.metadata.get("page",0)+1 for doc in result],
    }


@tool
def get_stock_price(company):
    """
        get the current stock price of the company using this tool
        return the response
    """
    company="AAPL"
    url=f"https://api.apilayer.net/marketstack/v2/eod?access_key={stock_api_key}&symbols={company}"
    response=requests.get(url)

    data=response.json()["data"][0]
    return {
        "name":data["name"],
        "price":data["close"],
        "date":data["date"]
    }

@tool
def buy_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes" / anything else).
    """
    # This pauses the graph and returns control to the caller
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }
    
    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {symbol} was declined by human.",
            "symbol": symbol,
            "quantity": quantity,
        }



tools=[search_tool,calculator,get_weather_data,rag_tool,buy_stock,get_stock_price]   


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
# bridge between sync Streamlit and the async graph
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


# no argument, and a normal function (the frontend calls it without await)
def retrieve_all_threads():
    async def _get():
        all_threads = set()
        async for ckpt in checkpointer.alist(None):
            all_threads.add(ckpt.config["configurable"]["thread_id"])
        return list(all_threads)
    return run_async(_get())


# quick test without Streamlit:  python backend_with_sqlite_tools_mcp.py
if __name__=="__main__":
    config = {"configurable": {"thread_id": "thread-test"}}
    response = run_async(chatbot.ainvoke(
        {"messages": [HumanMessage(content="what is the product of 5 and 5")]},
        config=config,
    ))
    print(response["messages"][-1].content)
    run_async(checkpointer.conn.close())