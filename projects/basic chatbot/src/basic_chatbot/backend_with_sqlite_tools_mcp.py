import os
import sqlite3
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
import requests

# async
import asyncio


from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch

# from fastmcp import FastMCP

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
def get_weather_data(city: str) -> str:
    """Get the current weather for a city. Input: the city name only, e.g. 'Dhaka'."""
    url = "http://api.weatherstack.com/current"  # free plan supports http only
    params = {"access_key": weather_api_key, "query": city}
    data = requests.get(url, params=params, timeout=15).json()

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

# llm with binded tools
llm_with_tools=llm.bind_tools(tools=tools)
 


# ------------------------------------- MCP client ----------------------------------------

SERVERS=[

]





# ----------------------------- defining the state -------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]



# response=workflow.invoke({"messages":HumanMessage(content="hello i am swapnil")},{"configurable":{"thread_id":"thread-01"}})
def retrieve_all_threads():
    all_threads=set()
    for ckpt in checkpointer.list(None):
        all_threads.add(ckpt.config["configurable"]["thread_id"])

    return list(all_threads)



def build_graph():
    # -------------------------------  the function of the node -----------------------
    # chat node
    async def chat_model(state:ChatState):
        message=state["messages"]
        output=await llm_with_tools.ainvoke(message)
        return {"messages":[output]}

    # tool node
    tool_node=ToolNode(tools=tools)


    # ---------------------------------- setting up sqlite database ----------------------------
    conn=sqlite3.connect("basic_chatbot.db",check_same_thread=False)
    #checkppip show langgraph-checkpoint-sqliteointer
    checkpointer=SqliteSaver(conn=conn)


    # ------------------------------ graph building ----------------------------------------
    graph=StateGraph(ChatState)

    graph.add_node("chat_model",chat_model)
    graph.add_node("tools",tool_node)

    graph.add_edge(START,"chat_model")
    graph.add_conditional_edges("chat_model",tools_condition)
    graph.add_edge("tools","chat_model")


    chatbot=graph.compile(checkpointer=checkpointer)

    return chatbot

async def main():
    chatbot=build_graph()
    response=await chatbot.ainvoke({"messages":HumanMessage(content="what is the product of 2 and 3")})
    print(response)

if __name__=="__main__":
    asyncio.run(main())