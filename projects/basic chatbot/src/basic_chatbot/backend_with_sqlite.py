import os
import sqlite3
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver


# setting up the llm model and api key
load_dotenv()
api=os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    api_key=api,
    model="openai/gpt-oss-20b",
    temperature=0.25,
    reasoning_effort="low"
)


# defining the state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# the function of the node
def chat_model(state:ChatState):
    message=state["messages"]
    output=llm.invoke(message)
    return {"messages":[output]}


# setting up sqlite database
conn=sqlite3.connect("basic_chatbot.db",check_same_thread=False)
 #checkppip show langgraph-checkpoint-sqliteointer
checkpointer=SqliteSaver(conn=conn)

# graph building
graph=StateGraph(ChatState)

graph.add_node("chat_model",chat_model)

graph.add_edge(START,"chat_model")
graph.add_edge("chat_model",END)

workflow=graph.compile(checkpointer=checkpointer)

# response=workflow.invoke({"messages":HumanMessage(content="hello i am swapnil")},{"configurable":{"thread_id":"thread-01"}})
def retrieve_all_threads():
    all_threads=set()
    for ckpt in checkpointer.list(None):
        all_threads.add(ckpt.config["configurable"]["thread_id"])

    return list(all_threads)

