import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver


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
    output=llm.invoke(message).content
    return {"messages":[output]}


# graph building 
checkpointer=InMemorySaver()
graph=StateGraph(ChatState)

graph.add_node("chat_model",chat_model)

graph.add_edge(START,"chat_model")
graph.add_edge("chat_model",END)

workflow=graph.compile(checkpointer=checkpointer)

