import streamlit as st
from backend_with_sqlite_tools import workflow,retrieve_all_threads
from langchain_core.messages import HumanMessage,AIMessage,AIMessageChunk
import uuid



# --------------------------------utility functions-----------------------
def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
     thread_id=generate_thread_id()
     st.session_state["thread_id"]=thread_id
     st.session_state["message_history"]=[]
     add_thread(thread_id=st.session_state["thread_id"])
     
def add_thread(thread_id):
     if thread_id not in st.session_state["chat_threads"]:
          st.session_state["chat_threads"].append(thread_id)

def load_thread_convo(thread_id):
    state = workflow.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])



######################## streaming only the ai message ########################
def stream_final_answer(user_input):
    for message_chunk, metadata in workflow.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config=CONFIG,
        stream_mode="messages",
    ):
        # only the LLM node, not the tool node
        if metadata.get("langgraph_node") != "chat_model":
            continue
        # only AI chunks (skip ToolMessage etc.)
        if not isinstance(message_chunk, AIMessageChunk):
            continue
        # skip chunks that are building a tool call
        if message_chunk.tool_call_chunks:
            continue
        if message_chunk.content:
            yield message_chunk.content



# -------------------- session setup --------------------------------
if "message_history" not in st.session_state:
     st.session_state["message_history"]=[]

if "thread_id" not in st.session_state:
     st.session_state["thread_id"]=generate_thread_id()

if "chat_threads" not in st.session_state:
     st.session_state["chat_threads"]=retrieve_all_threads()

add_thread(thread_id=st.session_state["thread_id"])

# ----------------------------side bar ------------------------------
st.sidebar.title(" Langgraph chatbot")

if st.sidebar.button(" Start new conversation"):
     reset_chat()
     


st.sidebar.button(" My conversations ")
for thread_id in st.session_state["chat_threads"][::-1]:
    mg=load_thread_convo(thread_id=thread_id)
    label = mg[0].content[:20] if mg else thread_id

    if st.sidebar.button(label,key=thread_id):
         st.session_state["thread_id"]=thread_id
         messages=load_thread_convo(thread_id=thread_id)

         curr_thread_msg=[]
         for msg in messages:
              if isinstance(msg,HumanMessage):
                   role="user"
              elif isinstance(msg,AIMessage):
                   role="assistant"
              curr_thread_msg.append({"role":role,"content":msg.content})

         st.session_state["message_history"]=curr_thread_msg


# ----------------------------main ui ----------------------------------
# ----------------------------- message history -----------------------
for msg in st.session_state["message_history"]:
     with st.chat_message(msg["role"]):
          st.text(msg["content"])


# ------------------------------- new message and reply -------------------
user_input=st.chat_input("Type here ....")

# config={"configurable":{"thread_id":st.session_state["thread_id"]}}
CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chatbot turn",
    }


if user_input:

    st.session_state["message_history"].append({"role":"user","content":user_input})

    with st.chat_message("user"):
        st.text(user_input)

    with st.chat_message("assistant"):
            ai_message=st.write_stream(
                stream_final_answer(user_input=user_input)
            )

    st.session_state["message_history"].append({"role":"assistant","content":ai_message})