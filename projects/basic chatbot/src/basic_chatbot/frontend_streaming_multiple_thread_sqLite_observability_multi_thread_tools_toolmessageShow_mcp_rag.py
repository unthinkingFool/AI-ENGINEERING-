import streamlit as st
# NEW (RAG): ingest_pdf added to the import
from backend_with_sqlite_tools_mcp_rag import workflow, retrieve_all_threads, run_async, stream_sync, ingest_pdf
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, ToolMessage
import uuid


# -------------------------------- utility functions -----------------------
def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = []
    add_thread(thread_id=st.session_state["thread_id"])


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_thread_convo(thread_id):
    # async version (aget_state) run through run_async
    state = run_async(workflow.aget_state(config={"configurable": {"thread_id": thread_id}}))
    return state.values.get("messages", [])


######################## streaming the ai message + tool activity ########################
def stream_final_answer(user_input, status):
    used_tool = False
    # stream_sync instead of workflow.stream (stream_mode is set inside it)
    for message_chunk, metadata in stream_sync(
        {"messages": [HumanMessage(content=user_input)]},
        config=CONFIG,
    ):
        # 1) a tool RESULT came back (comes from the tool node, so check it first)
        if isinstance(message_chunk, ToolMessage):
            used_tool = True
            status.write(f"✅ **{message_chunk.name}** returned:")
            status.code(str(message_chunk.content)[:300])
            status.update(label="Processing tool results...", state="running")
            continue

        # only the LLM node from here on
        if metadata.get("langgraph_node") != "chat_model":
            continue

        # only AI chunks
        if not isinstance(message_chunk, AIMessageChunk):
            continue

        # 2) the model is CALLING a tool
        if message_chunk.tool_call_chunks:
            for tc in message_chunk.tool_call_chunks:
                if tc.get("name"):  # the name only arrives on the first chunk
                    used_tool = True
                    status.write(f"🔧 Calling tool: **{tc['name']}**")
                    status.update(label=f"Using tool: {tc['name']}...", state="running")
            continue

        # 3) normal answer text
        if message_chunk.content:
            yield message_chunk.content

    status.update(
        label="Used tools" if used_tool else "Answered directly",
        state="complete",
        expanded=False,
    )


# -------------------- session setup --------------------------------
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

# NEW (RAG): remembers which PDF was uploaded in which chat  ->  {thread_id: info}
if "pdf_info" not in st.session_state:
    st.session_state["pdf_info"] = {}

add_thread(thread_id=st.session_state["thread_id"])


# ---------------------------- side bar ------------------------------
st.sidebar.title(" Langgraph chatbot")

# NEW (RAG): an empty box reserved at the TOP of the sidebar.
# We fill it further down (after the conversation buttons ran),
# so it always belongs to the chat that is really selected.
upload_box = st.sidebar.container()

if st.sidebar.button(" Start new conversation"):
    reset_chat()

st.sidebar.button(" My conversations ")
for thread_id in st.session_state["chat_threads"][::-1]:
    mg = load_thread_convo(thread_id=thread_id)
    label = mg[0].content[:20] if mg else thread_id

    if st.sidebar.button(label, key=thread_id):
        st.session_state["thread_id"] = thread_id
        messages = load_thread_convo(thread_id=thread_id)

        curr_thread_msg = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            elif isinstance(msg, AIMessage):
                role = "assistant"
            else:
                continue  # skip ToolMessage etc.

            # skip AI messages that only contain tool calls (no text)
            if not msg.content:
                continue

            curr_thread_msg.append({"role": role, "content": msg.content})

        st.session_state["message_history"] = curr_thread_msg


# NEW (RAG): fill the upload box -------------------------------------------
with upload_box:
    tid = st.session_state["thread_id"]

    # one upload button per chat (the key contains the thread id)
    uploaded = st.file_uploader("Upload a PDF for this chat", type="pdf", key=f"uploader_{tid}")
    info = st.session_state["pdf_info"].get(tid)

    # index the PDF only if it is new for this chat
    # (Streamlit re-runs the script on every click, so without this check it would re-index every time)
    if uploaded and (info is None or info["filename"] != uploaded.name):
        try:
            with st.spinner("Reading the PDF..."):
                info = ingest_pdf(uploaded.getvalue(), tid, uploaded.name)
            st.session_state["pdf_info"][tid] = info
        except ValueError as e:
            st.error(str(e))
            info = None

    if info:
        st.success(f"📄 {info['filename']}: {info['pages']} pages, {info['chunks']} chunks")


# ---------------------------- main ui ----------------------------------
for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.text(msg["content"])


# ------------------------------- new message and reply -------------------
user_input = st.chat_input("Type here ....")

CONFIG = {
    "configurable": {"thread_id": st.session_state["thread_id"]},
    "metadata": {"thread_id": st.session_state["thread_id"]},
    "run_name": "chatbot turn",
}


if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.text(user_input)

    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=True)
        ai_message = st.write_stream(
            stream_final_answer(user_input=user_input, status=status)
        )

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})