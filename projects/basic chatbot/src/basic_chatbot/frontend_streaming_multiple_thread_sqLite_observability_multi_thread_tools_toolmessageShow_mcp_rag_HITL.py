import uuid

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, ToolMessage
from langgraph.types import Command

from backend_with_sqlite_tools_mcp_rag_HITL import (
    workflow,
    retrieve_all_threads,
    run_async,
    stream_sync,
    ingest_pdf,
)


# =====================================================================
# 1. HELPER FUNCTIONS
# =====================================================================

def generate_thread_id():
    return str(uuid.uuid4())


def make_config(thread_id):
    """LangGraph config: tells the graph which chat (thread) we are talking to."""
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "run_name": "chatbot turn",
    }


def add_thread(thread_id):
    """Remember a thread in the sidebar list (no duplicates)."""
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():
    """Start a brand-new empty conversation."""
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = []
    add_thread(thread_id)


def load_thread_messages(thread_id):
    """Read all saved messages of a thread from the SQLite checkpointer."""
    state = run_async(workflow.aget_state(config={"configurable": {"thread_id": thread_id}}))
    return state.values.get("messages", [])


def messages_to_history(messages):
    """
    Convert LangChain messages into the simple dicts the UI shows:
        {"role": "user" | "assistant", "content": "..."}
    Tool messages and AI messages that only contain tool calls are skipped.
    """
    history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            continue  # ToolMessage etc.

        if not msg.content:
            continue  # AI message with only tool calls, no text

        history.append({"role": role, "content": msg.content})
    return history


def get_pending_interrupt(thread_id):
    """
    HITL: if this chat is paused waiting for a human decision,
    return the question (e.g. "Approve buying 5 shares of AAPL? (yes/no)").
    Otherwise return None.
    """
    state = run_async(workflow.aget_state(config={"configurable": {"thread_id": thread_id}}))
    for task in state.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


# =====================================================================
# 2. STREAMING THE ANSWER + TOOL ACTIVITY
# =====================================================================

def stream_response(inputs, config, status):
    """
    Run the graph and yield the answer text piece by piece.
    Tool activity is written into the `status` box on the way.

    `inputs` is either
        {"messages": [HumanMessage(...)]}   -> a new user message
        Command(resume="yes" / "no")        -> the answer to a HITL question
    """
    used_tool = False

    for chunk, metadata in stream_sync(inputs, config=config):

        # A) a tool RESULT came back (comes from the tool node, so check it first)
        if isinstance(chunk, ToolMessage):
            used_tool = True
            status.write(f"✅ **{chunk.name}** returned:")
            status.code(str(chunk.content)[:300])
            status.update(label="Processing tool results...", state="running")
            continue

        # From here on we only care about the LLM node and its AI chunks
        if metadata.get("langgraph_node") != "chat_model":
            continue
        if not isinstance(chunk, AIMessageChunk):
            continue

        # B) the model is CALLING a tool
        if chunk.tool_call_chunks:
            for tc in chunk.tool_call_chunks:
                if tc.get("name"):  # the name only arrives in the first chunk
                    used_tool = True
                    status.write(f"🔧 Calling tool: **{tc['name']}**")
                    status.update(label=f"Using tool: {tc['name']}...", state="running")
            continue

        # C) normal answer text
        if chunk.content:
            yield chunk.content

    status.update(
        label="Used tools" if used_tool else "Answered directly",
        state="complete",
        expanded=False,
    )


def run_assistant_turn(inputs, config, status_label):
    """
    Show the assistant bubble, stream the answer into it,
    and save the final text in the message history.
    Used for both normal messages and HITL resumes.
    """
    with st.chat_message("assistant"):
        status = st.status(status_label, expanded=True)
        answer = st.write_stream(stream_response(inputs, config, status))

    # If the graph paused for approval, there is no answer text -> don't save an empty message
    if answer:
        st.session_state["message_history"].append({"role": "assistant", "content": answer})


# =====================================================================
# 3. SESSION SETUP
# =====================================================================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

# RAG: remembers which PDF was uploaded in which chat -> {thread_id: info}
if "pdf_info" not in st.session_state:
    st.session_state["pdf_info"] = {}

add_thread(st.session_state["thread_id"])


# =====================================================================
# 4. SIDEBAR
# =====================================================================

st.sidebar.title(" Langgraph chatbot")

# Reserve a spot at the TOP of the sidebar for the PDF upload.
# We fill it at the end of this section, after the conversation buttons have run,
# so it always belongs to the chat that is really selected.
upload_box = st.sidebar.container()

# ---- new conversation button ----
if st.sidebar.button(" Start new conversation"):
    reset_chat()

# ---- list of old conversations (newest first) ----
st.sidebar.button(" My conversations ")

for thread_id in st.session_state["chat_threads"][::-1]:
    messages = load_thread_messages(thread_id)
    label = messages[0].content[:20] if messages else thread_id

    if st.sidebar.button(label, key=thread_id):
        st.session_state["thread_id"] = thread_id
        st.session_state["message_history"] = messages_to_history(messages)

# ---- fill the PDF upload box (RAG) ----
with upload_box:
    current_tid = st.session_state["thread_id"]

    # one uploader per chat (the key contains the thread id)
    uploaded = st.file_uploader("Upload a PDF for this chat", type="pdf", key=f"uploader_{current_tid}")
    info = st.session_state["pdf_info"].get(current_tid)

    # Index the PDF only if it is new for this chat.
    # (Streamlit re-runs the script on every click, so without this check
    #  the PDF would be re-indexed every time.)
    if uploaded and (info is None or info["filename"] != uploaded.name):
        try:
            with st.spinner("Reading the PDF..."):
                info = ingest_pdf(uploaded.getvalue(), current_tid, uploaded.name)
            st.session_state["pdf_info"][current_tid] = info
        except ValueError as e:
            st.error(str(e))
            info = None

    if info:
        st.success(f"📄 {info['filename']}: {info['pages']} pages, {info['chunks']} chunks")


# =====================================================================
# 5. MAIN UI
# =====================================================================

# Defined here (after the sidebar) because the sidebar may have changed the thread
thread_id = st.session_state["thread_id"]
config = make_config(thread_id)

# ---- show the chat history ----
for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.text(msg["content"])


# ---- HITL: is this chat waiting for a human decision? ----
pending = get_pending_interrupt(thread_id)

if pending:
    st.warning(f"✋ {pending}")
    col_yes, col_no = st.columns(2)

    decision = None
    if col_yes.button("✅ Approve", key="hitl_yes"):
        decision = "yes"
    if col_no.button("❌ Reject", key="hitl_no"):
        decision = "no"

    if decision:
        # Resume the paused graph; the backend expects exactly "yes" or anything else
        run_assistant_turn(Command(resume=decision), config, status_label="Resuming...")
        st.rerun()  # refresh the page (also handles a second interrupt in the same turn)


# ---- new user message ----
# The input box is disabled while an approval is pending
user_input = st.chat_input("Type here ....", disabled=bool(pending))

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    run_assistant_turn(
        {"messages": [HumanMessage(content=user_input)]},
        config,
        status_label="Thinking...",
    )

    # If the graph just paused, rerun so the Approve / Reject buttons appear
    if get_pending_interrupt(thread_id):
        st.rerun()