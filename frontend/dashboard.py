import json
import os
from uuid import uuid4

import httpx
import streamlit as st

st.set_page_config(page_title="Harbor Support", page_icon="⚓")
st.title("Harbor Support")
token = st.sidebar.text_input("Demo access token", type="password")
if not token:
    st.info("Enter your demo access token to open your conversations.")
    st.stop()

base = os.getenv("API_URL", "http://localhost:8000") + "/api/v1/"
headers = {"Authorization": f"Bearer {token}"}


def api(method, path, **kwargs):
    response = httpx.request(method, base + path, headers=headers, timeout=240, **kwargs)
    response.raise_for_status()
    return response.json()


try:
    conversations = [r["id"] for r in api("GET", "conversations")]
    new_conversation = st.sidebar.button("New conversation")
    if "tid" not in st.session_state or new_conversation:
        st.session_state.tid = str(uuid4())
    tid = st.session_state.tid
    selected = st.sidebar.selectbox(
        "Conversation history", [tid] + [c for c in conversations if c != tid]
    )
    if selected != tid:
        st.session_state.tid = selected
        st.rerun()
    with st.sidebar.expander("Support tickets"):
        for ticket in api("GET", "tickets"):
            st.write(f"#{ticket['id']} · {ticket['status']} · {ticket['summary']}")
    history = api("GET", f"conversations/{tid}") if tid in conversations else {}
    for message in history.get("messages", []):
        st.chat_message("user" if message["role"] == "human" else "assistant").write(message["content"])
    for source in history.get("sources", []):
        with st.expander(source["source"]):
            st.text(source["body"])
    pending = history.get("pending", [])
    if pending:
        item = pending[0]
        st.info(
            f"Confirm {item['action'].replace('_', ' ')}"
            + (f" for order #{item['order_id']}?" if item["order_id"] else "?")
        )
        for col, action in zip(st.columns(2), ["approve", "reject"]):
            if col.button(action.title()):
                api("POST", f"conversations/{tid}/{action}", json={"interrupt_id": item["id"]})
                st.rerun()
    elif question := st.chat_input("Ask about a product, order or store policy"):
        st.chat_message("user").write(question)
        reply = st.chat_message("assistant").empty()
        answer = ""
        with st.status("Working on your request") as status:
            with httpx.stream(
                "POST",
                base + "chat/stream",
                headers=headers,
                timeout=300,
                json={"thread_id": tid, "message": question},
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    event = json.loads(line)
                    if event["event"] == "progress":
                        status.update(label=event["node"].capitalize())
                    elif event["event"] == "text":
                        answer += event["content"]
                        reply.write(answer)
                    elif event["event"] == "error":
                        raise ValueError(event["detail"])
        st.rerun()
except (httpx.HTTPError, ValueError) as exc:
    st.error(f"Unable to complete the request. {exc}")
