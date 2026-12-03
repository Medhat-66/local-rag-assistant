import streamlit as st

from api_client import APIError, ask_question

st.set_page_config(page_title="AI Study Document Assistant", page_icon="📚", layout="centered")
st.title("📚 AI Study Document Assistant")
st.caption("Ask questions about the connected AI, machine learning, deep learning, and data science notes.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"- `{source}`")

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your notes and preparing a grounded answer…"):
            try:
                result = ask_question(question)
                st.markdown(result["answer"])
                sources = result.get("sources", [])
                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            st.markdown(f"- `{source}`")
                st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": sources})
            except APIError as exc:
                friendly_error = f"I couldn't complete that request: {exc}"
                st.error(friendly_error)
                st.session_state.messages.append({"role": "assistant", "content": friendly_error})
