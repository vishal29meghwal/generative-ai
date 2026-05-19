# Run: streamlit run chatmodels/chatbot_streamlit.py
# (from project root, with venv activated)

from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

st.set_page_config(page_title="Funny AI Chatbot", page_icon="🤖")
st.title("Funny AI Chatbot")
st.caption("Type **0** to exit the application")


@st.cache_resource
def get_model():
    # Same model setup as chatbot.py — created once and reused each turn
    return ChatMistralAI(
        model="mistral-small-2506",
        temperature=0.7,
        max_tokens=150,
    )


if "messages" not in st.session_state:
    # Same conversation history + system prompt as chatbot.py
    st.session_state.messages = [
        SystemMessage(
            content="You are a funny AI agent. Keep every reply short: 1–3 sentences max."
        )
    ]

model = get_model()

# Show past turns (SystemMessage stays hidden, like the CLI)
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)

if prompt := st.chat_input("You"):
    st.session_state.messages.append(HumanMessage(content=prompt))

    if prompt == "0":
        st.info("Exiting application. Refresh the page to start again.")
        st.stop()

    with st.spinner("Bot is thinking..."):
        response = model.invoke(st.session_state.messages)

    st.session_state.messages.append(AIMessage(content=response.content))
    st.rerun()
