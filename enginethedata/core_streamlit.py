# Run (from project root):
#   source .venv/bin/activate
#   streamlit run enginethedata/core_streamlit.py

from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List, Optional

import streamlit as st
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI


# Keep the exact same behavior as core.py: load env vars (MISTRAL_API_KEY) from .env
load_dotenv()


class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


@st.cache_resource
def get_model() -> ChatMistralAI:
    # Same model configuration as core.py
    return ChatMistralAI(model="mistral-small-2506", temperature=0.7, max_tokens=150)


@st.cache_resource
def get_prompt_and_parser():
    parser = PydanticOutputParser(pydantic_object=Movie)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
        Extract movie information from the paragraph.
        {format_instructions}
        """,
            ),
            ("human", "{paragraph}"),
        ]
    )
    return prompt, parser


st.set_page_config(page_title="Movie Info Extractor", page_icon="🎬")
st.title("Movie Info Extractor")
st.caption("Same logic as `enginethedata/core.py`, just with a UI.")

paragraph = st.text_area("Enter the paragraph", height=200, placeholder="Paste a movie paragraph here…")

col1, col2 = st.columns([1, 3])
with col1:
    run = st.button("Extract", type="primary", disabled=not paragraph.strip())
with col2:
    st.write("")

if run:
    model = get_model()
    prompt, parser = get_prompt_and_parser()

    final_prompt = prompt.invoke(
        {
            "paragraph": paragraph,
            "format_instructions": parser.get_format_instructions(),
        }
    )

    with st.spinner("Extracting..."):
        response = model.invoke(final_prompt)

    # Keep output identical to core.py: print raw model text (JSON-like) to the screen.
    st.subheader("Model output")
    st.code(response.content)

