from pathlib import Path
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_core.output_parsers import PydanticOutputParser

# Loads MISTRAL_API_KEY from project root `.env` (works no matter where you run from).
load_dotenv()
model = ChatMistralAI(model="mistral-small-2506", temperature=0.7, max_tokens=150)


class Movie (BaseModel):
    title: str
    release_year: Optional[int]
    genre: List [str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

parser = PydanticOutputParser(pydantic_object=Movie)

# System + Human Prompt
prompt = ChatPromptTemplate.from_messages([
    
    (
        "system",
        """
        Extract movie information from the paragraph.
        {format_instructions}
        """
    ),

    (
        "human",
        """
        {paragraph}
        """
    )
])

para = input("Enter the paragraph: ")

final_prompt = prompt.invoke(
    {"paragraph" : para, "format_instructions" : parser.get_format_instructions()}
)

response = model.invoke(final_prompt)

print(response.content)

