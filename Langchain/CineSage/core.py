from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, Field
from typing import List, Optional

load_dotenv()


model = ChatMistralAI(
    model="mistral-small-latest",
    temperature=0
)


class Movie(BaseModel):
    title: str = Field(description="Movie title")
    release_year: Optional[int] = Field(
        description="Movie release year"
    )
    genre: List[str] = Field(
        description="Movie genres"
    )
    director: Optional[str] = Field(
        description="Movie director"
    )
    cast: List[str] = Field(
        description="Movie cast members"
    )
    rating: Optional[float] = Field(
        description="Movie rating"
    )
    summary: str = Field(
        description="Short movie summary"
    )


parser = PydanticOutputParser(
    pydantic_object=Movie
)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an expert movie information extractor.

Extract movie information from the paragraph.

Return ONLY valid JSON.

{format_instructions}
"""
    ),
    (
        "human",
        "{paragraph}"
    )
])


para = input("Give your paragraph : ")


final_prompt = prompt.invoke({
    "paragraph": para,
    "format_instructions":
        parser.get_format_instructions()
})


response = model.invoke(final_prompt)

print("\nRAW RESPONSE:\n")
print(response.content)

movie_data = parser.parse(response.content)

print("\nPARSED OUTPUT:\n")
print(movie_data)