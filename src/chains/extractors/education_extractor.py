import json
from typing import List
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableLambda
from src.chains.extractors.base_extractor import Base


class Education(BaseModel):
    city: str | None = Field(description="The city of the education", default=None)
    school: str | None = Field(description="The school name", default=None)
    country: str | None = Field(
        description="The country of the education", default=None
    )
    end_date: str | None = Field(description="The end date of the education", default=None)
    start_date: str | None = Field(description="The start date of the education", default=None)
    degree_name: str | None = Field(description="The name of the degree", default=None)
    description: str | None = Field(
        description="Additional description of the education", default=None
    )
    country_code: str | None = Field(
        description="The country code of the education", default=None
    )
    degree_major: str | None = Field(
        description="The major of the degree", default=None
    )


class EducationExperience(BaseModel):
    education: List[Education]


class EducationExtractor(Base):
    def __init__(self, llm):
        self.llm = llm
        self.chain = None

    def get_fallback_value(self, text):
        return {
            "education": [],
            "education_error": True,
        }

    def build_chain(self):
        # Bind the schema directly to the Gemini LLM
        structured_llm = self.llm.with_structured_output(EducationExperience)

        # Create a safe parsing chain that extracts clean pydantic dictionaries
        main_pipeline = RunnableLambda(lambda inputs: {"resume_content": inputs.get("resume_content", "")}) | \
                        RunnableLambda(lambda inputs: f"Extract the education details from this resume:\n\n{inputs['resume_content']}") | \
                        structured_llm | \
                        RunnableLambda(lambda result: result.dict())

        # Fallback layer in case anything else misses
        return main_pipeline.with_fallbacks([RunnableLambda(self.get_fallback_value)])

    def get_chain(self):
        if self.chain is None:
            self.chain = self.build_chain()
        return self.chain