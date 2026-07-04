from typing import List
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableLambda
from src.chains.extractors.base_extractor import Base

class Job(BaseModel):
    company: str | None = Field(description="The company name", default=None)
    job_title: str | None = Field(description="The title of the job", default=None)
    start_date: str | None = Field(description="The start date", default=None)
    end_date: str | None = Field(description="The end date", default=None)
    description: str | None = Field(description="Description of responsibilities", default=None)

class JobExperience(BaseModel):
    experience: List[Job]

class JobExtractor(Base):
    def __init__(self, llm):
        self.llm = llm
        self.chain = None

    def get_fallback_value(self, text):
        return {"experience": [], "experience_error": True}

    def build_chain(self):
        structured_llm = self.llm.with_structured_output(JobExperience)
        main_pipeline = RunnableLambda(lambda inputs: {"resume_content": inputs.get("resume_content", "")}) | \
                        RunnableLambda(lambda inputs: f"Extract the work experience and internships from this resume:\n\n{inputs['resume_content']}") | \
                        structured_llm | \
                        RunnableLambda(lambda result: result.dict())
        return main_pipeline.with_fallbacks([RunnableLambda(self.get_fallback_value)])

    def get_chain(self):
        if self.chain is None:
            self.chain = self.build_chain()
        return self.chain