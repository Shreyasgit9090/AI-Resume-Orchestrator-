from typing import List
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableLambda
from src.chains.extractors.base_extractor import Base

class SkillExperience(BaseModel):
    skills: List[str] = Field(description="List of technical skills, languages, and tools")

class SkillExtractor(Base):
    def __init__(self, llm):
        self.llm = llm
        self.chain = None

    def get_fallback_value(self, text):
        return {"skills": [], "skills_error": True}

    def build_chain(self):
        structured_llm = self.llm.with_structured_output(SkillExperience)
        main_pipeline = RunnableLambda(lambda inputs: {"resume_content": inputs.get("resume_content", "")}) | \
                        RunnableLambda(lambda inputs: f"Extract all skills, programming languages, and tools from this resume:\n\n{inputs['resume_content']}") | \
                        structured_llm | \
                        RunnableLambda(lambda result: result.dict())
        return main_pipeline.with_fallbacks([RunnableLambda(self.get_fallback_value)])

    def get_chain(self):
        if self.chain is None:
            self.chain = self.build_chain()
        return self.chain