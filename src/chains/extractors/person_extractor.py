from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableLambda
from src.chains.extractors.base_extractor import Base

class Person(BaseModel):
    name: str | None = Field(description="Full name of the person", default=None)
    email: str | None = Field(description="Email address", default=None)
    phone: str | None = Field(description="Phone number", default=None)
    linkedin: str | None = Field(description="LinkedIn profile URL", default=None)

class PersonExtractor(Base):
    def __init__(self, llm):
        self.llm = llm
        self.chain = None

    def get_fallback_value(self, text):
        return {"personal": {}, "personal_error": True}

    def build_chain(self):
        structured_llm = self.llm.with_structured_output(Person)
        main_pipeline = RunnableLambda(lambda inputs: {"resume_content": inputs.get("resume_content", "")}) | \
                        RunnableLambda(lambda inputs: f"Extract personal contact information from this resume:\n\n{inputs['resume_content']}") | \
                        structured_llm | \
                        RunnableLambda(lambda result: {"personal": result.dict()})
        return main_pipeline.with_fallbacks([RunnableLambda(self.get_fallback_value)])

    def get_chain(self):
        if self.chain is None:
            self.chain = self.build_chain()
        return self.chain