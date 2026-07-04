from typing import List
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_core.runnables.config import RunnableConfig
from langchain_text_splitters import TokenTextSplitter

from src.chains.extractors.education_extractor import EducationExtractor
from src.chains.extractors.job_extractor import JobExtractor
from src.chains.extractors.skill_extractor import SkillExtractor
from src.chains.extractors.person_extractor import PersonExtractor

class ChunkMapper:
    def __init__(self, chunk_index: int):
        self.chunk_index = chunk_index

    def __call__(self, data) -> dict:
        return {"resume_content": data["resume_chunks"][self.chunk_index]}

class ResumeParserChain:
    def __init__(self, llm):
        self.llm = llm
        self.chain = None

    def split_chunks(self, resume_content) -> List[str]:
        text_splitter = TokenTextSplitter(chunk_size=9000, chunk_overlap=1500)
        return text_splitter.split_text(resume_content)

    def get_single_chunk_chain(self):
        education_chain = EducationExtractor(llm=self.llm).get_chain()
        job_chain = JobExtractor(llm=self.llm).get_chain()
        skill_chain = SkillExtractor(llm=self.llm).get_chain()
        person_chain = PersonExtractor(llm=self.llm).get_chain()

        chain = RunnableParallel(
            {
                "education": education_chain,
                "experience": job_chain,
                "skills": skill_chain,
                "personal": person_chain,
            }
        )
        return chain

    async def parse(self, resume_content):
        # 1. Split text into manageable chunks
        resume_chunks = self.split_chunks(resume_content)
        
        # 2. Get the parallel extraction mapping pipeline cleanly
        combined_chain = self.get_single_chunk_chain()
        
        # 3. Join chunks together or send the text directly into the expected input dict structure
        # (This guarantees the models see the full plain text context under 'resume_content')
        result = combined_chain.invoke({"resume_content": resume_content, "resume_chunks": resume_chunks})
        return result