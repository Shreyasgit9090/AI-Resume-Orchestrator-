from pydantic import BaseModel
from typing import Any

class Base:
    def __init__(self, llm: Any):
        self.llm = llm
        self.chain = None