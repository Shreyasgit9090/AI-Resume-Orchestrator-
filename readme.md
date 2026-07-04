# AI-Resume-Orchestrator

Parses PDF resumes into structured JSON layouts using an LLM pipeline as the core extraction engine. Built with LangChain, FastAPI, and Pydantic-typed structured outputs, utilizing concurrent execution graphs for minimizing latency on dense text blocks.

## Architecture

The pipeline is composed of four specialist extractor chains running concurrently against the targeted text payload:

- `PersonExtractor` — name, contact info, summary
- `JobExtractor` — work experience entries
- `EducationExtractor` — degrees, schools, dates
- `SkillExtractor` — hard and soft skills

Each extractor enforces a clean Pydantic schema architecture (`PydanticOutputParser`) to stabilize structural parsing, bound alongside a `RunnableRetry` wrapper logic and dynamic execution fallback flags.

For processing dense documents, contents are partitioned (`TokenTextSplitter`, 9k token blocks with a 1.5k character offset), fanned out across parallel extractor models via `RunnableParallel`, and dynamically assembled through a downstream reducer framework. The graph optimizes resource allocation under a sequential execution graph (`max_concurrency=8`).

PDF → PyPDFLoader → Text Ingestion
│
▼
Chunk Windows (9k / 1.5k overlap)
│
├── Block 0 ──┐
├── Block 1 ──┼─► RunnableParallel { personal, experience, education, skills }
└── Block N ──┘

│
▼
MapReduce Reducer Layer → Validated JSON Output

## Setup

```sh
pip install -r requirements.txt

Running the API
Export your system API authentication key parameters:
export PPLX_API_KEY=pplx-xxxxxxxx-xxxxxxxx-xxxxxxxx-xxxxxxxx

Execute the active ASGI server hub:
python -m uvicorn src.api.main:app

The underlying interactive form engine is active at http://localhost:8000/.

The primary processing route map structure is:

POST /api/v1/extract-resume   (multipart: file=<pdf>)

Tests:
pytest
