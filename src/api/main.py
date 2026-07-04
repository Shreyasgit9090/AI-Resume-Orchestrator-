import fastapi
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
import tempfile
import os

from langchain_perplexity import ChatPerplexity
from src.chains.main import ResumeParserChain
from langchain_core.globals import set_debug

set_debug(True)

app = FastAPI()

# Verify that your local repository has a "static" folder; if not, you can safely comment this line out
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


async def extract_uploaded_pdf_content(file: UploadFile):
    # Create the temp file
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        content = await file.read()
        temp_file.write(content)
        temp_file_path = temp_file.name

    # --- MUST BE OUTSIDE THE WITH BLOCK FOR WINDOWS ---
    try:
        loader = PyPDFLoader(temp_file_path)
        pages = loader.load_and_split()
        
        # Merge all pages into a single string stream
        resume_text = " ".join([page.page_content for page in pages])
        return resume_text
        
    finally:
        # Securely remove the temporary file after reading is done
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)


# Custom route modernization matching enterprise pipeline systems
@app.post("/api/v1/extract-resume")
async def extract_text(file: UploadFile = File(...)):
    resume_content = await extract_uploaded_pdf_content(file)

    model_name = os.environ.get("PPLX_MODEL_NAME", "llama-3-sonar-large-32k-online")
    pplx_llm = ChatGoogleGenerativeAI(
    temperature=0.1, 
    model="gemini-2.5-flash", 
    api_key="AQ.Ab8RN6J19xfwX8NxGujgFgp0nU2O8vRWy6cuXRzW46vjLwcpmQ"
    )

    resume_parser = ResumeParserChain(llm=pplx_llm)
    result = await resume_parser.parse(resume_content)

    return result