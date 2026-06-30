from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from chunk import split_text

app = FastAPI(
    title="Text Chunker API",
    description="Split large text into chunks using RecursiveCharacterTextSplitter.",
    version="1.0.0",
)


# ---------- schemas ----------

class ChunkRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The text to be split into chunks.")
    chunk_size: int = Field(default=50, gt=0, description="Maximum size of each chunk.")
    chunk_overlap: int = Field(default=10, ge=0, description="Overlap between consecutive chunks.")


class ChunkResponse(BaseModel):
    chunks: list[str]
    total_chunks: int


# ---------- endpoints ----------

@app.get("/")
def welcome():
    return {"message": "Welcome to the Text Chunker API! POST to /chunk to split your text."}


@app.post("/chunk", response_model=ChunkResponse)
def chunk_text(request: ChunkRequest):
    """
    Accept a large text and return it split into chunks.

    - **text**: the full text you want to chunk (required)
    - **chunk_size**: max characters per chunk (default 50)
    - **chunk_overlap**: overlap between chunks (default 10)
    """
    if request.chunk_overlap >= request.chunk_size:
        raise HTTPException(
            status_code=422,
            detail="chunk_overlap must be strictly less than chunk_size.",
        )

    try:
        result = split_text(
            text=request.text,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chunking failed: {str(e)}")

    return result
