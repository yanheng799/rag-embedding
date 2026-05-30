import logging

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.embedding import encode
from app.reranker import rerank

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="BGE Large ZH v1.5 Embedding Service", version="1.0.0")

DEFAULT_MODEL = "bge-large-zh-v1.5"
RERANKER_MODEL = "bge-reranker-large"
MAX_DOCUMENTS = 100


class EmbeddingObject(BaseModel):
    object: str = "embedding"
    embedding: list[float]
    index: int


class Usage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbedRequest(BaseModel):
    model: str = DEFAULT_MODEL
    input: str | list[str] = Field(..., description="Text or list of texts to embed")


class EmbedResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingObject]
    model: str
    usage: Usage


class RerankResult(BaseModel):
    index: int
    relevance_score: float
    document: dict[str, str] | None = None


class RerankRequest(BaseModel):
    model: str = RERANKER_MODEL
    query: str = Field(..., min_length=1)
    documents: list[str] = Field(..., min_length=1, max_length=MAX_DOCUMENTS)
    top_n: int | None = Field(None, ge=1)
    return_documents: bool = False


class RerankResponse(BaseModel):
    id: str
    results: list[RerankResult]
    model: str
    usage: Usage


@app.post("/v1/embeddings", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    texts = req.input if isinstance(req.input, list) else [req.input]
    embeddings = encode(texts)
    total_tokens = sum(len(t) for t in texts)
    return EmbedResponse(
        data=[
            EmbeddingObject(embedding=e, index=i)
            for i, e in enumerate(embeddings)
        ],
        model=req.model,
        usage=Usage(prompt_tokens=total_tokens, total_tokens=total_tokens),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/rerank", response_model=RerankResponse)
def do_rerank(req: RerankRequest):
    results = rerank(req.query, req.documents, req.top_n)

    rerank_results = []
    for r in results:
        item = RerankResult(
            index=r["index"],
            relevance_score=r["relevance_score"],
        )
        if req.return_documents:
            item.document = {"text": req.documents[r["index"]]}
        rerank_results.append(item)

    total_tokens = sum(len(req.query) + len(d) for d in req.documents)

    return RerankResponse(
        id=f"rerank-{id(req)}",
        results=rerank_results,
        model=req.model,
        usage=Usage(prompt_tokens=total_tokens, total_tokens=total_tokens),
    )


if __name__ == "__main__":
    uvicorn.run("src.app.main:app", host="0.0.0.0", port=8001, reload=True)

