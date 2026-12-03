from fastapi import APIRouter, HTTPException, Request

from app.schemas.query import QueryRequest, QueryResponse
from app.services.generation import GenerationError, generate_answer
from app.services.retrieval import retrieve

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
def query_documents(payload: QueryRequest, request: Request) -> QueryResponse:
    settings = request.app.state.settings
    try:
        matches = retrieve(request.app.state.collection, payload.question, settings.top_k)
        answer = generate_answer(
            payload.question,
            matches,
            settings,
            request.app.state.ollama_client,
        )
        request.app.state.ollama_status = "ready"
    except GenerationError as exc:
        request.app.state.ollama_status = "unavailable"
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        request.app.state.logger.exception("Query pipeline failed")
        raise HTTPException(status_code=500, detail="The document query could not be completed.") from exc
    return QueryResponse(answer=answer, sources=[item["citation"] for item in matches])
