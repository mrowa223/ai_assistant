from enum import StrEnum
from functools import cache

from langchain.embeddings import init_embeddings
from langfuse import get_client, observe

from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


@cache
def get_embeddings():
    return init_embeddings(
        settings.embedding_model,
        provider="google_genai",
        api_key=settings.chat_model_api_key,
        output_dimensionality=settings.embedding_dimensions,
    )


@observe(name="embed-texts", as_type="embedding", capture_input=False, capture_output=False)
def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    embeddings = get_embeddings()

    # Вектора в output не пишем (768 float на текст), только метаданные
    get_client().update_current_generation(
        input=texts,
        model=settings.embedding_model,
        metadata={"task_type": task_type.value, "dimensions": settings.embedding_dimensions, "count": len(texts)},
    )

    if task_type == EmbeddingTaskType.RETRIEVAL_QUERY:
        vectors = [embeddings.embed_query(text) for text in texts]
    else:
        vectors = embeddings.embed_documents(texts)

    get_client().update_current_generation(output={"vectors": len(vectors)})
    return vectors
