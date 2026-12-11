from app.ai.embeddings import EmbeddingTaskType, embed
from langfuse import get_client, observe
from sqlalchemy.orm import Session

from app.repositories.chunks import search_chunks


def search(db: Session, question: str, top_k: int = 3):
    vector = embed([question], task_type=EmbeddingTaskType.RETRIEVAL_QUERY)[0]
    return search_chunks(db, vector, top_k)


@observe(name="retrieve-context", as_type="retriever", capture_input=False, capture_output=False)
def get_context(db: Session, question: str):
    chunks = search(db, question)
    print(chunks)
    context = [
        {"id": id, "content": content}
        for id, content, _ in chunks
    ]
    get_client().update_current_span(
        input={"question": question},
        output=context,
        metadata={"chunks_found": len(context), "top_k": 3},
    )
    return context