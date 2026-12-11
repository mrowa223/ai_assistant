from langfuse import get_client
from app.observability import init_langfuse, shutdown_langfuse
from app.ai.embeddings import EmbeddingTaskType, embed
from app.config import BASE_DIR
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks

from langchain_text_splitters import RecursiveCharacterTextSplitter


def main() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    texts = [path.read_text(encoding="utf-8") for path in paths]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    chunks = []

    for text in texts:
        chunks.extend(splitter.split_text(text))

    vectors = embed(chunks, EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with SessionLocal.begin() as db:
        add_chunks(db, chunks, vectors)

    print(f"Проиндексировано документов: {len(chunks)}")


if __name__ == "__main__":
    init_langfuse()
    try:
        with get_client().start_as_current_observation(as_type="span", name="index-documents") as root:
            main()
            root.update(output="done")
    finally:
        shutdown_langfuse()  # скрипт короткоживущий: без flush трейсы потеряются
