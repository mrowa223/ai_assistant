import os
import sys
from enum import StrEnum
from pathlib import Path

import numpy as np
import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector import Vector
from pgvector.psycopg import register_vector

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768
DATABASE_URL = os.environ["DATABASE_URL"]


class EmbedTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: list[str], task_type: EmbedTaskType) -> list[np.ndarray]:
    with genai.Client(api_key=os.getenv("GEMINI_API_KEY")) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS, task_type=task_type),
        )
    result = []
    for e in response.embeddings:
        v = np.array(e.values)
        result.append(v / np.linalg.norm(v))  # нормализация для dim < 3072
    return result


def index_documents():
    paths = sorted((BASE_DIR / "data" / "docs").glob("*"))
    doc_texts = [p.read_text() for p in paths]
    if not doc_texts:
        print("Нет документов в папке documents")
        return

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)  # только после создания расширения
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks(
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL
            )
            """
        )
        vectors = embed(texts=doc_texts, task_type=EmbedTaskType.RETRIEVAL_DOCUMENT)
        for text, vector in zip(doc_texts, vectors):
            conn.execute(
                "INSERT INTO chunks (content, embedding) VALUES (%s, %s)",
                (text, Vector(vector)),
            )


def search(question: str, top_k: int = 3) -> list[tuple[int, str, float]]:
    question_vector = Vector(embed([question], task_type=EmbedTaskType.RETRIEVAL_QUERY)[0])
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        return conn.execute(
            """
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,
            (question_vector, top_k),
        ).fetchall()


def main():
    if "index" in sys.argv:
        index_documents()
        print("Documents are indexed")
        return

    while True:
        question = input("Введите вопрос: ").strip()
        if not question:
            break
        for id_, content, distance in search(question):
            print(f"ID: {id_} | Distance: {distance:.4f}")
            print(content)
            print("----------")


if __name__ == "__main__":
    main()
