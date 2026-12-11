from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy.orm import Session

from app.ai.prompts import SYSTEM_PROMPT
from app.schemas.ask import ChatResponse
from app.services.knowledge import get_context


def answer(db: Session, question: str, llm: ChatGoogleGenerativeAI, handler=None) -> ChatResponse:
    context = get_context(db, question)

    if not context:
        return ChatResponse(
            answer="В базе знаний нет информации для ответа.",
            source_ids=[],
            needs_human_support=True,
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Контекст: {context}. Вопрос: {question}")
    ])

    llm = llm.with_structured_output(ChatResponse)

    chain = prompt | llm
    return chain.invoke(
        {"context": context, "question": question},
        config={"callbacks": [handler]} if handler else None,
    )


def answer_stream(db: Session, question: str, llm: ChatGoogleGenerativeAI, handler=None, trace_ids: dict | None = None):
    # trace_ids: langfuse_trace_id/langfuse_parent_observation_id, т.к. генератор
    # исполняется в разных потоках и contextvars-родитель здесь недоступен
    context = get_context(db, question, **(trace_ids or {}))

    if not context:
        yield "В базе знаний нет информации для ответа."
        return

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Контекст: {context}. Вопрос: {question}")
    ])

    chain = prompt | llm

    for chunk in chain.stream(
        {"context": context, "question": question},
        config={"callbacks": [handler]} if handler else None,
    ):
        yield chunk.text
