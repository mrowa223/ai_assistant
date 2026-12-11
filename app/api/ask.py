from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langfuse import get_client

from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.ai.workflow import build_workflow
from app.db.session import get_db
from app.observability import new_handler, traced_request
from app.schemas.ask import AgentRequest, ChatRequest, ChatResponse, WorkflowResponse
from app.services.chat import answer, answer_stream


router = APIRouter()

@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):
    with traced_request("answer-question", "ask", payload.question, as_type="chain") as (root, handler):
        response = answer(db, payload.question, llm, handler)
        root.update(output=response.model_dump())

    if response.needs_human_support:
        print("Зовём поддержку!")

    return response


@router.post("/ask/stream", response_class=EventSourceResponse)
def ask_stream(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):
    # Генератор исполняется по частям в разных потоках, поэтому contextvars-based
    # контекст тут ненадёжен: root создаём явно и передаём handler'у trace_context.
    root = get_client().start_observation(
        name="stream-answer",
        as_type="chain",
        input=payload.question,
        metadata={"feature": "ask-stream"},
    )
    handler = new_handler({"trace_id": root.trace_id, "parent_span_id": root.id})
    parts: list[str] = []
    try:
        for text in answer_stream(
            db, payload.question, llm, handler,
            trace_ids={"langfuse_trace_id": root.trace_id, "langfuse_parent_observation_id": root.id},
        ):
            parts.append(text)
            yield ServerSentEvent(raw_data=text)
        root.update(output="".join(parts))
    except Exception as exc:
        root.update(level="ERROR", status_message=str(exc))
        raise
    finally:
        root.end()

    yield ServerSentEvent(event="done", raw_data="done")


@router.post("/agent")
def ask_agent(
    payload: AgentRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)

    # thread_id = диалог => session_id, один turn = один trace
    with traced_request(
        "run-support-agent", "agent", payload.question,
        as_type="agent", session_id=payload.thread_id,
    ) as (root, handler):
        results = agent.invoke(
            {"messages": [("human", payload.question)]},
            config={
                "configurable": {"thread_id": payload.thread_id},
                "callbacks": [handler],
            },
        )
        structured = results["structured_response"]
        # Output = чистый текст ответа (его читает судья); контекст для оценки
        # «не выдумал ли факты» — результаты тулов — в metadata
        root.update(
            output=structured.answer,
            metadata={
                "ticket_id": structured.ticket_id,
                "tool_results": [
                    {"tool": m.name, "content": str(m.content)[:2000]}
                    for m in results["messages"]
                    if m.type == "tool"
                ],
            },
        )

    for message in results["messages"]:
        message.pretty_print()

    return results["structured_response"]


@router.post("/workflow")
def ask_agent_graph(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):
    workflow = build_workflow(db, llm)
    print(workflow.get_graph().draw_mermaid())

    with traced_request("run-support-workflow", "workflow", payload.question, as_type="chain") as (root, handler):
        result = workflow.invoke(
            {"question": payload.question},
            config={"callbacks": [handler]},
        )
        response = WorkflowResponse(answer=result["answer"], category=result["category"])
        root.update(output=response.model_dump())

    return response
