from contextlib import contextmanager
from typing import Iterator

from langfuse import Langfuse, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler

from app.config import settings


def init_langfuse() -> Langfuse:
    """Создаёт singleton-клиент Langfuse из Settings (а не из os.environ),
    чтобы @observe и CallbackHandler подхватили его через get_client().
    Без ключей трейсинг выключается, приложение продолжает работать."""
    enabled = bool(settings.langfuse_public_key and settings.langfuse_secret_key)
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_host,
        environment=settings.app_env,
        tracing_enabled=enabled,
    )


def new_handler(trace_context: dict | None = None) -> CallbackHandler:
    # Свой handler на запрос: наследует текущий trace-контекст
    return CallbackHandler(trace_context=trace_context)


@contextmanager
def traced_request(
    name: str,
    feature: str,
    input: object,
    *,
    as_type: str = "span",
    session_id: str | None = None,
) -> Iterator[tuple[object, CallbackHandler]]:
    """Корневая observation одного запроса = один trace.
    Имя стабильное (глагол-первым), переменные данные — в input/metadata."""
    langfuse = get_client()
    with langfuse.start_as_current_observation(
        as_type=as_type, name=name, input=input
    ) as root:
        with propagate_attributes(
            trace_name=name,
            session_id=session_id,
            tags=[f"feature:{feature}"],
            metadata={"feature": feature},
        ):
            yield root, new_handler()


def shutdown_langfuse() -> None:
    get_client().shutdown()
