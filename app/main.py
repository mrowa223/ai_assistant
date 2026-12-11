from dotenv import load_dotenv

load_dotenv()  # Langfuse читает LANGFUSE_* из os.environ; должно быть до импорта роутеров

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from langchain_google_genai.chat_models import GoogleRateLimitError  # noqa: E402

from app.api.ask import router as ask_router  # noqa: E402


app = FastAPI()
app.include_router(ask_router)


@app.exception_handler(GoogleRateLimitError)
def rate_limit_handler(request: Request, exc: GoogleRateLimitError):
    return JSONResponse(
        status_code=429,
        content={"detail": "Превышена квота LLM-провайдера. Повторите позже или смените модель."},
    )
