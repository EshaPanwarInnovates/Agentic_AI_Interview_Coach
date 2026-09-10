from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI
from backend import config


class QuotaExceededError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def get_llm(temperature: float = 0.2):
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")

    # Gemini 3.x models use fixed sampling defaults.
    # Do not send temperature for these models.
    if config.LLM_MODEL.startswith("gemini-3"):
        return ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            google_api_key=config.GEMINI_API_KEY,
            max_retries=0,
        )

    return ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=temperature,
        max_retries=0,
    )


def invoke_llm(messages, temperature=0.2):
    try:
        return get_llm(temperature).invoke(messages)

    except Exception as e:
        msg = str(e)

        if (
            "429" in msg
            or "RESOURCE_EXHAUSTED" in msg
            or "quota" in msg.lower()
        ):
            raise QuotaExceededError(
                "Gemini API quota was reached. "
                "Please wait for the quota window to reset."
            ) from e

        raise