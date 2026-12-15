import time
from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI
from backend import config


class QuotaExceededError(RuntimeError):
    pass


class ModelBusyError(RuntimeError):
    pass


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.2, model: str = None):
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")

    model = model or config.LLM_MODEL

    # Gemini 3.x models use fixed sampling defaults.
    # Do not send temperature for these models.
    if model.startswith("gemini-3"):
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=config.GEMINI_API_KEY,
            max_retries=0,
        )

    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=config.GEMINI_API_KEY,
        temperature=temperature,
        max_retries=0,
    )


def is_quota_error(error):
    message = str(error)
    return "429" in message or "RESOURCE_EXHAUSTED" in message or "quota" in message.lower()


def is_busy_error(error):
    """Temporary problems on Google's side: overloaded (503), internal error (500), timeout."""
    message = str(error)
    for word in ["503", "500", "504", "UNAVAILABLE", "INTERNAL", "high demand", "overloaded", "timed out"]:
        if word in message:
            return True
    return False


def invoke_llm(messages, temperature=0.2, tools=None):
    """Call Gemini. Every LLM call in the project goes through here.

    If Gemini is busy (503), wait and try again (2s, 4s, 8s).
    If the main model is still busy or out of quota, try the backup model
    (LLM_FALLBACK_MODEL in .env).

    tools: pass a list of tools to let the model call them (used by the orchestrator).
    """
    models = [config.LLM_MODEL]
    if config.LLM_FALLBACK_MODEL and config.LLM_FALLBACK_MODEL != config.LLM_MODEL:
        models.append(config.LLM_FALLBACK_MODEL)

    last_error = None

    for model in models:
        for attempt in range(1 + config.LLM_RETRIES):

            llm = get_llm(temperature, model)
            if tools:
                llm = llm.bind_tools(tools)

            try:
                return llm.invoke(messages)

            except Exception as error:
                last_error = error

                # Out of quota for this model: no point waiting, try the backup model.
                if is_quota_error(error):
                    print(f"[LLM] {model}: quota reached.")
                    break

                # A real bug or bad request: show it immediately.
                if not is_busy_error(error):
                    raise

                # Gemini is busy: wait a little and try again.
                if attempt < config.LLM_RETRIES:
                    wait_seconds = 2 * (2 ** attempt)
                    print(f"[LLM] {model} is busy (503). Retrying in {wait_seconds}s...")
                    time.sleep(wait_seconds)

        if model != models[-1]:
            print(f"[LLM] Switching to backup model {models[-1]}.")

    if is_quota_error(last_error):
        raise QuotaExceededError(
            "Gemini API quota was reached. "
            "Please wait for the quota window to reset."
        ) from last_error

    raise ModelBusyError(
        "Gemini is busy right now (503 high demand). This is temporary on "
        "Google's side. Please wait a minute and send your answer again."
    ) from last_error