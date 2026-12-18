"""The LLM (the "G" in RAG: writes the final answer from the retrieved context).

Swappable through environment variables. Default: OpenRouter with a free (":free") model.

There is no embedding model in this file: embeddings are created by the vector
database itself (see vectorstore.py).
"""

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_settings


def get_llm() -> BaseChatModel:
    settings = get_settings()
    provider = settings.llm_provider.lower()

    # OpenRouter speaks the OpenAI API, so both providers use ChatOpenAI.
    from langchain_openai import ChatOpenAI

    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Create a free key at openrouter.ai/keys "
                "and add it to backend/.env"
            )

        # Server-side fallback: if the main model's upstream provider fails (502) or is
        # rate-limited, OpenRouter automatically tries the next model in this list.
        fallbacks = [m.strip() for m in settings.llm_fallback_models.split(",") if m.strip()]
        models = [settings.llm_model] + [m for m in fallbacks if m != settings.llm_model]
        extra_body: dict = {}
        if len(models) > 1:
            extra_body["models"] = models[:3]

        # Provider routing: skip hosts that block your region (see OPENROUTER_IGNORE_PROVIDERS).
        ignored = [p.strip() for p in settings.openrouter_ignore_providers.split(",") if p.strip()]
        if ignored:
            extra_body["provider"] = {"ignore": ignored}

        return ChatOpenAI(
            model=settings.llm_model,  # free models end in ":free"
            temperature=settings.llm_temperature,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            max_retries=2,  # the OpenAI client retries 5xx/429 with backoff
            extra_body=extra_body or None,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to backend/.env")

        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )

    raise RuntimeError(
        f"Unknown LLM_PROVIDER '{settings.llm_provider}'. Use openrouter or openai."
    )
