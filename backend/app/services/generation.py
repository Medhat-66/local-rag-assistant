import ollama


class GenerationError(RuntimeError):
    """Raised when the configured local Ollama model cannot answer."""


def prepare_ollama_client(settings, logger):
    """Create one reusable client and check connectivity/model availability at startup."""
    client = None
    try:
        client = ollama.Client(host=settings.ollama_base_url, timeout=90)
        response = client.list()
        available_models = {
            model.model
            for model in response.models
            if getattr(model, "model", None)
        }
        if settings.ollama_model not in available_models:
            logger.warning("Configured Ollama model is not installed: %s", settings.ollama_model)
            return client, "model_missing"
        return client, "ready"
    except Exception as exc:
        # Keep the API available so health checks work while Ollama is starting or offline.
        logger.warning("Ollama is unavailable during startup: %s", exc)
        return client, "unavailable"


def build_grounded_prompt(question: str, matches: list[dict]) -> str:
    context = "\n\n".join(f"[{item['citation']}]\n{item['text']}" for item in matches)
    if not context:
        context = "No relevant document passages were retrieved."
    return f"""You are a careful study assistant. Answer the question using only the supplied excerpts.
If the excerpts do not contain the answer, say: \"I could not find that information in the provided documents.\"
Do not use outside knowledge or infer unsupported facts. Cite every factual claim with the exact source citation shown in brackets.

EXCERPTS:
{context}

QUESTION: {question}

ANSWER (grounded, concise, with citations):"""


def generate_answer(question: str, matches: list[dict], settings, client) -> str:
    prompt = build_grounded_prompt(question, matches)
    try:
        response = client.generate(model=settings.ollama_model, prompt=prompt, options={"temperature": 0.1})
        return response["response"].strip()
    except Exception as exc:
        raise GenerationError(f"Local model unavailable. Check Ollama and pull '{settings.ollama_model}'.") from exc
