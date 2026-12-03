import os

import requests
from dotenv import load_dotenv

load_dotenv()


class APIError(RuntimeError):
    pass


def ask_question(question: str) -> dict:
    base_url = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
    try:
        response = requests.post(f"{base_url}/query", json={"question": question}, timeout=120)
        response.raise_for_status()
        return response.json()
    except requests.Timeout as exc:
        raise APIError("The assistant took too long to respond. Please try again.") from exc
    except requests.ConnectionError as exc:
        raise APIError("Could not reach the document assistant. Check that the backend is running.") from exc
    except requests.HTTPError as exc:
        detail = "The backend could not answer this question."
        try:
            detail = response.json().get("detail", detail)
        except ValueError:
            pass
        raise APIError(detail) from exc
