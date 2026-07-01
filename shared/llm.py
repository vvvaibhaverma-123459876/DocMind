from .config import get_settings
import json
import requests


class LLMClient:
    def complete(self, prompt: str, system: str = "You are a precise assistant.") -> str:
        settings = get_settings()
        if settings.llm_provider == "ollama":
            response = requests.post(
                f"{settings.ollama_base_url}/api/generate",
                json={"model": settings.llm_model, "prompt": f"{system}\n\n{prompt}", "stream": False},
                timeout=60,
            )
            response.raise_for_status()
            return response.json().get("response", "")
        if settings.llm_provider == "openai" and settings.openai_api_key:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": settings.llm_model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    "temperature": 0.2,
                },
                timeout=60,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        return self._local_response(prompt)

    @staticmethod
    def _local_response(prompt: str) -> str:
        lines = [line.strip() for line in prompt.splitlines() if line.strip()]
        evidence = [line for line in lines if line.startswith("[source")]
        if evidence:
            return "Local fallback answer based on retrieved evidence: " + " ".join(evidence[:3])
        return json.dumps({"note": "local fallback", "summary": lines[:5]})


llm_client = LLMClient()

