import json
import os
import re
import urllib.error
import urllib.request
from typing import Dict, List

DEFAULT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "google/gemma-3n-e2b-it"


class NvidiaClient:
    def __init__(self) -> None:
        self.api_key = os.getenv("NVIDIA_API_KEY", "").strip()
        self.invoke_url = os.getenv("NVIDIA_INVOKE_URL", DEFAULT_URL).strip()
        self.model = os.getenv("NVIDIA_MODEL", DEFAULT_MODEL).strip()

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.invoke_url and self.model)

    def annotate(self, prompt: str) -> Dict[str, str]:
        if not self.configured:
            raise RuntimeError("NVIDIA_API_KEY is not configured")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Return only valid compact JSON. No markdown."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        }
        request = urllib.request.Request(
            self.invoke_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"NVIDIA NIM failed: {exc.code} {detail}") from exc
        return parse_json(body["choices"][0]["message"]["content"])


def parse_json(content: str) -> Dict[str, str]:
    content = (content or "").strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def render_taxonomy(taxonomy: Dict[str, List[str]]) -> str:
    return "\n".join(f"{key}: {', '.join(values)}" for key, values in taxonomy.items())
