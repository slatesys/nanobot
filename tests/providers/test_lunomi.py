import json

import httpx
import pytest
from openai import AsyncOpenAI

from nanobot.config.schema import Config
from nanobot.providers.factory import make_provider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.webui.settings_models import provider_models_payload, resolve_settings_provider


@pytest.mark.parametrize("api_base", [None, "https://proxy.example/v1"])
async def test_lunomi_chat_preserves_bare_model_id(api_base: str | None) -> None:
    config = Config.model_validate({
        "providers": {"lunomi": {"apiKey": "test-key", "apiBase": api_base}},
        "agents": {
            "defaults": {"provider": "lunomi", "model": "deepseek-v4.1-flash-uncensored"}
        },
    })
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert json.loads(request.content)["model"] == "deepseek-v4.1-flash-uncensored"
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-v4.1-flash-uncensored",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "OK"},
            }],
        })

    provider = make_provider(config)
    assert isinstance(provider, OpenAICompatProvider)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        provider._client = AsyncOpenAI(
            api_key="test-key", base_url=provider._effective_base, http_client=http
        )
        result = await provider.chat([{"role": "user", "content": "Hello"}])
        assert result.content == "OK"
    assert str(requests[0].url) == f"{api_base or 'https://api.lunomi.io/v1'}/chat/completions"


def test_lunomi_catalog_resolves_models_and_metadata() -> None:
    config = Config.model_validate({"providers": {"lunomi": {"apiKey": "test-key"}}})
    spec = resolve_settings_provider(config, "lunomi")[0]
    assert spec.name == "lunomi"
    assert not spec.is_named_custom

    def get(url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://api.lunomi.io/v1/models"
        return httpx.Response(200, json={
            "object": "list",
            "data": [
                {"id": "deepseek-v4.1-flash-uncensored", "object": "model", "owned_by": "lunomi"},
                {"id": "qwen4-35b-a3b-uncensored-nothink", "object": "model", "owned_by": "lunomi"},
            ],
        }, request=httpx.Request("GET", url))

    payload = provider_models_payload(config, {"provider": ["lunomi"]}, http_get=get)
    assert payload["status"] == "available"
    assert [item["id"] for item in payload["models"]] == [
        "deepseek-v4.1-flash-uncensored",
        "qwen4-35b-a3b-uncensored-nothink",
    ]
    assert payload["models"][0]["context_window"] == 1_048_576
    assert payload["models"][0]["max_output_tokens"] == 32_768
