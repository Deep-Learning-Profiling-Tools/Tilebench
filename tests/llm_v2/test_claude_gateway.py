"""Claude through a gateway: Bearer token, custom headers, and a route record without the credential."""
import json

import pytest

from tilebench.llm.v2.providers import anthropic_messages as am
from tilebench.llm.v2.providers import factory

BASE, TOKEN = "https://gateway.example", "secret-token-value"


@pytest.fixture
def gateway(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AMSC_TOKEN", TOKEN)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", BASE)
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-AmSC-MAG-Provider: amazon\nX-Other: private")


def test_the_client_sends_a_bearer_token_and_the_custom_headers(gateway):
    p = am.AnthropicMessagesProvider(timeout_s=5, api_key_env="AMSC_TOKEN")
    assert str(p._client.base_url).rstrip("/") == BASE and p._client.api_key is None
    h = {k.lower(): v for k, v in {**p._client.auth_headers, **p._client._custom_headers}.items()}
    assert h["authorization"] == f"Bearer {TOKEN}" and "x-api-key" not in h
    assert h["x-amsc-mag-provider"] == "amazon"


def test_the_route_record_has_no_credential(gateway):
    r = am.route("AMSC_TOKEN")
    assert r["base_url"] == BASE and r["gateway"] is True and r["api_key_env"] == "AMSC_TOKEN"
    assert r["custom_headers"] == {"X-AmSC-MAG-Provider": "amazon", "X-Other": "<set>"}
    assert TOKEN not in json.dumps(r)


def test_a_gateway_token_is_never_sent_to_anthropic_directly(gateway, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    with pytest.raises(RuntimeError, match="ANTHROPIC_BASE_URL"):
        am.AnthropicMessagesProvider(timeout_s=5, api_key_env="AMSC_TOKEN")


def test_gpt_stays_direct(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    from tilebench.llm.v2.manifests.schema import load_models
    r = factory.provider_route(factory.generator_spec(load_models(), "gpt"))
    assert (r["base_url"], r["gateway"], r["api_key_env"]) == ("https://api.openai.com/v1", False, "OPENAI_API_KEY")
