# -*- coding: utf-8 -*-
"""Tests for LLM proxy router."""

# Standard
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

# Third-Party
import pytest
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

# First-Party
from mcpgateway.llm_schemas import ChatCompletionRequest, ChatMessage, GatewayModelInfo
from mcpgateway.routers import llm_proxy_router
from mcpgateway.services.llm_proxy_service import LLMModelNotFoundError

USER_CTX = {"email": "user@example.com"}


@pytest.mark.asyncio
async def test_chat_completions_denies_without_llm_invoke_permission(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)
    mock_permission_service.check_permission = AsyncMock(return_value=False)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")])
    chat_completion = AsyncMock()
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "chat_completion", chat_completion)

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 403
    assert "Access denied" in excinfo.value.detail
    chat_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_completions_streaming_disabled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", False)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")], stream=True)

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 400


@pytest.mark.asyncio
async def test_chat_completions_success(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")])
    response = SimpleNamespace(id="resp")

    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "chat_completion", AsyncMock(return_value=response))

    result = await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert result.id == "resp"
    assert mock_permission_service.check_permission.await_count == 1
    assert mock_permission_service.check_permission.await_args.kwargs["permission"] == "llm.invoke"


@pytest.mark.asyncio
async def test_chat_completions_model_not_found(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")])
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "chat_completion", AsyncMock(side_effect=LLMModelNotFoundError("missing")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_chat_completions_streaming_success(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")], stream=True)

    async def fake_stream(db, req):
        yield "data: test\n\n"

    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "chat_completion_stream", fake_stream)

    result = await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert isinstance(result, StreamingResponse)
    assert result.media_type == "text/event-stream"


@pytest.mark.asyncio
async def test_chat_completions_provider_not_found(monkeypatch: pytest.MonkeyPatch):
    from mcpgateway.services.llm_provider_service import LLMProviderNotFoundError

    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")])
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "chat_completion", AsyncMock(side_effect=LLMProviderNotFoundError("no provider")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_chat_completions_auth_error(monkeypatch: pytest.MonkeyPatch):
    from mcpgateway.services.llm_proxy_service import LLMProxyAuthError

    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")])
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "chat_completion", AsyncMock(side_effect=LLMProxyAuthError("bad auth")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 401


@pytest.mark.asyncio
async def test_chat_completions_request_error(monkeypatch: pytest.MonkeyPatch):
    from mcpgateway.services.llm_proxy_service import LLMProxyRequestError

    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")])
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "chat_completion", AsyncMock(side_effect=LLMProxyRequestError("upstream error")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 502


@pytest.mark.asyncio
async def test_chat_completions_unexpected_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = ChatCompletionRequest(model="gpt-4", messages=[ChatMessage(role="user", content="hi")])
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "chat_completion", AsyncMock(side_effect=RuntimeError("boom")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.chat_completions(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 500
    assert "Internal error" in excinfo.value.detail


@pytest.mark.asyncio
async def test_list_models_denies_without_llm_read_permission(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    mock_permission_service.check_permission = AsyncMock(return_value=False)

    class DummyService:
        def get_gateway_models(self, db):
            return [GatewayModelInfo(id="m1", model_id="gpt-4", model_name="GPT", provider_id="p1", provider_name="Provider", provider_type="openai", supports_streaming=True, supports_function_calling=False, supports_vision=False)]

    monkeypatch.setattr("mcpgateway.services.llm_provider_service.LLMProviderService", lambda: DummyService())

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.list_models(db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 403
    assert "Access denied" in excinfo.value.detail


@pytest.mark.asyncio
async def test_list_models(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    models = [GatewayModelInfo(id="m1", model_id="gpt-4", model_name="GPT", provider_id="p1", provider_name="Provider", provider_type="openai", supports_streaming=True, supports_function_calling=False, supports_vision=False)]

    class DummyService:
        def get_gateway_models(self, db):
            return models

    monkeypatch.setattr("mcpgateway.services.llm_provider_service.LLMProviderService", lambda: DummyService())

    response = await llm_proxy_router.list_models(db=MagicMock(), current_user=USER_CTX)

    assert response["object"] == "list"
    assert response["data"][0]["id"] == "gpt-4"
    assert mock_permission_service.check_permission.await_count == 1
    assert mock_permission_service.check_permission.await_args.kwargs["permission"] == "llm.read"


@pytest.mark.asyncio
async def test_list_models_empty(monkeypatch: pytest.MonkeyPatch):
    class DummyService:
        def get_gateway_models(self, db):
            return []

    monkeypatch.setattr("mcpgateway.services.llm_provider_service.LLMProviderService", lambda: DummyService())

    response = await llm_proxy_router.list_models(db=MagicMock(), current_user=USER_CTX)

    assert response["object"] == "list"
    assert response["data"] == []


# ---------------------------------------------------------------------------
# Responses API endpoint tests
# ---------------------------------------------------------------------------


def _make_responses_request(**kwargs) -> "ResponsesAPIRequest":
    from mcpgateway.llm_schemas import ResponsesAPIRequest

    defaults = dict(model="gpt-4.1", input="Say hello")
    defaults.update(kwargs)
    return ResponsesAPIRequest(**defaults)


def _make_responses_response() -> "ResponsesAPIResponse":
    import time

    from mcpgateway.llm_schemas import ResponsesAPIResponse, ResponsesAPIUsage, ResponsesOutputMessage, ResponsesOutputText

    return ResponsesAPIResponse(
        id="resp_abc123",
        created_at=int(time.time()),
        model="gpt-4.1",
        status="completed",
        output=[
            ResponsesOutputMessage(
                id="msg_001",
                status="completed",
                role="assistant",
                content=[ResponsesOutputText(text="Hello!")],
            )
        ],
        usage=ResponsesAPIUsage(input_tokens=5, output_tokens=3, total_tokens=8),
    )


@pytest.mark.asyncio
async def test_create_response_denies_without_llm_invoke_permission(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)
    mock_permission_service.check_permission = AsyncMock(return_value=False)

    request = _make_responses_request()
    create_response = AsyncMock()
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "create_response", create_response)

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 403
    assert "Access denied" in excinfo.value.detail
    create_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_response_streaming_disabled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", False)

    request = _make_responses_request(stream=True)

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 400


@pytest.mark.asyncio
async def test_create_response_success(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = _make_responses_request()
    expected = _make_responses_response()
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "create_response", AsyncMock(return_value=expected))

    result = await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert result.id == "resp_abc123"
    assert mock_permission_service.check_permission.await_count == 1
    assert mock_permission_service.check_permission.await_args.kwargs["permission"] == "llm.invoke"


@pytest.mark.asyncio
async def test_create_response_streaming_success(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = _make_responses_request(stream=True)

    async def fake_stream(db, req):
        yield "event: response.created\ndata: {}\n\n"

    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "create_response_stream", fake_stream)

    result = await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert isinstance(result, StreamingResponse)
    assert result.media_type == "text/event-stream"


@pytest.mark.asyncio
async def test_create_response_model_not_found(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = _make_responses_request()
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "create_response", AsyncMock(side_effect=LLMModelNotFoundError("missing")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_create_response_provider_not_found(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    from mcpgateway.services.llm_provider_service import LLMProviderNotFoundError

    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = _make_responses_request()
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "create_response", AsyncMock(side_effect=LLMProviderNotFoundError("no provider")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 404


@pytest.mark.asyncio
async def test_create_response_auth_error(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    from mcpgateway.services.llm_proxy_service import LLMProxyAuthError

    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = _make_responses_request()
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "create_response", AsyncMock(side_effect=LLMProxyAuthError("bad key")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 401


@pytest.mark.asyncio
async def test_create_response_proxy_request_error(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    from mcpgateway.services.llm_proxy_service import LLMProxyRequestError

    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = _make_responses_request()
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "create_response", AsyncMock(side_effect=LLMProxyRequestError("timeout")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 502


@pytest.mark.asyncio
async def test_create_response_unexpected_error(monkeypatch: pytest.MonkeyPatch, mock_permission_service):
    monkeypatch.setattr(llm_proxy_router.settings, "llm_streaming_enabled", True)

    request = _make_responses_request()
    monkeypatch.setattr(llm_proxy_router.llm_proxy_service, "create_response", AsyncMock(side_effect=RuntimeError("boom")))

    with pytest.raises(HTTPException) as excinfo:
        await llm_proxy_router.create_response(request, db=MagicMock(), current_user=USER_CTX)

    assert excinfo.value.status_code == 500
    assert "Internal error" in excinfo.value.detail

