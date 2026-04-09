# -*- coding: utf-8 -*-
"""Location: ./mcpgateway/middleware/compression.py
Copyright 2025
SPDX-License-Identifier: Apache-2.0
Authors: Mihai Criveti

SSE-Aware Compression Middleware for ContextForge.

This module wraps starlette-compress to skip compression for Server-Sent Events (SSE)
responses, which should not be compressed as it can break streaming behavior.
"""

# Third-Party
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette_compress import CompressMiddleware

# First-Party
from mcpgateway.config import settings

_RAW_SEND_KEY = "_sse_raw_send"


class _SSEBridgeApp:
    """Inner ASGI app that routes response messages to the correct sender.

    When ``CompressMiddleware`` wraps this app it provides a *compressed* send
    callable.  The bridge inspects the first ``http.response.start`` message: if
    the ``Content-Type`` header is ``text/event-stream`` every message is
    forwarded to the *raw* send (injected into ``scope`` under
    ``_RAW_SEND_KEY``); otherwise messages go through the *compressed* send so
    compression is applied normally.

    This design avoids running the application twice—only the send callable is
    switched after the first response-start event is observed.
    """

    def __init__(self, real_app: ASGIApp) -> None:  # noqa: D107
        self.real_app = real_app

    @staticmethod
    def _is_sse_response(headers: list) -> bool:
        for name, value in headers:
            if name.lower() == b"content-type" and value.lower().startswith(b"text/event-stream"):
                return True
        return False

    async def __call__(self, scope: Scope, receive: Receive, compressed_send: Send) -> None:
        raw_send: Send = scope.get(_RAW_SEND_KEY, compressed_send)
        use_raw: list[bool] = [False]
        decided: list[bool] = [False]

        async def routing_send(message: dict) -> None:
            if not decided[0] and message["type"] == "http.response.start":
                decided[0] = True
                use_raw[0] = self._is_sse_response(message.get("headers", []))
            target: Send = raw_send if use_raw[0] else compressed_send
            await target(message)

        await self.real_app(scope, receive, routing_send)


class SSEAwareCompressMiddleware:
    """
    Compression middleware that skips compression for SSE responses.

    Server-Sent Events (text/event-stream) responses should not be compressed
    because compression can buffer the stream and break real-time delivery.

    Two bypass paths exist:

    1. **Path-based** — when ``json_response_enabled=False`` (SSE mode), /mcp
       endpoints bypass compression at request time (before headers are known).
    2. **Content-type-based** — any response with
       ``Content-Type: text/event-stream`` bypasses compression regardless of
       path.  This covers the LLM proxy streaming endpoints
       (``/v1/chat/completions``, ``/v1/responses``) and any future SSE
       endpoints added to the gateway.

    When ``json_response_enabled=True`` (default), all non-SSE responses
    including /mcp are compressed normally since they return JSON.

    Examples:
        >>> from unittest.mock import AsyncMock
        >>> app = AsyncMock()
        >>> middleware = SSEAwareCompressMiddleware(app, minimum_size=500)
        >>> isinstance(middleware, SSEAwareCompressMiddleware)
        True
        >>> middleware.app is app
        True

        >>> # Test path matching logic
        >>> def is_mcp_path(path):
        ...     return path == "/mcp" or path == "/mcp/" or path.endswith("/mcp") or path.endswith("/mcp/")
        >>> is_mcp_path("/mcp")
        True
        >>> is_mcp_path("/mcp/")
        True
        >>> is_mcp_path("/servers/123/mcp")
        True
        >>> is_mcp_path("/servers/123/mcp/")
        True
        >>> is_mcp_path("/tools")
        False
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        minimum_size: int = 500,
        gzip_level: int = 6,
        brotli_quality: int = 4,
        zstd_level: int = 3,
    ) -> None:
        """
        Initialize the SSE-aware compression middleware.

        Args:
            app: The ASGI application to wrap.
            minimum_size: Minimum response size to compress (bytes).
            gzip_level: GZip compression level (1-9).
            brotli_quality: Brotli compression quality (0-11).
            zstd_level: Zstandard compression level.

        Example:
            >>> from unittest.mock import AsyncMock
            >>> app = AsyncMock()
            >>> middleware = SSEAwareCompressMiddleware(app, minimum_size=1000)
            >>> middleware.minimum_size
            1000
        """
        self.app = app
        self.minimum_size = minimum_size
        self.gzip_level = gzip_level
        self.brotli_quality = brotli_quality
        self.zstd_level = zstd_level

        # _SSEBridgeApp sits between CompressMiddleware and the real app so it
        # can choose per-response whether to use the compressed or raw send.
        self._bridge = _SSEBridgeApp(app)
        self.compress_app = CompressMiddleware(
            self._bridge,
            minimum_size=minimum_size,
            gzip_level=gzip_level,
            brotli_quality=brotli_quality,
            zstd_level=zstd_level,
        )

    def _is_mcp_path(self, path: str) -> bool:
        """Check if the path is an MCP endpoint.

        Args:
            path: The request path to check.

        Returns:
            True if the path is an MCP endpoint, False otherwise.
        """
        return path in {"/mcp", "/mcp/"} or path.endswith("/mcp") or path.endswith("/mcp/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """
        Process the ASGI request, skipping compression for SSE responses.

        Bypass logic (in order):

        1. Non-HTTP scopes go through compression unchanged.
        2. When SSE mode is active (``json_response_enabled=False``), /mcp
           paths bypass compression at request time.
        3. All other HTTP requests go through ``CompressMiddleware`` with the
           raw ``send`` injected into ``scope`` so that ``_SSEBridgeApp`` can
           switch to it when a ``text/event-stream`` response is detected.

        Args:
            scope: The ASGI connection scope.
            receive: The ASGI receive callable.
            send: The ASGI send callable.

        Example:
            >>> import asyncio
            >>> from unittest.mock import AsyncMock, patch
            >>> app = AsyncMock()
            >>> middleware = SSEAwareCompressMiddleware(app)
            >>> # Non-HTTP requests pass through to compress middleware
            >>> scope = {"type": "websocket"}
            >>> asyncio.run(middleware(scope, AsyncMock(), AsyncMock()))
        """
        if scope["type"] != "http":
            await self.compress_app(scope, receive, send)
            return

        path = scope.get("path", "")

        # Path-based bypass: MCP SSE mode (no need to inspect response headers)
        if not settings.json_response_enabled and self._is_mcp_path(path):
            await self.app(scope, receive, send)
            return

        # Inject the raw send so _SSEBridgeApp can use it when SSE is detected.
        # Scope must be copied to avoid mutating the shared dict.
        augmented_scope: Scope = {**scope, _RAW_SEND_KEY: send}
        await self.compress_app(augmented_scope, receive, send)

