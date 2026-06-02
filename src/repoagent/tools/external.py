"""External namespace tools with retry and rate-limit metadata."""

from __future__ import annotations

import json
import urllib.request

from repoagent.errors import RetryableToolError, ToolExecutionError
from repoagent.registry import ToolRegistry, ToolSpec
from repoagent.tools.base import ToolContext


def _schema(**properties: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {key: {"type": value} for key, value in properties.items()},
    }


def register(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="external.http_get_json",
            namespace="external",
            description="Fetch a JSON document over HTTP with rate limiting and retry.",
            input_schema=_schema(url="string"),
            output_schema={"type": "object"},
            handler=http_get_json,
            retryable=True,
            external=True,
            tags={"external", "http", "json"},
        )
    )
    registry.register(
        ToolSpec(
            name="external.http_head",
            namespace="external",
            description="Issue an HTTP HEAD request with rate limiting and retry.",
            input_schema=_schema(url="string"),
            output_schema={"type": "object"},
            handler=http_head,
            retryable=True,
            external=True,
            tags={"external", "http", "metadata"},
        )
    )


def http_get_json(ctx: ToolContext) -> dict[str, object]:
    url = str(ctx.args["url"])
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
            return {"url": url, "status": response.status, "data": data}
    except TimeoutError as exc:
        raise RetryableToolError(f"timeout fetching {url}") from exc
    except OSError as exc:
        raise RetryableToolError(f"network error fetching {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ToolExecutionError(f"response was not JSON: {url}") from exc


def http_head(ctx: ToolContext) -> dict[str, object]:
    url = str(ctx.args["url"])
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return {"url": url, "status": response.status, "headers": dict(response.headers)}
    except TimeoutError as exc:
        raise RetryableToolError(f"timeout fetching headers for {url}") from exc
    except OSError as exc:
        raise RetryableToolError(f"network error fetching headers for {url}: {exc}") from exc
