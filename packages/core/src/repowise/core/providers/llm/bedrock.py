"""Amazon Bedrock provider for repowise.

Uses the Bedrock Runtime Converse API via boto3 so any Bedrock-hosted
foundation model (Claude, Llama, Nova, Mistral, etc.) works behind one
interface. Credentials follow the standard AWS chain (env vars, shared
credentials file, IAM role, SSO).

Recommended models (as of 2026 — use the ID enabled in your account/region):
    - anthropic.claude-sonnet-4-6          — best quality/cost (default)
    - anthropic.claude-haiku-4-5-20251001  — fastest / cheapest
    - amazon.nova-lite-v1:0               — Amazon Nova

Cross-region inference profiles use a region prefix, e.g.
``us.anthropic.claude-sonnet-4-6``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

import structlog
from tenacity import RetryError, retry

from repowise.core.providers.llm.base import (
    BaseProvider,
    ChatStreamEvent,
    ChatToolCall,
    GeneratedResponse,
    ProviderError,
    ProviderModelOption,
    RateLimitError,
    ensure_reasoning_supported,
    fallback_model_option,
    provider_retry_stop,
    provider_retry_wait,
    provider_should_retry,
)
from repowise.core.rate_limiter import RateLimiter
from repowise.core.reasoning import ReasoningMode

if TYPE_CHECKING:
    from repowise.core.generation.cost_tracker import CostTracker

log = structlog.get_logger(__name__)

_DEFAULT_MODEL = "anthropic.claude-sonnet-4-6"
_DEFAULT_REGION = "us-east-1"

# Throttle / quota errors from Bedrock that should back off like HTTP 429s.
_RATE_LIMIT_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceQuotaExceededException",
        "RequestLimitExceeded",
        "ProvisionedThroughputExceededException",
    }
)


def _resolve_region(region: str | None) -> str:
    return (
        region
        or os.environ.get("BEDROCK_REGION")
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or _DEFAULT_REGION
    )


def _resolve_profile(profile: str | None) -> str | None:
    return profile or os.environ.get("AWS_PROFILE") or os.environ.get("BEDROCK_PROFILE")


def _make_boto3_client(service: str, *, region: str, profile: str | None) -> Any:
    import boto3

    if profile:
        session = boto3.Session(profile_name=profile, region_name=region)
        return session.client(service)
    return boto3.client(service, region_name=region)


def _client_error_code(exc: BaseException) -> str | None:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    error = response.get("Error")
    if not isinstance(error, dict):
        return None
    code = error.get("Code")
    return code if isinstance(code, str) else None


def _client_error_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    meta = response.get("ResponseMetadata")
    if not isinstance(meta, dict):
        return None
    status = meta.get("HTTPStatusCode")
    return status if isinstance(status, int) else None


def _raise_from_client_error(exc: BaseException) -> None:
    """Map a botocore ClientError to ProviderError / RateLimitError and raise."""
    code = _client_error_code(exc) or type(exc).__name__
    status = _client_error_status(exc)
    message = f"{code}: {exc}"
    if code in _RATE_LIMIT_ERROR_CODES or status == 429:
        raise RateLimitError("bedrock", message, status_code=429) from exc
    raise ProviderError("bedrock", message, status_code=status) from exc


def _extract_text_blocks(content: list[dict[str, Any]] | None) -> str:
    if not content:
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts)


def _usage_from_response(response: dict[str, Any]) -> tuple[int, int, int, dict[str, Any]]:
    usage = response.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    input_tokens = int(usage.get("inputTokens") or 0)
    output_tokens = int(usage.get("outputTokens") or 0)
    cached = int(usage.get("cacheReadInputTokens") or 0)
    return input_tokens, output_tokens, cached, dict(usage)


def _openai_tools_to_bedrock(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI function-calling tool defs to Bedrock toolSpec entries."""
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                continue
            tool_spec: dict[str, Any] = {
                "name": name,
                "inputSchema": {"json": fn.get("parameters") or {"type": "object", "properties": {}}},
            }
            description = fn.get("description")
            if isinstance(description, str) and description:
                tool_spec["description"] = description
            converted.append({"toolSpec": tool_spec})
            continue
        # Already Bedrock-shaped
        if "toolSpec" in tool:
            converted.append(tool)
    return converted


def _content_to_bedrock(content: Any) -> list[dict[str, Any]]:
    """Normalize an OpenAI-style message content value to Converse content blocks."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}] if content else []
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, str):
                if part:
                    blocks.append({"text": part})
            elif isinstance(part, dict):
                if (
                    (part.get("type") == "text" or "text" in part)
                    and isinstance(part.get("text"), str)
                ):
                    blocks.append({"text": part["text"]})
                elif "toolUse" in part or "toolResult" in part:
                    blocks.append(part)
        return blocks
    return [{"text": str(content)}]


def _messages_to_bedrock(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert OpenAI chat messages to Bedrock Converse messages.

    System messages are stripped (passed separately via ``system=``).
    Tool-role messages become ``toolResult`` content blocks on a user turn.
    Assistant tool_calls become ``toolUse`` content blocks.
    """
    bedrock_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue

        if role == "tool":
            tool_call_id = msg.get("tool_call_id") or msg.get("id") or ""
            raw_content = msg.get("content", "")
            if isinstance(raw_content, (dict, list)):
                result_content: Any = raw_content
            else:
                try:
                    result_content = json.loads(raw_content) if raw_content else {}
                except Exception:
                    result_content = {"result": str(raw_content)}
            tool_result_block = {
                "toolResult": {
                    "toolUseId": tool_call_id,
                    "content": (
                        [{"json": result_content}]
                        if isinstance(result_content, dict)
                        else [{"text": str(result_content)}]
                    ),
                }
            }
            if bedrock_messages and bedrock_messages[-1]["role"] == "user":
                bedrock_messages[-1]["content"].append(tool_result_block)
            else:
                bedrock_messages.append({"role": "user", "content": [tool_result_block]})
            continue

        if role == "assistant":
            content_blocks = _content_to_bedrock(msg.get("content"))
            tool_calls = msg.get("tool_calls") or []
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args else {}
                    except Exception:
                        parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                content_blocks.append(
                    {
                        "toolUse": {
                            "toolUseId": tc.get("id") or "",
                            "name": fn.get("name") or "",
                            "input": parsed_args,
                        }
                    }
                )
            if content_blocks:
                bedrock_messages.append({"role": "assistant", "content": content_blocks})
            continue

        # user (and anything else) → user
        content_blocks = _content_to_bedrock(msg.get("content"))
        if content_blocks:
            bedrock_messages.append({"role": "user", "content": content_blocks})

    return bedrock_messages


def _bedrock_model_options(
    region: str,
    profile: str | None,
    fallback_model: str,
) -> tuple[ProviderModelOption, ...]:
    fallback = fallback_model_option(fallback_model)
    try:
        client = _make_boto3_client("bedrock", region=region, profile=profile)
        response = client.list_foundation_models(byOutputModality="TEXT")
        summaries = response.get("modelSummaries") or []
    except Exception:
        return (fallback,)

    if not isinstance(summaries, list):
        return (fallback,)

    options: list[ProviderModelOption] = []
    seen: set[str] = set()
    for raw in summaries:
        if not isinstance(raw, dict):
            continue
        model_id = raw.get("modelId")
        if not isinstance(model_id, str) or not model_id or model_id in seen:
            continue
        # Prefer models that accept text input for chat/doc generation.
        input_mods = raw.get("inputModalities") or []
        if isinstance(input_mods, list) and input_mods and "TEXT" not in input_mods:
            continue
        seen.add(model_id)
        name = raw.get("modelName")
        provider = raw.get("providerName")
        label_parts = [p for p in (provider, name) if isinstance(p, str) and p]
        label = f"{' / '.join(label_parts)} ({model_id})" if label_parts else model_id
        options.append(
            ProviderModelOption(
                model=model_id,
                label=label,
                reasoning_modes=("auto",),
                recommended=model_id == fallback_model,
                source="api",
                notes="listed via bedrock.list_foundation_models",
            )
        )

    if not options:
        return (fallback,)

    options.sort(key=lambda option: option.model)
    return tuple(options)


class BedrockProvider(BaseProvider):
    """Amazon Bedrock Converse provider.

    Args:
        model:        Bedrock model ID or inference profile ID.
                      Defaults to anthropic.claude-sonnet-4-6.
        region:       AWS region. Falls back to BEDROCK_REGION /
                      AWS_REGION / AWS_DEFAULT_REGION / us-east-1.
        profile:      Optional named AWS shared-credentials profile.
        rate_limiter: Optional RateLimiter instance.
        cost_tracker: Optional CostTracker for usage recording.
    """

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        region: str | None = None,
        profile: str | None = None,
        rate_limiter: RateLimiter | None = None,
        cost_tracker: CostTracker | None = None,
        # Accepted for registry/CLI symmetry with other providers; unused —
        # Bedrock authenticates via the AWS credential chain, not an API key.
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        del api_key, base_url
        self._model = model or os.environ.get("BEDROCK_MODEL") or _DEFAULT_MODEL
        self._region = _resolve_region(region)
        self._profile = _resolve_profile(profile)
        self._rate_limiter = rate_limiter
        self._cost_tracker = cost_tracker
        self._runtime_client: Any | None = None

    def _get_runtime_client(self) -> Any:
        if self._runtime_client is None:
            self._runtime_client = _make_boto3_client(
                "bedrock-runtime",
                region=self._region,
                profile=self._profile,
            )
        return self._runtime_client

    @property
    def provider_name(self) -> str:
        return "bedrock"

    @property
    def model_name(self) -> str:
        return self._model

    def supported_reasoning_modes(self) -> tuple[ReasoningMode, ...]:
        return ("auto",)

    def available_model_options(self) -> tuple[ProviderModelOption, ...]:
        return _bedrock_model_options(self._region, self._profile, self._model)

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.3,
        request_id: str | None = None,
        reasoning: ReasoningMode = "auto",
        cache_hints: tuple = (),
    ) -> GeneratedResponse:
        del cache_hints
        ensure_reasoning_supported("bedrock", self._model, reasoning)
        if self._rate_limiter:
            await self._rate_limiter.acquire(estimated_tokens=max_tokens)

        log.debug(
            "bedrock.generate.start",
            model=self._model,
            region=self._region,
            max_tokens=max_tokens,
            request_id=request_id,
        )

        try:
            return await self._generate_with_retry(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                request_id=request_id,
            )
        except RetryError as exc:
            raise ProviderError(
                "bedrock",
                f"All retries exhausted: {exc}",
            ) from exc

    @retry(
        retry=provider_should_retry,
        stop=provider_retry_stop,
        wait=provider_retry_wait,
        reraise=True,
    )
    async def _generate_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        request_id: str | None,
    ) -> GeneratedResponse:
        model = self._model

        def _call_sync() -> GeneratedResponse:
            from botocore.exceptions import ClientError

            client = self._get_runtime_client()
            kwargs: dict[str, Any] = {
                "modelId": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": user_prompt}],
                    }
                ],
                "inferenceConfig": {
                    "maxTokens": max_tokens,
                    "temperature": temperature,
                },
            }
            if system_prompt:
                kwargs["system"] = [{"text": system_prompt}]

            try:
                response = client.converse(**kwargs)
            except ClientError as exc:
                _raise_from_client_error(exc)
                raise  # pragma: no cover — _raise_from_client_error always raises
            except Exception as exc:
                raise ProviderError("bedrock", f"{type(exc).__name__}: {exc}") from exc

            output = response.get("output") or {}
            message = output.get("message") or {}
            content = _extract_text_blocks(message.get("content"))
            input_tokens, output_tokens, cached, usage = _usage_from_response(response)
            return GeneratedResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached,
                usage=usage,
            )

        try:
            result = await asyncio.to_thread(_call_sync)
        except (RateLimitError, ProviderError):
            raise
        except Exception as exc:
            raise ProviderError("bedrock", f"{type(exc).__name__}: {exc}") from exc

        log.debug(
            "bedrock.generate.done",
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            request_id=request_id,
        )

        if self._cost_tracker is not None:
            with contextlib.suppress(Exception):
                await self._cost_tracker.record(
                    model=self._model,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    operation="doc_generation",
                    file_path=None,
                )

        return result

    # --- ChatProvider protocol implementation ---

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int = 8192,
        temperature: float = 0.7,
        request_id: str | None = None,
        tool_executor: Any | None = None,
    ) -> AsyncIterator[ChatStreamEvent]:
        del tool_executor
        model = self._model
        bedrock_messages = _messages_to_bedrock(messages)
        bedrock_tools = _openai_tools_to_bedrock(tools) if tools else []

        def _start_stream() -> Iterator[dict[str, Any]]:
            from botocore.exceptions import ClientError

            client = self._get_runtime_client()
            kwargs: dict[str, Any] = {
                "modelId": model,
                "messages": bedrock_messages,
                "inferenceConfig": {
                    "maxTokens": max_tokens,
                    "temperature": temperature,
                },
            }
            if system_prompt:
                kwargs["system"] = [{"text": system_prompt}]
            if bedrock_tools:
                kwargs["toolConfig"] = {"tools": bedrock_tools}

            try:
                response = client.converse_stream(**kwargs)
            except ClientError as exc:
                _raise_from_client_error(exc)
                raise  # pragma: no cover
            except Exception as exc:
                raise ProviderError("bedrock", f"{type(exc).__name__}: {exc}") from exc

            stream = response.get("stream")
            if stream is None:
                return iter(())
            return iter(stream)

        try:
            stream_iter = await asyncio.to_thread(_start_stream)
        except (RateLimitError, ProviderError):
            raise
        except Exception as exc:
            raise ProviderError("bedrock", f"{type(exc).__name__}: {exc}") from exc

        # Accumulate in-progress tool uses keyed by content-block index.
        tool_acc: dict[int, dict[str, Any]] = {}
        stop_reason = "end_turn"

        try:
            while True:
                try:
                    chunk = await asyncio.to_thread(next, stream_iter, None)
                except Exception as exc:
                    from botocore.exceptions import ClientError

                    if isinstance(exc, ClientError):
                        _raise_from_client_error(exc)
                    raise ProviderError("bedrock", f"{type(exc).__name__}: {exc}") from exc

                if chunk is None:
                    break

                # Yield control so concurrent tasks can progress during sync I/O.
                await asyncio.sleep(0)

                if "contentBlockStart" in chunk:
                    start = chunk["contentBlockStart"].get("start") or {}
                    idx = chunk["contentBlockStart"].get("contentBlockIndex", 0)
                    tool_use = start.get("toolUse")
                    if isinstance(tool_use, dict):
                        tool_acc[idx] = {
                            "id": tool_use.get("toolUseId") or "",
                            "name": tool_use.get("name") or "",
                            "arguments": "",
                        }
                    continue

                if "contentBlockDelta" in chunk:
                    delta = chunk["contentBlockDelta"].get("delta") or {}
                    idx = chunk["contentBlockDelta"].get("contentBlockIndex", 0)
                    if "text" in delta and isinstance(delta["text"], str):
                        yield ChatStreamEvent(type="text_delta", text=delta["text"])
                    tool_delta = delta.get("toolUse")
                    if isinstance(tool_delta, dict) and idx in tool_acc:
                        fragment = tool_delta.get("input")
                        if isinstance(fragment, str):
                            tool_acc[idx]["arguments"] += fragment
                        elif isinstance(fragment, dict):
                            # Some models emit the full input object in one delta.
                            tool_acc[idx]["arguments"] = json.dumps(fragment)
                    continue

                if "contentBlockStop" in chunk:
                    continue

                if "messageStop" in chunk:
                    reason = chunk["messageStop"].get("stopReason")
                    if reason == "tool_use":
                        stop_reason = "tool_use"
                    elif reason == "max_tokens":
                        stop_reason = "max_tokens"
                    else:
                        stop_reason = "end_turn"
                    continue

                if "metadata" in chunk:
                    usage = (chunk["metadata"] or {}).get("usage") or {}
                    if isinstance(usage, dict):
                        yield ChatStreamEvent(
                            type="usage",
                            input_tokens=int(usage.get("inputTokens") or 0),
                            output_tokens=int(usage.get("outputTokens") or 0),
                        )

            for idx in sorted(tool_acc.keys()):
                acc = tool_acc[idx]
                raw_args = acc["arguments"]
                try:
                    args = json.loads(raw_args) if raw_args else {}
                except Exception:
                    args = {}
                if not isinstance(args, dict):
                    args = {"value": args}
                yield ChatStreamEvent(
                    type="tool_start",
                    tool_call=ChatToolCall(
                        id=acc["id"],
                        name=acc["name"],
                        arguments=args,
                    ),
                )

            yield ChatStreamEvent(type="stop", stop_reason=stop_reason)
        except (RateLimitError, ProviderError):
            raise
        except Exception as exc:
            raise ProviderError("bedrock", f"{type(exc).__name__}: {exc}") from exc
