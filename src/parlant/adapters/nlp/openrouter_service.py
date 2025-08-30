# Copyright 2025 Emcie Co Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
import time
from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APITimeoutError,
    AsyncClient,
    ConflictError,
    InternalServerError,
    RateLimitError,
)
from typing import Any, Mapping
from typing_extensions import override
import json
import jsonfinder  # type: ignore
import os

from pydantic import ValidationError
import tiktoken

from parlant.adapters.nlp.common import normalize_json_output
from parlant.adapters.nlp.openai_service import OpenAITextEmbedding3Large
from parlant.core.engines.alpha.canned_response_generator import (
    CannedResponseDraftSchema,
    CannedResponseSelectionSchema,
)
from parlant.core.engines.alpha.guideline_matching.generic.journey_node_selection_batch import (
    JourneyNodeSelectionSchema,
)
from parlant.core.engines.alpha.prompt_builder import PromptBuilder
from parlant.core.engines.alpha.tool_calling.single_tool_batch import SingleToolBatchSchema
from parlant.core.loggers import LogLevel, Logger
from parlant.core.nlp.policies import policy, retry
from parlant.core.nlp.tokenization import EstimatingTokenizer
from parlant.core.nlp.service import NLPService
from parlant.core.nlp.embedding import Embedder
from parlant.core.nlp.generation import (
    T,
    SchematicGenerator,
    SchematicGenerationResult,
)
from parlant.core.nlp.generation_info import GenerationInfo, UsageInfo
from parlant.core.nlp.moderation import ModerationService, NoModeration


RATE_LIMIT_ERROR_MESSAGE = (
    "OpenRouter API rate limit exceeded. Possible reasons:\n"
    "1. Your account may have insufficient API credits.\n"
    "2. You may be using a free-tier account with limited request capacity.\n"
    "3. You might have exceeded the requests-per-minute limit for your account.\n\n"
    "Recommended actions:\n"
    "- Check your OpenRouter account balance and billing status.\n"
    "- Review your API usage limits in OpenRouter's dashboard.\n"
    "- For more details on rate limits and usage, visit:\n"
    "  https://openrouter.ai/docs\n"
)


class OpenRouterEstimatingTokenizer(EstimatingTokenizer):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        # OpenRouter normalizes token counting using GPT-4o tokenizer
        try:
            self.encoding = tiktoken.encoding_for_model("gpt-4o")
        except KeyError:
            # Fallback to cl100k_base if gpt-4o not available
            self.encoding = tiktoken.get_encoding("cl100k_base")

    @override
    async def estimate_token_count(self, prompt: str) -> int:
        tokens = self.encoding.encode(prompt)
        return len(tokens)


class OpenRouterSchematicGenerator(SchematicGenerator[T]):
    supported_openrouter_params = ["temperature", "max_tokens", "top_p", "frequency_penalty", "presence_penalty"]
    supported_hints = supported_openrouter_params + ["strict"]

    def __init__(
        self,
        model_name: str,
        logger: Logger,
        max_context_tokens: int = 128 * 1024,
    ) -> None:
        self.model_name = model_name
        self._logger = logger
        self._max_context_tokens = max_context_tokens

        # OpenRouter uses OpenAI SDK with custom base URL
        self._client = AsyncClient(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        )

        # Optional headers for app attribution
        self._extra_headers = {}
        if app_name := os.environ.get("OPENROUTER_APP_NAME"):
            self._extra_headers["X-Title"] = app_name
        if site_url := os.environ.get("OPENROUTER_SITE_URL"):
            self._extra_headers["HTTP-Referer"] = site_url

        self._tokenizer = OpenRouterEstimatingTokenizer(model_name=self.model_name)

    @property
    @override
    def id(self) -> str:
        return f"openrouter/{self.model_name}"

    @property
    @override
    def tokenizer(self) -> OpenRouterEstimatingTokenizer:
        return self._tokenizer

    @property
    @override
    def max_tokens(self) -> int:
        return self._max_context_tokens

    @policy(
        [
            retry(
                exceptions=(
                    APIConnectionError,
                    APITimeoutError,
                    ConflictError,
                    RateLimitError,
                    APIResponseValidationError,
                ),
            ),
            retry(InternalServerError, max_exceptions=2, wait_times=(1.0, 5.0)),
        ]
    )
    @override
    async def generate(
        self,
        prompt: str | PromptBuilder,
        hints: Mapping[str, Any] = {},
    ) -> SchematicGenerationResult[T]:
        with self._logger.scope("OpenRouterSchematicGenerator"):
            with self._logger.operation(
                f"LLM Request ({self.schema.__name__})", level=LogLevel.TRACE
            ):
                return await self._do_generate(prompt, hints)

    async def _do_generate(
        self,
        prompt: str | PromptBuilder,
        hints: Mapping[str, Any] = {},
    ) -> SchematicGenerationResult[T]:
        if isinstance(prompt, PromptBuilder):
            prompt = prompt.build()

        openrouter_api_arguments = {k: v for k, v in hints.items() if k in self.supported_openrouter_params}

        # OpenRouter supports JSON mode but not strict structured outputs
        # We'll use JSON mode for all requests
        try:
            t_start = time.time()
            response = await self._client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_name,
                response_format={"type": "json_object"},
                extra_headers=self._extra_headers,
                **openrouter_api_arguments,
            )
            t_end = time.time()
        except RateLimitError:
            self._logger.error(RATE_LIMIT_ERROR_MESSAGE)
            raise

        if response.usage:
            self._logger.trace(response.usage.model_dump_json(indent=2))

        raw_content = response.choices[0].message.content or "{}"

        try:
            json_content = json.loads(normalize_json_output(raw_content))
        except json.JSONDecodeError:
            self._logger.warning(f"Invalid JSON returned by {self.model_name}:\n{raw_content})")
            json_content = jsonfinder.only_json(raw_content)[2]
            self._logger.warning("Found JSON content within model response; continuing...")

        try:
            content = self.schema.model_validate(json_content)

            assert response.usage

            return SchematicGenerationResult(
                content=content,
                info=GenerationInfo(
                    schema_name=self.schema.__name__,
                    model=self.id,
                    duration=(t_end - t_start),
                    usage=UsageInfo(
                        input_tokens=response.usage.prompt_tokens,
                        output_tokens=response.usage.completion_tokens,
                        extra={},
                    ),
                ),
            )

        except ValidationError as e:
            self._logger.error(
                f"Error: {e.json(indent=2)}\nJSON content returned by {self.model_name} does not match expected schema:\n{raw_content}"
            )
            raise


# OpenAI Models via OpenRouter
class GPT_4o_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="openai/gpt-4o", logger=logger, max_context_tokens=128 * 1024)


class GPT_4o_Mini_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="openai/gpt-4o-mini", logger=logger, max_context_tokens=128 * 1024)


class GPT_4_Turbo_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="openai/gpt-4-turbo", logger=logger, max_context_tokens=128 * 1024)


# Anthropic Models via OpenRouter
class Claude_3_5_Sonnet_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="anthropic/claude-3.5-sonnet", logger=logger, max_context_tokens=200 * 1024)


class Claude_3_Opus_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="anthropic/claude-3-opus", logger=logger, max_context_tokens=200 * 1024)


class Claude_3_Haiku_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="anthropic/claude-3-haiku", logger=logger, max_context_tokens=200 * 1024)


# Meta Llama Models via OpenRouter
class Llama_3_1_405B_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="meta-llama/llama-3.1-405b-instruct", logger=logger, max_context_tokens=128 * 1024)


class Llama_3_1_70B_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="meta-llama/llama-3.1-70b-instruct", logger=logger, max_context_tokens=128 * 1024)


class Llama_3_1_8B_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="meta-llama/llama-3.1-8b-instruct", logger=logger, max_context_tokens=128 * 1024)


# Google Gemini Models via OpenRouter
class Gemini_2_Flash_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="google/gemini-2.0-flash-exp:free", logger=logger, max_context_tokens=1024 * 1024)


class Gemini_Pro_1_5_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="google/gemini-pro-1.5", logger=logger, max_context_tokens=2 * 1024 * 1024)


# DeepSeek Models via OpenRouter
class DeepSeek_V3_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="deepseek/deepseek-chat", logger=logger, max_context_tokens=64 * 1024)


# Mistral Models via OpenRouter
class Mistral_Large_OR(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(model_name="mistralai/mistral-large", logger=logger, max_context_tokens=128 * 1024)


class OpenRouterService(NLPService):
    @staticmethod
    def verify_environment() -> str | None:
        """Returns an error message if the environment is not set up correctly."""

        if not os.environ.get("OPENROUTER_API_KEY"):
            return """\
You're using the OpenRouter NLP service, but OPENROUTER_API_KEY is not set.
Please set OPENROUTER_API_KEY in your environment before running Parlant.

To get an API key, visit: https://openrouter.ai/keys
"""

        # Check if OpenAI key is available for embeddings (optional)
        if not os.environ.get("OPENAI_API_KEY"):
            return """\
Warning: OPENAI_API_KEY is not set. 
OpenRouter doesn't support embeddings, so Parlant will fall back to OpenAI's text-embedding-3-large.
If you need embedding functionality, please set OPENAI_API_KEY.
Otherwise, embeddings will not be available.
"""

        return None

    def __init__(
        self,
        logger: Logger,
        default_model: str = "openai/gpt-4o",
    ) -> None:
        self._logger = logger
        self._default_model = default_model
        self._logger.info(f"Initialized OpenRouterService with default model: {default_model}")

    @override
    async def get_schematic_generator(self, t: type[T]) -> OpenRouterSchematicGenerator[T]:
        # Model selection strategy based on task complexity
        # You can customize this mapping based on your needs
        model_mapping = {
            SingleToolBatchSchema: GPT_4o_OR[SingleToolBatchSchema],
            JourneyNodeSelectionSchema: Claude_3_5_Sonnet_OR[JourneyNodeSelectionSchema],
            CannedResponseDraftSchema: Claude_3_5_Sonnet_OR[CannedResponseDraftSchema],
            CannedResponseSelectionSchema: Claude_3_5_Sonnet_OR[CannedResponseSelectionSchema],
        }
        
        # Get the appropriate model class or use default
        if t in model_mapping:
            return model_mapping[t](self._logger)  # type: ignore
        
        # Default to GPT-4o for other schemas
        return GPT_4o_OR[t](self._logger)

    @override
    async def get_embedder(self) -> Embedder:
        # OpenRouter doesn't support embeddings, so we fall back to OpenAI
        # This requires OPENAI_API_KEY to be set
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError(
                "OpenRouter doesn't support embeddings. "
                "Please set OPENAI_API_KEY to use OpenAI's embedding models as fallback."
            )
        
        self._logger.info("Using OpenAI embeddings as fallback (OpenRouter doesn't support embeddings)")
        return OpenAITextEmbedding3Large(self._logger)

    @override
    async def get_moderation_service(self) -> ModerationService:
        # OpenRouter doesn't provide moderation services
        # Return NoModeration to disable content filtering
        self._logger.info("OpenRouter doesn't provide moderation - using NoModeration")
        return NoModeration()