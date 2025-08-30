# OpenRouter Integration

OpenRouter provides a unified API to access hundreds of AI models from various providers through a single endpoint. This adapter allows you to use OpenRouter with Parlant, giving you access to models from OpenAI, Anthropic, Meta, Google, and many other providers.

## Features

- **Multi-Model Access**: Use models from OpenAI, Anthropic, Meta, Google, Mistral, and more through a single API
- **Automatic Fallbacks**: OpenRouter can automatically fallback to alternative models if your primary choice is unavailable
- **Usage Tracking**: Built-in usage analytics and cost tracking across all models
- **JSON Mode Support**: All models support JSON output mode for structured generation
- **Simple Integration**: Uses the standard OpenAI SDK with a custom base URL

## Installation

OpenRouter integration is included in Parlant. You just need to set up your API credentials:

```bash
# Required: Your OpenRouter API key
export OPENROUTER_API_KEY="sk-or-v1-..."

# Optional: OpenAI API key for embeddings (OpenRouter doesn't support embeddings)
export OPENAI_API_KEY="sk-..."

# Optional: App attribution
export OPENROUTER_APP_NAME="My Parlant App"
export OPENROUTER_SITE_URL="https://myapp.com"
```

## Quick Start

```python
import parlant.sdk as p
from parlant.adapters.nlp.openrouter_service import OpenRouterService

def load_openrouter_service(container: p.Container) -> p.NLPService:
    return OpenRouterService(
        logger=container[p.Logger],
        default_model="openai/gpt-4o",  # Choose your default model
    )

async def main():
    async with p.Server(nlp_service=load_openrouter_service) as server:
        agent = await server.create_agent(
            name="MultiModelBot",
            description="Agent powered by OpenRouter"
        )
        # Your agent configuration...
```

## Available Models

The OpenRouter adapter includes pre-configured classes for popular models:

### OpenAI Models
- `GPT_4o_OR`: OpenAI GPT-4o (latest)
- `GPT_4o_Mini_OR`: OpenAI GPT-4o Mini (cost-effective)
- `GPT_4_Turbo_OR`: OpenAI GPT-4 Turbo

### Anthropic Models
- `Claude_3_5_Sonnet_OR`: Claude 3.5 Sonnet (high performance)
- `Claude_3_Opus_OR`: Claude 3 Opus (most capable)
- `Claude_3_Haiku_OR`: Claude 3 Haiku (fastest)

### Meta Llama Models
- `Llama_3_1_405B_OR`: Llama 3.1 405B (largest open model)
- `Llama_3_1_70B_OR`: Llama 3.1 70B (balanced)
- `Llama_3_1_8B_OR`: Llama 3.1 8B (efficient)

### Google Gemini Models
- `Gemini_2_Flash_OR`: Gemini 2.0 Flash (free tier available)
- `Gemini_Pro_1_5_OR`: Gemini Pro 1.5 (2M context window)

### Other Models
- `DeepSeek_V3_OR`: DeepSeek V3
- `Mistral_Large_OR`: Mistral Large

## Custom Model Configuration

You can use any model available on OpenRouter by creating a custom generator:

```python
class MyCustomModel(OpenRouterSchematicGenerator[T]):
    def __init__(self, logger: Logger) -> None:
        super().__init__(
            model_name="provider/model-name",  # Use the OpenRouter model ID
            logger=logger,
            max_context_tokens=128 * 1024  # Set appropriate context size
        )
```

## Model Selection Strategy

The OpenRouterService automatically selects appropriate models for different tasks:

```python
# In OpenRouterService.get_schematic_generator()
model_mapping = {
    SingleToolBatchSchema: GPT_4o_OR,  # Tool calling
    JourneyNodeSelectionSchema: Claude_3_5_Sonnet_OR,  # Complex reasoning
    CannedResponseDraftSchema: Claude_3_5_Sonnet_OR,  # Creative writing
    CannedResponseSelectionSchema: Claude_3_5_Sonnet_OR,  # Selection tasks
}
```

You can customize this mapping based on your needs and model performance.

## Limitations

### No Native Embedding Support
OpenRouter doesn't provide embedding models. The adapter falls back to OpenAI's text-embedding-3-large if OPENAI_API_KEY is set. If you don't need embeddings, you can run without the OpenAI key.

### No Moderation Service
OpenRouter doesn't offer content moderation. The adapter uses `NoModeration` class, which means no content filtering is applied. Consider implementing your own moderation if needed.

### JSON Mode Only
OpenRouter doesn't support OpenAI's strict structured output mode. All generations use JSON mode with schema validation on the client side.

## Configuration Options

### Environment Variables

- `OPENROUTER_API_KEY` (required): Your OpenRouter API key
- `OPENAI_API_KEY` (optional): For embedding fallback
- `OPENROUTER_APP_NAME` (optional): Your app name for attribution
- `OPENROUTER_SITE_URL` (optional): Your site URL for attribution

### Default Model

You can specify the default model when initializing the service:

```python
OpenRouterService(
    logger=logger,
    default_model="anthropic/claude-3.5-sonnet"  # Any OpenRouter model ID
)
```

## Cost Optimization

OpenRouter provides transparent pricing across all models. Tips for cost optimization:

1. **Use appropriate models**: Don't use GPT-4 for simple tasks that GPT-4o-mini can handle
2. **Enable caching**: OpenRouter supports prompt caching for reduced costs
3. **Monitor usage**: Check your OpenRouter dashboard for usage analytics
4. **Consider free tiers**: Some models like Gemini 2.0 Flash offer free tiers

## Example Usage

See the complete example in [`examples/openrouter_example.py`](../../../examples/openrouter_example.py) for a full implementation.

## Troubleshooting

### Rate Limits
If you encounter rate limits, the service will automatically retry with exponential backoff. Check your OpenRouter dashboard for current limits and upgrade your plan if needed.

### Model Availability
Some models may be temporarily unavailable. OpenRouter can automatically fallback to alternative models if configured in your account settings.

### JSON Parsing Errors
The adapter includes robust JSON parsing with fallback to `jsonfinder` for extracting JSON from malformed responses.

## API Reference

For complete API documentation, visit:
- [OpenRouter Documentation](https://openrouter.ai/docs)
- [OpenRouter API Reference](https://openrouter.ai/docs/api-reference/overview)
- [Available Models](https://openrouter.ai/models)