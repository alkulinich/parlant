#!/usr/bin/env python3
"""
Example of using OpenRouter with Parlant.

This example demonstrates how to configure and use the OpenRouter service
to access various LLM models through a unified API.

Prerequisites:
1. Set OPENROUTER_API_KEY environment variable
2. Optionally set OPENAI_API_KEY for embedding support
3. Install parlant: pip install parlant

Usage:
    export OPENROUTER_API_KEY="your-openrouter-api-key"
    export OPENAI_API_KEY="your-openai-api-key"  # Optional, for embeddings
    python openrouter_example.py
"""

import asyncio
import os
from typing import Container
import parlant.sdk as p


def load_openrouter_service(container: Container) -> p.NLPService:
    """Load the OpenRouter service with dependency injection."""
    from parlant.adapters.nlp.openrouter_service import OpenRouterService
    
    return OpenRouterService(
        logger=container[p.Logger],
        default_model="openai/gpt-4o",  # You can change the default model
    )


@p.tool
async def get_weather(context: p.ToolContext, city: str) -> p.ToolResult:
    """Get weather information for a city."""
    # This is a mock implementation
    weather_data = {
        "New York": "Sunny, 72°F",
        "London": "Cloudy, 59°F",
        "Tokyo": "Clear, 68°F",
        "Paris": "Rainy, 55°F",
    }
    
    weather = weather_data.get(city, f"Weather data not available for {city}")
    return p.ToolResult(weather)


@p.tool
async def calculate(context: p.ToolContext, expression: str) -> p.ToolResult:
    """Evaluate a mathematical expression."""
    try:
        # Simple eval for demonstration - in production use a safe expression parser
        result = eval(expression, {"__builtins__": {}}, {})
        return p.ToolResult(f"The result of {expression} is {result}")
    except Exception as e:
        return p.ToolResult(f"Error calculating {expression}: {str(e)}")


async def main():
    """Main function demonstrating OpenRouter usage with Parlant."""
    
    # Check environment variables
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("Error: OPENROUTER_API_KEY environment variable is not set")
        print("Please set it with: export OPENROUTER_API_KEY='your-api-key'")
        print("Get your API key at: https://openrouter.ai/keys")
        return
    
    if not os.environ.get("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set - embeddings will not be available")
        print("(OpenRouter doesn't support embeddings, so we fall back to OpenAI)")
    
    print("Starting Parlant server with OpenRouter...")
    
    async with p.Server(
        nlp_service=load_openrouter_service,
        port=8800,
    ) as server:
        print("Creating AI agent...")
        
        # Create an agent
        agent = await server.create_agent(
            name="OpenRouterBot",
            description="A helpful assistant powered by OpenRouter API"
        )
        
        # Add behavioral guidelines
        await agent.create_guideline(
            condition="User asks about weather",
            action="Get the weather for the requested city and provide a friendly response",
            tools=[get_weather]
        )
        
        await agent.create_guideline(
            condition="User asks for a calculation",
            action="Calculate the mathematical expression and explain the result",
            tools=[calculate]
        )
        
        await agent.create_guideline(
            condition="User greets the agent",
            action="Respond warmly and mention that you're powered by OpenRouter with access to multiple AI models"
        )
        
        # Add glossary terms
        await agent.create_glossary_term(
            term="OpenRouter",
            definition="A unified API that provides access to multiple AI models from various providers"
        )
        
        await agent.create_glossary_term(
            term="Parlant",
            definition="An AI agent framework that ensures reliable rule-following behavior"
        )
        
        print("\n" + "="*60)
        print("🚀 OpenRouter-powered Parlant agent is ready!")
        print("="*60)
        print("\nAgent capabilities:")
        print("  - Weather information for major cities")
        print("  - Mathematical calculations")
        print("  - General conversation with behavioral guidelines")
        print("\nModels available through OpenRouter:")
        print("  - OpenAI: GPT-4o, GPT-4 Turbo, GPT-4o Mini")
        print("  - Anthropic: Claude 3.5 Sonnet, Claude 3 Opus, Claude 3 Haiku")
        print("  - Meta: Llama 3.1 405B, 70B, 8B")
        print("  - Google: Gemini 2.0 Flash, Gemini Pro 1.5")
        print("  - And many more...")
        print("\n📊 Test the agent at: http://localhost:8800")
        print("Press Ctrl+C to stop the server\n")
        
        # Keep the server running
        try:
            await asyncio.Event().wait()
        except KeyboardInterrupt:
            print("\nShutting down server...")


if __name__ == "__main__":
    asyncio.run(main())