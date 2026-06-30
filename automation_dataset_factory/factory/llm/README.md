# LLM

Language Model client abstraction layer for interacting with various LLM backends. Provides a unified interface for synthetic data generation, instruction paraphrasing, workflow completion, and model evaluation.

## Major Classes

- **LLMClient**: Abstract base class defining the LLM API (generate, generate_batch, get_model_info)
- **MockLLMClient**: Mock client for testing without actual LLM dependencies — returns template-based or configurable responses
- **LocalLLMClient**: Client for locally-hosted models (e.g., via llama.cpp, vLLM, Ollama) with OpenAI-compatible API
- **LLMConfig**: Configuration for model name, API endpoint, API key, temperature, max tokens, top_p, and rate limiting
- **RateLimiter**: Token and request-based rate limiter for API usage control

## Extension Points

- New LLM backends can be added by extending LLMClient
- Custom response processing can be implemented via LLMConfig response hooks

## Design Notes

- MockLLMClient enables deterministic testing and development without LLM costs
- LocalLLMClient supports the OpenAI-compatible API format for broad compatibility
- RateLimiter supports both token-based and request-based limiting with configurable windows
- All clients support retry and error handling for production reliability
