"""
src/core/llm.py
===============
Reusable LLM factory for the agentic-patterns project.

SINGLE FUNCTION TO REMEMBER: get_llm()
---------------------------------------
Every pattern in this project imports get_llm() from here.
You never touch provider SDK code in pattern files — only this module does.

SUPPORTED PROVIDERS
--------------------
  "ollama"     Local models via Ollama (default, free, private)
  "anthropic"  Anthropic Claude via API
  "openai"     OpenAI GPT via API

LANGSMITH TRACING
------------------
Tracing is automatic. If these env vars are set in your .env, every
LLM call made through any get_llm() instance appears in LangSmith:

  LANGCHAIN_TRACING_V2=true
  LANGCHAIN_API_KEY=<your langsmith key>
  LANGCHAIN_PROJECT=agentic-patterns

No extra code needed. LangChain hooks into the tracing system automatically
when those env vars are present.

USAGE EXAMPLES
--------------
  from agentic_patterns.core.llm import get_llm

  llm = get_llm()                                  # Ollama default
  llm = get_llm("ollama", model="llama3.1")
  llm = get_llm("anthropic")
  llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
  llm = get_llm("openai", model="gpt-4o-mini", temperature=0.7)

  response = llm.invoke("Hello!")
  print(response.content)
"""

import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv(override=True)


VALID_PROVIDERS = ["ollama", "anthropic", "openai"]


def get_llm(
    provider: str = "ollama",
    model: str | None = None,
    temperature: float = 0.0,
    **kwargs: Any,
) -> BaseChatModel:
    """
    Return a configured LangChain chat model for the given provider.

    This is the single entry point for LLM access across all patterns
    in this project. Swap providers by changing the first argument.

    Args:
        provider:    Which LLM backend to use. One of: "ollama", "anthropic",
                     "openai". Defaults to "ollama" (local-first mindset).
        model:       Model name override. If None, falls back to the
                     {PROVIDER}_MODEL env var (e.g. OPENAI_MODEL, set in
                     .env). Pass a string to override.
        temperature: Sampling temperature. 0.0 = deterministic (good for
                     agents). Use 0.3-0.7 for more creative tasks.
        **kwargs:    Forwarded directly to the provider constructor. Useful
                     for provider-specific options like max_tokens, base_url.

    Returns:
        A LangChain BaseChatModel. All providers return the same interface
        so callers never need to know which provider is active.

    Raises:
        ValueError:      If provider is not one of the supported values.
        EnvironmentError: If a required API key env var is missing.
        ImportError:     If the required integration package is not installed.
    """
    provider = provider.lower().strip()

    if provider not in VALID_PROVIDERS:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Valid options: {', '.join(VALID_PROVIDERS)}"
        )

    resolved_model = model or os.getenv(f"{provider.upper()}_MODEL")

    if resolved_model is None:
        raise EnvironmentError(
            f"No model specified for provider '{provider}'. "
            f"Set {provider.upper()}_MODEL in your .env file or pass model=... explicitly."
        )

    if provider == "ollama":
        return _make_ollama(resolved_model, temperature, **kwargs)
    elif provider == "anthropic":
        return _make_anthropic(resolved_model, temperature, **kwargs)
    elif provider == "openai":
        return _make_openai(resolved_model, temperature, **kwargs)

    raise ValueError(f"Unhandled provider: {provider}")  # unreachable, satisfies type checker


# ── Private builder functions ──────────────────────────────────────────────

def _make_ollama(model: str, temperature: float, **kwargs: Any) -> BaseChatModel:
    """
    Build a ChatOllama instance pointing at the local Ollama server.

    Ollama must be running locally. Install from https://ollama.com, then:
      ollama pull llama3.1

    Override base_url via kwargs if Ollama is on a non-default port:
      get_llm("ollama", base_url="http://192.168.1.10:11434")
    """
    try:
        from langchain_ollama import ChatOllama
    except ImportError as e:
        raise ImportError(
            "langchain-ollama is not installed. Run: pip install langchain-ollama"
        ) from e

    base_url = kwargs.pop("base_url", os.getenv("OLLAMA_BASE_URL", "http://aix.veritaq.net:11434"))

    return ChatOllama(
        model=model,
        temperature=temperature,
        base_url=base_url,
        **kwargs,
    )


def _make_anthropic(model: str, temperature: float, **kwargs: Any) -> BaseChatModel:
    """
    Build a ChatAnthropic instance.

    Requires ANTHROPIC_API_KEY in .env.

    Model options (mid-2025):
      claude-sonnet-4-6           balanced (default)
      claude-opus-4-6             most capable, highest cost
      claude-haiku-4-5-20251001   fastest, lowest cost
    """
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as e:
        raise ImportError(
            "langchain-anthropic is not installed. Run: pip install langchain-anthropic"
        ) from e

    _require_env_key("ANTHROPIC_API_KEY", "Anthropic")
    _require_env_key("ANTHROPIC_WORKSPACE_ID", "Anthropic Workspace ID")

    return ChatAnthropic(
        model_name=model,
        temperature=temperature,
        default_headers={
            "anthropic-workspace-id": os.getenv("ANTHROPIC_WORKSPACE_ID")
        },
        **kwargs,
    )


def _make_openai(model: str, temperature: float, **kwargs: Any) -> BaseChatModel:
    """
    Build a ChatOpenAI instance.

    Requires OPENAI_API_KEY in .env.

    Model options (mid-2025):
      gpt-4o-mini   fast, cheap (default)
      gpt-4o        best quality
      o3-mini       reasoning model
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        raise ImportError(
            "langchain-openai is not installed. Run: pip install langchain-openai"
        ) from e

    _require_env_key("OPENAI_API_KEY", "OpenAI")

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        **kwargs,
    )


def _require_env_key(key: str, provider_name: str) -> None:
    """
    Raise a clear EnvironmentError if a required API key env var is missing.

    Gives a friendlier message than the cryptic AuthenticationError the
    provider SDK would raise later.
    """
    if not os.getenv(key):
        raise EnvironmentError(
            f"{key} is not set. "
            f"Add it to your .env file to use the {provider_name} provider.\n"
            f"Example: {key}=your-key-here"
        )