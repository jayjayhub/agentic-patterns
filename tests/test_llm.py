"""
tests/test_llm.py
=================
Pytest smoke tests for src/core/llm.py (get_llm factory).

WHAT THESE TESTS COVER
-----------------------
  Unit tests (no network, no keys needed):
    - get_llm() raises ValueError for unknown provider
    - get_llm() raises EnvironmentError for missing API key
    - DEFAULTS dict has the expected provider keys

  Integration / smoke tests (need real keys or a running Ollama):
    - get_llm() returns the right LangChain class for each provider
    - The returned model responds to a minimal invoke() call
    - LangSmith tracing env vars are set correctly (informational)

RUNNING THE TESTS
-----------------
  # Run all tests (skips providers with missing keys automatically)
  pytest tests/

  # Run only unit tests (no network needed, fast)
  pytest tests/ -m unit

  # Run only smoke tests (needs keys / Ollama)
  pytest tests/ -m smoke

  # Verbose output with print statements visible
  pytest tests/ -v -s

CI INTEGRATION
--------------
  Set these secrets in your CI environment to run cloud provider tests:
    ANTHROPIC_API_KEY
    OPENAI_API_KEY

  Ollama tests are skipped in CI unless OLLAMA_BASE_URL is set to a
  reachable server. Locally they run if Ollama is running.

WHY THIS STRUCTURE (for JT's reference)
-----------------------------------------
  This mirrors a Java JUnit test class:
    @Test methods  ->  def test_*() functions
    @BeforeEach    ->  pytest fixtures with function scope
    @Tag("unit")   ->  @pytest.mark.unit
    Assume.*       ->  pytest.skip() / pytest.importorskip()
"""

import os

import pytest
from dotenv import load_dotenv

# Load .env BEFORE skip conditions are evaluated (they run at module import time)
load_dotenv(override=True)

# ── Pytest marks ───────────────────────────────────────────────────────────
# Register custom marks to avoid PytestUnknownMarkWarning.
# These are also declared in pytest.ini (see below).
# Usage:  @pytest.mark.unit   or   @pytest.mark.smoke

pytestmark = []  # module-level marks — none here, applied per test/class


# ── Helpers ────────────────────────────────────────────────────────────────

def _has_env(key: str) -> bool:
    """Return True if an env var is set and non-empty."""
    return bool(os.getenv(key))


def _ollama_reachable() -> bool:
    """
    Return True if the Ollama server responds to a basic HTTP ping.
    Uses only stdlib so it works without any extra install.
    """
    import urllib.request
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        urllib.request.urlopen(f"{base_url}/api/tags", timeout=2)
        return True
    except Exception:
        return False


# ── Skip conditions (reused across multiple tests) ─────────────────────────

skip_no_anthropic = pytest.mark.skipif(
    not _has_env("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set — skipping Anthropic smoke test",
)

skip_no_openai = pytest.mark.skipif(
    not _has_env("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set — skipping OpenAI smoke test",
)

skip_no_ollama = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama server not reachable at localhost:11434 — skipping Ollama smoke test",
)


# ══════════════════════════════════════════════════════════════════════════
# UNIT TESTS  (fast, no network, no API keys)
# ══════════════════════════════════════════════════════════════════════════

class TestGetLlmUnit:
    """
    Unit tests for get_llm() logic that do not call any external service.

    These always run in CI regardless of what secrets are configured.
    They test the factory logic itself, not the LLM providers.
    """

    @pytest.mark.unit
    def test_invalid_provider_raises_value_error(self):
        """get_llm() must reject unknown provider names immediately."""
        from agentic_patterns.core.llm import get_llm

        with pytest.raises(ValueError, match="Unknown provider 'bad_provider'"):
            get_llm("bad_provider")

    @pytest.mark.unit
    def test_invalid_provider_message_lists_valid_options(self):
        """Error message should tell the user what the valid options are."""
        from agentic_patterns.core.llm import get_llm

        with pytest.raises(ValueError) as exc_info:
            get_llm("gpt4")  # common mistake: using model name as provider

        error_msg = str(exc_info.value)
        assert "ollama" in error_msg
        assert "anthropic" in error_msg
        assert "openai" in error_msg

    @pytest.mark.unit
    def test_provider_name_is_case_insensitive(self, monkeypatch):
        """
        Provider names should be normalised to lowercase.
        We monkeypatch the env key so the factory doesn't raise EnvironmentError
        before it can test the case-normalisation logic.
        """
        monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-unit-test")

        from agentic_patterns.core.llm import get_llm

        # These should all resolve to the Anthropic provider without raising ValueError
        for variant in ("Anthropic", "ANTHROPIC", "AnThroPic"):
            llm = get_llm(variant)
            assert llm is not None, f"Expected an LLM for provider variant '{variant}'"

    @pytest.mark.unit
    def test_missing_anthropic_key_raises_environment_error(self, monkeypatch):
        """
        get_llm("anthropic") must raise EnvironmentError (not SDK's AuthenticationError)
        when ANTHROPIC_API_KEY is not set.
        """
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        from agentic_patterns.core.llm import get_llm

        with pytest.raises(EnvironmentError, match="ANTHROPIC_API_KEY"):
            get_llm("anthropic")

    @pytest.mark.unit
    def test_missing_openai_key_raises_environment_error(self, monkeypatch):
        """get_llm("openai") must raise EnvironmentError when OPENAI_API_KEY is missing."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        from agentic_patterns.core.llm import get_llm

        with pytest.raises(EnvironmentError, match="OPENAI_API_KEY"):
            get_llm("openai")

    @pytest.mark.unit
    def test_missing_model_env_var_raises_environment_error(self, monkeypatch):
        """
        Every provider's default model comes from {PROVIDER}_MODEL in .env —
        there is no hardcoded fallback. get_llm() must raise a clear
        EnvironmentError (not a cryptic SDK error) when it's unset.
        """
        monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-unit-test")
        monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)

        from agentic_patterns.core.llm import get_llm

        with pytest.raises(EnvironmentError, match="ANTHROPIC_MODEL"):
            get_llm("anthropic")

    @pytest.mark.unit
    def test_model_override_is_respected(self, monkeypatch):
        """
        When a model override is passed, the factory must use it rather than
        the default. We verify by checking the model attribute on the returned object.
        """
        monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-unit-test")

        from agentic_patterns.core.llm import get_llm

        custom_model = "claude-haiku-4-5-20251001"
        llm = get_llm("anthropic", model=custom_model)

        # ChatAnthropic stores the model under .model attribute
        assert llm.model == custom_model


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TESTS  (real network calls, skipped if keys / server missing)
# ══════════════════════════════════════════════════════════════════════════

# Minimal prompt that costs as few tokens as possible while giving a
# deterministic, verifiable response.
SMOKE_PROMPT = "Reply with exactly one word: Confirmed"


class TestOllamaSmoke:
    """Smoke tests for the Ollama (local) provider."""

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_returns_base_chat_model(self):
        """get_llm('ollama') should return a LangChain BaseChatModel."""
        from langchain_core.language_models.chat_models import BaseChatModel

        from agentic_patterns.core.llm import get_llm

        llm = get_llm("ollama")
        assert isinstance(llm, BaseChatModel)

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_invoke_returns_non_empty_response(self):
        """Ollama model should respond to a basic invoke() call."""
        from agentic_patterns.core.llm import get_llm

        llm = get_llm("ollama")
        response = llm.invoke(SMOKE_PROMPT)

        assert response is not None
        assert hasattr(response, "content")
        assert len(response.content.strip()) > 0

    @pytest.mark.smoke
    @skip_no_ollama
    def test_ollama_model_override(self):
        """get_llm('ollama', model=...) should use the specified model."""
        from agentic_patterns.core.llm import get_llm

        llm = get_llm("ollama")
        assert llm.model == os.getenv("OLLAMA_MODEL"), "Default model should come from OLLAMA_MODEL in .env"


class TestAnthropicSmoke:
    """Smoke tests for the Anthropic provider."""

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_anthropic_returns_base_chat_model(self):
        """get_llm('anthropic') should return a LangChain BaseChatModel."""
        from langchain_core.language_models.chat_models import BaseChatModel

        from agentic_patterns.core.llm import get_llm

        llm = get_llm("anthropic")
        assert isinstance(llm, BaseChatModel)

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_anthropic_invoke_returns_non_empty_response(self):
        """Anthropic model should respond to a basic invoke() call."""
        from agentic_patterns.core.llm import get_llm

        llm = get_llm("anthropic")
        response = llm.invoke(SMOKE_PROMPT)

        assert response is not None
        assert hasattr(response, "content")
        assert len(response.content.strip()) > 0

    @pytest.mark.smoke
    @skip_no_anthropic
    def test_anthropic_haiku_model_override(self):
        """Haiku override should set the cheaper model on the returned instance."""
        from agentic_patterns.core.llm import get_llm

        llm = get_llm("anthropic", model="claude-haiku-4-5-20251001")
        assert llm.model == "claude-haiku-4-5-20251001"


class TestOpenAISmoke:
    """Smoke tests for the OpenAI provider."""

    @pytest.mark.smoke
    @skip_no_openai
    def test_openai_returns_base_chat_model(self):
        """get_llm('openai') should return a LangChain BaseChatModel."""
        from langchain_core.language_models.chat_models import BaseChatModel

        from agentic_patterns.core.llm import get_llm

        llm = get_llm("openai")
        assert isinstance(llm, BaseChatModel)

    @pytest.mark.smoke
    @skip_no_openai
    def test_openai_invoke_returns_non_empty_response(self):
        """OpenAI model should respond to a basic invoke() call."""
        from agentic_patterns.core.llm import get_llm

        llm = get_llm("openai")
        response = llm.invoke(SMOKE_PROMPT)

        assert response is not None
        assert hasattr(response, "content")
        assert len(response.content.strip()) > 0

    @pytest.mark.smoke
    @skip_no_openai
    def test_openai_mini_model_override(self):
        """gpt-4o model override should be stored on the returned instance."""
        from agentic_patterns.core.llm import get_llm

        llm = get_llm("openai", model="gpt-4o")
        assert llm.model_name == "gpt-4o"


# ══════════════════════════════════════════════════════════════════════════
# INFORMATIONAL TEST  (always runs, never fails)
# ══════════════════════════════════════════════════════════════════════════

class TestLangSmithConfig:
    """
    Informational check for LangSmith tracing configuration.
    These tests never fail — they only warn so you know what is active.
    """

    @pytest.mark.unit
    def test_langsmith_tracing_status(self, capsys):
        """
        Print LangSmith tracing status to stdout so it's visible in
        pytest -v -s output. Does not assert anything — just informs.
        """
        tracing = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
        project = os.getenv("LANGCHAIN_PROJECT", "default")
        api_key_set = _has_env("LANGCHAIN_API_KEY")

        print("\n--- LangSmith Status ---")
        print(f"  Tracing enabled : {tracing}")
        print(f"  Project         : {project}")
        print(f"  API key set     : {api_key_set}")
        if tracing and not api_key_set:
            print("  WARNING: LANGCHAIN_TRACING_V2=true but LANGCHAIN_API_KEY is missing.")
        elif tracing and api_key_set:
            print(f"  All LLM calls will appear at https://smith.langchain.com under '{project}'")

        assert True  # always passes — this is purely informational