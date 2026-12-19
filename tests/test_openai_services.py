from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.llm.agent import CustomerSupportAgent
from src.pipeline import AudioSupportPipeline, PipelineConfig
from src.stt.base_stt import STTService
from src.tts.base_tts import TTSService


@pytest.mark.asyncio
async def test_openai_stt_transcribes_audio(monkeypatch):
    client = Mock()
    client.audio.transcriptions.create.return_value = SimpleNamespace(text="Track my order")
    monkeypatch.setattr("src.stt.base_stt.OpenAI", lambda api_key: client)

    service = STTService(
        {"provider": "openai", "api_key": "test-key", "model": "whisper-1"}
    )
    await service.initialize()
    transcript = await service.transcribe(
        b"x" * 300,
        filename="question.wav",
        content_type="audio/wav",
    )

    assert transcript == "Track my order"
    client.audio.transcriptions.create.assert_called_once_with(
        model="whisper-1",
        file=("question.wav", b"x" * 300, "audio/wav"),
    )
    await service.cleanup()


@pytest.mark.asyncio
async def test_openai_stt_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    service = STTService({"provider": "openai"})

    with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
        await service.initialize()


@pytest.mark.asyncio
async def test_fallback_stt_reports_unavailable_transcription():
    service = STTService({"provider": "fallback"})
    await service.initialize()

    with pytest.raises(RuntimeError, match="Speech-to-text is unavailable"):
        await service.transcribe(b"x" * 300)


@pytest.mark.asyncio
async def test_openai_tts_returns_wav_audio(monkeypatch):
    client = Mock()
    client.audio.speech.create.return_value = SimpleNamespace(content=b"RIFF-audio")
    monkeypatch.setattr("src.tts.base_tts.OpenAI", lambda api_key: client)

    service = TTSService(
        {
            "provider": "openai",
            "api_key": "test-key",
            "model": "tts-1",
            "voice_id": "alloy",
        }
    )
    await service.initialize()
    audio = await service.synthesize("Your order is on its way.")

    assert audio == b"RIFF-audio"
    client.audio.speech.create.assert_called_once_with(
        model="tts-1",
        voice="alloy",
        input="Your order is on its way.",
        response_format="wav",
    )
    await service.cleanup()


@pytest.mark.asyncio
async def test_fallback_tts_reports_unavailable_on_non_windows(monkeypatch):
    monkeypatch.setattr("src.tts.base_tts.platform.system", lambda: "Linux")
    service = TTSService({"provider": "fallback"})
    await service.initialize()

    with pytest.raises(RuntimeError, match="Text-to-speech is unavailable"):
        await service.synthesize("An answer")


@pytest.mark.asyncio
async def test_llm_answer_includes_retrieved_context_and_chat_history(monkeypatch):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="You have 30 days."))]
    )
    monkeypatch.setattr("src.llm.agent.OpenAI", lambda api_key: client)

    agent = CustomerSupportAgent(
        {"api_key": "test-key", "model": "gpt-4o-mini"}
    )
    monkeypatch.setattr(
        agent, "_setup_knowledge_base", lambda: _mock_knowledge_base(agent)
    )
    await agent.initialize()
    answer = await agent.process_query(
        "What is your return policy?",
        history=[{"role": "user", "content": "I bought a product."}],
    )

    assert answer == "You have 30 days."
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert any("I bought a product." in message["content"] for message in messages)
    assert any("30-day return policy" in message["content"] for message in messages)
    await agent.cleanup()


@pytest.mark.asyncio
async def test_llm_without_key_returns_retrieved_documents(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    agent = CustomerSupportAgent({})
    monkeypatch.setattr(
        agent, "_setup_knowledge_base", lambda: _mock_knowledge_base(agent)
    )
    await agent.initialize()

    answer = await agent.process_query("What is your return policy?")

    assert "LLM is not configured" in answer
    assert "30-day return policy" in answer
    await agent.cleanup()


async def _mock_knowledge_base(agent):
    agent.knowledge_base = [
        {
            "title": "Return Policy",
            "category": "returns",
            "content": "We offer a 30-day return policy.",
        }
    ]


@pytest.mark.asyncio
async def test_audio_pipeline_returns_transcript_answer_and_audio():
    pipeline = AudioSupportPipeline(PipelineConfig({}, {}, {}))
    pipeline.is_initialized = True
    pipeline.stt = SimpleNamespace(
        transcribe=Mock(return_value=_async_result("Where is my order?"))
    )
    pipeline.llm_agent = SimpleNamespace(
        process_query=Mock(return_value=_async_result("Your order is on its way."))
    )
    pipeline.tts = SimpleNamespace(
        synthesize=Mock(return_value=_async_result(b"RIFF-audio"))
    )

    result = await pipeline.process_audio_with_details(b"audio")

    assert result == (
        "Where is my order?",
        "Your order is on its way.",
        b"RIFF-audio",
    )


async def _async_result(value):
    return value
