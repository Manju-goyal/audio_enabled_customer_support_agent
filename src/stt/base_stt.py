"""
Base Speech-to-Text (STT) Interface

This module defines the abstract base class for Speech-to-Text implementations.
Students should implement the concrete STT class by inheriting from this base class.

Recommended implementation: Deepgram API (free tier available)
Alternative options: OpenAI Whisper, AssemblyAI, or any other STT service
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import asyncio
import wave
import io
import os

from openai import OpenAI


class BaseSTT(ABC):
    """
    Abstract base class for Speech-to-Text implementations.
    
    This class defines the interface that all STT implementations must follow.
    Students should inherit from this class and implement the abstract methods.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the STT service.
        
        Args:
            config: Configuration dictionary containing API keys, model settings, etc.
                   Example: {"api_key": "your_api_key", "model": "nova-2"}
        """
        self.config = config or {}
        self.is_initialized = False
    
    @abstractmethod
    async def initialize(self) -> None:
        """
        Initialize the STT service (setup API clients, load models, etc.).
        This method should be called before using the STT service.
        
        Raises:
            Exception: If initialization fails
        """
        pass
    
    @abstractmethod
    async def transcribe(self, audio_bytes: bytes, **kwargs) -> str:
        """
        Transcribe audio bytes to text.
        
        Args:
            audio_bytes: Raw audio data as bytes
            **kwargs: Additional parameters specific to the STT implementation
                     (e.g., language, model, formatting options)
        
        Returns:
            str: The transcribed text
            
        Raises:
            Exception: If transcription fails
        """
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        """
        Cleanup resources (close connections, free memory, etc.).
        This method should be called when the STT service is no longer needed.
        """
        pass
    
    def is_ready(self) -> bool:
        """
        Check if the STT service is ready to use.
        
        Returns:
            bool: True if ready, False otherwise
        """
        return self.is_initialized


class STTService(BaseSTT):
    """
    Generic STT implementation template.
    
    Students should complete this implementation using their chosen STT service or pretrained model.
    
    API-based options:
    - Deepgram API (free tier, high accuracy): pip install deepgram-sdk
    - AssemblyAI (API-based): pip install assemblyai
    - Azure Speech Services: pip install azure-cognitiveservices-speech
    - Google Cloud Speech: pip install google-cloud-speech
    
    Pretrained model options (local inference):
    - OpenAI Whisper: pip install openai-whisper (various sizes: tiny, base, small, medium, large)
    - Wav2Vec2 models: pip install transformers torch (Facebook's pretrained models)
    - SpeechRecognition + offline engines: pip install SpeechRecognition pocketsphinx
    - Vosk models: pip install vosk (lightweight, supports many languages)
    - Coqui STT: pip install coqui-stt (open-source, pretrained models available)
    
    Input: audio_bytes (bytes) - Raw audio data
    Output: transcribed_text (str) - The text transcription
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.client = None
        self.provider = self.config.get("provider", "fallback")
        # TODO: Initialize your chosen STT client/model
        # API-based examples:
        # - For Deepgram: from deepgram import DeepgramClient
        # - For AssemblyAI: import assemblyai
        # Pretrained model examples:
        # - For Whisper: import whisper
        # - For Transformers: from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        # - For Vosk: import vosk
    
    async def initialize(self) -> None:
        self.provider = self.config.get("provider", "fallback")
        if self.provider == "openai":
            api_key = self.config.get("api_key") or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI speech-to-text.")
            self.client = OpenAI(api_key=api_key)
        elif self.provider == "fallback":
            self.client = None
        else:
            raise ValueError(f"Unsupported STT provider: {self.provider}")
        self.is_initialized = True
    
    async def transcribe(self, audio_bytes: bytes, **kwargs) -> str:
        """Transcribe browser-recorded or uploaded audio."""
        if not self.is_ready():
            raise RuntimeError("STT service not initialized")

        if not audio_bytes:
            raise ValueError("Audio bytes cannot be empty")

        min_audio_bytes = int(self.config.get("min_audio_bytes", 200))
        if len(audio_bytes) < min_audio_bytes:
            raise ValueError("Audio payload is too small for reliable transcription")

        # If caller explicitly provides text fallback, use it. This is useful in tests.
        fallback_text = kwargs.get("fallback_text")
        if isinstance(fallback_text, str) and fallback_text.strip():
            return fallback_text.strip()

        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
                frame_count = wav_file.getnframes()
                sample_rate = wav_file.getframerate()
                duration_sec = frame_count / float(sample_rate or 1)

            if duration_sec < 0.2:
                return "I could not clearly capture enough speech. Please try again."
        except (wave.Error, EOFError):
            pass

        if self.provider == "openai":
            filename = kwargs.get("filename", "audio.wav")
            content_type = kwargs.get("content_type", "audio/wav")
            result = await asyncio.to_thread(
                self.client.audio.transcriptions.create,
                model=self.config.get("model", "whisper-1"),
                file=(filename, audio_bytes, content_type),
            )
            if not result.text.strip():
                raise RuntimeError("Speech-to-text returned an empty transcript.")
            return result.text.strip()

        raise RuntimeError(
            "Speech-to-text is unavailable in fallback mode. Configure OPENAI_API_KEY "
            "to enable audio transcription."
        )
    
    async def cleanup(self) -> None:
        """
        TODO: Implement cleanup logic.
        
        Steps:
        1. Close any open connections
        2. Clear client instance
        3. Set is_initialized to False
        """
        if self.client is not None:
            self.client.close()
        self.client = None
        self.provider = "fallback"
        self.is_initialized = False