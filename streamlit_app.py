"""Streamlit interface for the Audio Customer Support Agent."""

import asyncio
import os
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

from src.pipeline import AudioSupportPipeline, PipelineConfig


load_dotenv()
MAX_AUDIO_BYTES = 25 * 1024 * 1024


def get_openai_api_key() -> str:
    """Read the OpenAI key from Streamlit secrets or the process environment."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        return api_key

    try:
        return str(st.secrets.get("OPENAI_API_KEY", "")).strip()
    except (FileNotFoundError, KeyError):
        return ""


@st.cache_resource
def get_pipeline(api_key: str) -> AudioSupportPipeline:
    """Create one reusable pipeline per configured API key."""
    provider = "openai" if api_key else "fallback"
    pipeline = AudioSupportPipeline(
        PipelineConfig(
            stt_config={
                "provider": provider,
                "api_key": api_key,
                "model": "whisper-1",
            },
            llm_config={
                "api_key": api_key,
                "model": "gpt-4o-mini",
                "temperature": 0.3,
            },
            tts_config={
                "provider": provider,
                "api_key": api_key,
                "model": "tts-1",
                "voice_id": "alloy",
            },
        )
    )
    asyncio.run(pipeline.initialize())
    return pipeline


def run_async(awaitable: Any) -> Any:
    """Run an async pipeline operation from Streamlit's synchronous callbacks."""
    return asyncio.run(awaitable)


def model_history(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Return only the text turns supported by the LLM conversation context."""
    return [
        {"role": item["role"], "content": item["content"]}
        for item in messages[-10:]
        if item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
    ]


def render_history(messages: List[Dict[str, Any]]) -> None:
    for item in messages:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item.get("audio"):
                st.audio(item["audio"], format="audio/wav")


def main() -> None:
    st.set_page_config(
        page_title="Audio Customer Support Agent",
        page_icon="🎧",
        layout="wide",
    )
    st.title("Audio Customer Support Agent")
    st.caption("Speech-to-text, knowledge-base retrieval, LLM responses, and speech output")

    api_key = get_openai_api_key()
    if api_key:
        st.success("OpenAI services are configured.")
    else:
        st.warning(
            "OPENAI_API_KEY is not configured. Knowledge-base retrieval is available, "
            "but generated answers and voice features require an OpenAI API key."
        )
        with st.expander("Set up your OpenAI API key"):
            st.markdown(
                "For **local use**, set the key in PowerShell, then restart Streamlit:"
            )
            st.code(
                '$env:OPENAI_API_KEY = "your-openai-api-key"\n'
                "python -m streamlit run streamlit_app.py",
                language="powershell",
            )
            st.markdown(
                "For **Streamlit Community Cloud**, open your app's "
                "**Settings → Secrets**, add the TOML entry below, save, and "
                "reboot the app:"
            )
            st.code(
                'OPENAI_API_KEY = "your-openai-api-key"',
                language="toml",
            )
            st.caption(
                "Do not paste your key into chat or commit it to GitHub. "
                "Never commit a real .env or secrets.toml file."
            )

    try:
        pipeline = get_pipeline(api_key)
    except Exception as exc:
        st.error(f"The support pipeline could not start: {exc}")
        st.info("Check the configured API key and the application logs, then retry.")
        return

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    text_tab, audio_tab, health_tab, help_tab = st.tabs(
        ["Text chat", "Voice chat", "Health", "How to use"]
    )

    with text_tab:
        st.subheader("Ask the customer support agent")
        render_history(st.session_state.chat_history)

        with st.form("text_chat_form", clear_on_submit=True):
            question = st.text_input(
                "Your question",
                placeholder="Ask about returns, shipping, warranties, or orders",
            )
            submitted = st.form_submit_button("Send", type="primary")

        if submitted:
            if not question.strip():
                st.warning("Enter a question before sending.")
            else:
                history = model_history(st.session_state.chat_history)
                try:
                    with st.spinner("Searching the knowledge base and preparing a response..."):
                        if api_key:
                            answer, audio = run_async(
                                pipeline.process_text(question, history=history)
                            )
                        else:
                            answer = run_async(
                                pipeline.llm_agent.process_query(
                                    question,
                                    history=history,
                                )
                            )
                            audio = None

                    st.session_state.chat_history.extend(
                        [
                            {"role": "user", "content": question},
                            {
                                "role": "assistant",
                                "content": answer,
                                "audio": audio,
                            },
                        ]
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not process the question: {exc}")

        if st.button("Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()

    with audio_tab:
        st.subheader("Speak or upload an audio question")
        st.info(
            "Allow microphone access in your browser when prompted. If recording is "
            "unavailable or permission is denied, upload an audio file instead."
        )
        recorded_audio = st.audio_input("Record a voice message")
        uploaded_audio = st.file_uploader(
            "Or choose an audio file",
            type=["wav", "mp3", "m4a", "mp4", "mpeg", "mpga", "webm"],
        )
        audio_source = (
            uploaded_audio if uploaded_audio is not None else recorded_audio
        )

        if audio_source is not None:
            audio_bytes = audio_source.getvalue()
            st.audio(audio_bytes)

            if st.button(
                "Process voice message",
                type="primary",
                disabled=not api_key,
            ):
                if not audio_bytes:
                    st.error("The selected recording is empty. Record or upload it again.")
                elif len(audio_bytes) > MAX_AUDIO_BYTES:
                    st.error("Audio files must be 25 MB or smaller.")
                else:
                    filename = getattr(audio_source, "name", "recording.wav")
                    content_type = getattr(audio_source, "type", None) or "audio/wav"
                    try:
                        with st.spinner("Transcribing, retrieving, and generating speech..."):
                            transcript, answer, response_audio = run_async(
                                pipeline.process_audio_with_details(
                                    audio_bytes,
                                    filename=filename,
                                    content_type=content_type,
                                    history=model_history(st.session_state.chat_history),
                                )
                            )

                        st.markdown(f"**You said:** {transcript}")
                        st.markdown(f"**Agent:** {answer}")
                        st.audio(response_audio, format="audio/wav")
                        st.download_button(
                            "Download spoken response",
                            data=response_audio,
                            file_name="support_response.wav",
                            mime="audio/wav",
                        )
                        st.session_state.chat_history.extend(
                            [
                                {"role": "user", "content": transcript},
                                {
                                    "role": "assistant",
                                    "content": answer,
                                    "audio": response_audio,
                                },
                            ]
                        )
                    except Exception as exc:
                        st.error(f"Could not process the audio: {exc}")
            if not api_key:
                st.info(
                    "Add OPENAI_API_KEY using the setup instructions above to enable "
                    "transcription and spoken responses."
                )

    with health_tab:
        st.subheader("Pipeline status")
        try:
            health = run_async(pipeline.health_check())
            st.write(
                {
                    **health,
                    "openai_api_key_configured": bool(api_key),
                }
            )
            if not api_key:
                st.caption(
                    "Retrieval-only mode is active. Configure a key to enable "
                    "transcription, generated answers, and spoken responses."
                )
        except Exception as exc:
            st.error(f"Health check failed: {exc}")

    with help_tab:
        st.subheader("Run locally")
        st.code(
            "python -m pip install -r requirements.txt\n"
            "$env:OPENAI_API_KEY = 'your-key'\n"
            "python -m streamlit run streamlit_app.py",
            language="powershell",
        )
        st.markdown(
            "The Streamlit app calls the pipeline directly. The FastAPI server is "
            "optional and runs as a separate process; Streamlit Community Cloud "
            "deploys only this Streamlit entry point."
        )


if __name__ == "__main__":
    main()
