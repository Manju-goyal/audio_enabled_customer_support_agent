# Demo Video Script

## Architecture overview

Show the project tree and explain:

> The Streamlit app is the deployed web interface. It calls the pipeline in the
> same process, so it does not depend on a second local API server. Voice input
> comes from the browser microphone or an uploaded recording. The pipeline
> transcribes the audio, retrieves relevant customer-support articles from
> ChromaDB, asks OpenAI to generate a grounded answer, and synthesizes the
> answer as speech.

Point out `streamlit_app.py`, `src/pipeline.py`, `src/stt/base_stt.py`,
`src/llm/agent.py`, `src/tts/base_tts.py`, and `requirements.txt`.

## Live app demonstration

1. Start the app with `python -m streamlit run streamlit_app.py`.
2. Ask **"What is your return policy?"** in Text chat. Show the response and
   generated audio.
3. In Voice chat, grant microphone access or upload a short recording asking
   **"How can I track my order?"**.
4. Show the transcript, grounded answer, and audio playback.
5. Show the Health tab and explain whether OpenAI is configured.

The full STT, generated-answer, and TTS demonstration requires a valid
`OPENAI_API_KEY` supplied through local environment variables or Streamlit
secrets. Without a key, the app offers clearly labeled retrieval-only responses;
do not describe that mode as speech transcription or generated speech.

## Deployment explanation

Show the GitHub repository and Streamlit Community Cloud settings:

- Repository root contains `streamlit_app.py` and `requirements.txt`.
- Main file path is `streamlit_app.py`.
- `OPENAI_API_KEY` is entered in Streamlit Cloud's Secrets settings, not in Git.
- Streamlit Cloud runs the Streamlit app only. The optional FastAPI backend is a
  separate service and is not launched by the Streamlit deployment.
