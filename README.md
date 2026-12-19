# Audio Enabled Customer Support Agent

A Streamlit customer-support app with browser voice input, OpenAI speech-to-text,
ChromaDB retrieval over 16 support documents, OpenAI-generated answers, and
OpenAI text-to-speech.

## Architecture

```text
Browser (Streamlit)
  ├─ text question ───────────────────────────┐
  └─ microphone / uploaded audio → STT ──────┤
                                              ↓
                                  ChromaDB knowledge retrieval
                                              ↓
                                  OpenAI answer generation
                                              ↓
                                  OpenAI speech synthesis
                                              ↓
                                     Browser audio player
```

`streamlit_app.py` calls `src.pipeline` directly. Streamlit Community Cloud runs
this Streamlit entry point only; it does not start the separate FastAPI backend.
`src/api/server.py` remains available when the REST API is needed locally or on
a separately deployed API host.

## Important files

- `streamlit_app.py` — Streamlit Community Cloud entry point and browser UI.
- `src/pipeline.py` — Coordinates speech-to-text, the RAG/LLM agent, and speech
  synthesis.
- `src/stt/base_stt.py` — OpenAI transcription and explicit unconfigured mode.
- `src/llm/agent.py` — ChromaDB knowledge-base retrieval and grounded OpenAI
  answers. The 16 support articles are defined here and loaded automatically.
- `src/tts/base_tts.py` — OpenAI WAV speech generation and local fallback.
- `src/api/server.py` — Optional FastAPI service; run it separately.
- `requirements.txt` — Runtime and test dependencies.
- `.gitignore` — Excludes local environments, API credentials, and generated
  ChromaDB files.

## API key and local setup

The full voice and generative-answer features require an OpenAI API key. The app
also offers clearly labeled retrieval-only answers without a key; it does not
pretend that this mode transcribes speech or generates speech.

From this directory, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env` (or in the current terminal):

```powershell
$env:OPENAI_API_KEY = "your-openai-api-key"
```

Start the app:

```powershell
python -m streamlit run streamlit_app.py
```

Streamlit prints the local URL, normally `http://localhost:8501`. Recording uses
the browser's microphone permission; if access is denied, use the audio upload
control. Supported audio uploads are limited to 25 MB.

Optional FastAPI server (a separate process):

```powershell
python -m uvicorn src.api.server:app --reload
```

Its documentation is at `http://localhost:8000/docs`. It uses
`OPENAI_API_KEY` from the process environment; do not point the deployed
Streamlit app at `localhost` or expect Streamlit Community Cloud to host this
API process.

## Tests and local checks

```powershell
python -m compileall -q src streamlit_app.py tests
python -m pytest
```

Automated tests do not make paid OpenAI requests. To verify actual transcription,
LLM, and TTS services end-to-end, configure a valid key and test the app with a
microphone recording or audio file.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository for this project. The repository root should
   contain `streamlit_app.py`, `requirements.txt`, `src/`, and `data/`.
2. Before pushing, check that `.env`, `.streamlit/secrets.toml`, `.venv/`, and
   `data/chroma_db/` are not staged. The knowledge-base articles are in source
   code and ChromaDB creates its local index when the app starts.
3. Push the project to GitHub. From the project directory, if it is not already
   a Git repository:

   ```powershell
   git init
   git add .
   git status
   git commit -m "Prepare audio support agent for Streamlit Cloud"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   git push -u origin main
   ```

   Review `git status` before committing and confirm no secrets or virtual
   environment files are included.
4. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with
   GitHub and select **Create app**.
5. Select the repository and branch, set **Main file path** to
   `streamlit_app.py`, then open **Advanced settings**.
6. Add this to the **Secrets** field, replacing the placeholder with your own
   key:

   ```toml
   OPENAI_API_KEY = "your-openai-api-key"
   ```

7. Deploy. Wait for the app to finish building, then test text chat, browser
   microphone permission, audio upload, transcription, the knowledge-base
   response, and audio playback.
8. Copy the public `https://....streamlit.app` URL shown by Streamlit Cloud and
   add it to your internship application.

Deployment is complete only after Streamlit Cloud reports the app is running and
you have tested it in the public browser. The ChromaDB index is generated at
startup; the support knowledge itself is included in the repository.
