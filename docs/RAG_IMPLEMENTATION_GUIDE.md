# Retrieval-Augmented Generation

The customer-support agent retrieves relevant articles before generating an
answer. The 16 source articles are defined by
`CustomerSupportAgent._get_customer_support_documents()` in
`src/llm/agent.py`.

## Retrieval flow

1. Pipeline startup opens the persistent ChromaDB collection
   `customer_support_kb` under `data/chroma_db/`.
2. If the collection is empty, the built-in support articles are added with
   their title and category metadata.
3. Each question retrieves up to three relevant documents. If ChromaDB is
   unavailable, the agent uses its in-memory keyword retrieval over the same
   articles.
4. With `OPENAI_API_KEY` configured, the retrieved context and question are
   sent to the configured OpenAI chat model. The system prompt instructs the
   model to avoid inventing policies and to say when the retrieved context does
   not answer a question.
5. Without a key, the app labels the result as retrieval-only and displays the
   relevant knowledge-base information instead of claiming an LLM response.

The ChromaDB index is generated at runtime and is excluded from Git. The
customer-support articles are source data, so a fresh deployment can recreate
the index.

## Local verification

From the project directory:

```powershell
python -m pytest
python -m streamlit run streamlit_app.py
```

Ask questions about returns, shipping, warranties, tracking, or payment. To
verify generated answers, set `OPENAI_API_KEY` in the environment or local
Streamlit secrets. Automated tests use mocked API responses and do not require
a paid API request.
