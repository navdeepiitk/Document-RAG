# Document RAG

Ask a question about a PDF or text file and inspect the passages behind the answer. This Python app runs retrieval and generation locally, using Streamlit for the interface and Ollama for both models.

## Try it

Use Python 3.12 with SQLite serialization support and install [Ollama](https://ollama.com/download). Start Ollama, then run these commands from the project folder.

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Leave **Try the example handbook** checked, select **Index documents**, then **Ask**. Compare the answer to the passage shown below it.

| Question | Expected evidence in the fictional handbook |
| --- | --- |
| How long can I borrow a laptop? | 72 hours |
| When is an unused room reservation released? | After 15 minutes |
| What is the library's phone number? | No phone number is given. The model should abstain. |

To try your own files, uncheck the example, upload one or more text-based PDFs or UTF-8 files and index them. Changing the selected documents clears the current index.

## How retrieval works

1. Extract text page by page with pypdf. Keep the file name and page number on every passage.
2. Split each page into 180-word windows with 35 words of overlap. This keeps short passages near a boundary in context.
3. Embed passages with the Nomic document prefix and store normalized float32 vectors alongside text in a session-local SQLite database.
4. Embed the question with the query prefix. A NumPy function inside SQLite scores every passage by cosine similarity. Retrieve the best four.
5. Send those numbered passages to Llama 3.2 and display the answer with inspectable source excerpts. If citations are absent or out of range, show a fallback.

## Testing and limitations

Run `python -m unittest -v` for offline tests. They use fixed vectors and mocked model replies to check chunking, ranking, serialization, input handling and citation bounds. The sample questions above are manual checks for real models.

- This is an exact scan for small collections, limited to 500 passages. No persistent vector service or API key is needed.
- Scanned PDFs need OCR first. Some PDF layouts can produce reading-order errors.
- A valid citation number does not prove that the cited text supports the answer. Check the excerpts. Cosine similarity measures proximity, not factual correctness.
- Use trusted files in a local session. Uploaded files and the index are kept in session memory. The app sends text to Ollama on the same machine at port 11434.
