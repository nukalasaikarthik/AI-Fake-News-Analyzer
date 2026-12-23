# AI Fake News Analyzer

Checks news claims against live web evidence using NLP, RAG and an LLM.

**Live demo:** https://ai-fake-news-analyzer-c9qrt68i6snxdju4hjextv.streamlit.app

**Short Demo Video**:https://www.loom.com/share/90561838029148fdbc720752d50338c3)
## How it works
1. Gemini extracts checkable claims from text, a URL or a PDF/DOCX/TXT file.
2. Evidence is collected from DuckDuckGo and the Google Fact Check API.
3. Sentence-transformer embeddings (all-MiniLM-L6-v2) rank the passages.
4. Gemini labels each passage as supports, refutes or neutral.
5. A weighted score (fact-checkers and trusted sources count more) gives the verdict.

A separate TF-IDF + Logistic Regression model shows a writing-style signal.

## Run locally
    pip install -r requirements.txt
    cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your keys
    python -m streamlit run app.py

## Retrain the model
Put Fake.csv and True.csv in this folder, then:

    pip install -r requirements-train.txt
    python train_model.py

## Limitations
- Results are estimates, not proof.
- The style model has source bias: "reuters" is its strongest "real" feature, so test
  accuracy on this dataset overstates real-world accuracy.
