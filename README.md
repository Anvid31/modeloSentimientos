# ModeloSentimientos — Spanish Sentiment Analysis

Sentiment analysis system for Spanish text, with focus on Latin American / Colombian Spanish. Classifies input as **positive**, **negative**, or **neutral** using the **RoBERTuito** transformer.

## Stack

- **Model:** [RoBERTuito](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis) — transformer pre-trained on Spanish tweets
- **UI:** Streamlit
- **API:** FastAPI
- **Notebooks:** Jupyter
- **Deployment:** Docker, Docker Compose

## Getting started

```bash
git clone https://github.com/Anvid31/modeloSentimientos.git && cd modeloSentimientos
cp .env.example .env
docker compose up --build
```

- Dashboard: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Qué chimba de día"}'
```

## Tests

131 tests with a mocked model, so they need no GPU or model download.

```bash
pytest
```

## Scope

Inference and evaluation only. The project uses RoBERTuito as published and does not fine-tune it.

> Full documentation in Spanish: [README-es.md](README-es.md)
