# ModeloSentimientos — Spanish Sentiment Analysis

Sentiment analysis system for Spanish text, with focus on Latin American / Colombian Spanish. Classifies input as **positive**, **negative**, or **neutral** using the **RoBERTuito** transformer.

## Stack

- **Model:** [RoBERTuito](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis) — transformer pre-trained on Spanish tweets
- **UI:** Streamlit
- **API:** Python REST
- **Notebooks:** Jupyter
- **Deployment:** Docker, Docker Compose

## Getting started

```bash
cp .env.example .env
docker-compose up -d
```

> Full documentation in Spanish: [README-es.md](README-es.md)