# TASK 2 — Create a Chatbot

## Objective
Create a simple Python chatbot using ChatterBot, with NLTK and spaCy for NLP processing, training data support, and a web interface.

## Technologies
- Python
- ChatterBot
- NLTK
- spaCy
- Flask
- HTML
- CSS
- JavaScript
- SQLite

## Project files
- `app.py` — Flask web application.
- `chatbot_engine.py` — ChatterBot configuration, NLTK/spaCy processing and training.
- `train.py` — trains the bot.
- `download_cornell.py` — optional helper for the Cornell Movie-Dialogs Corpus.
- `data/conversations.json` — starter training conversations.
- `templates/index.html` — web UI.
- `static/style.css` — UI styling.
- `requirements.txt` — dependencies.
- `Procfile` — deployment command for a compatible cloud host.
- `runtime.txt` — Python runtime suggestion.

## Run locally

### 1. Create virtual environment
```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

### 2. Install packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Train the chatbot
```bash
python train.py
```

### 4. Start the web app
```bash
python app.py
```

Open:
```text
http://127.0.0.1:5000
```

## Cornell Movie-Dialogs Corpus
The internship task mentions Cornell's Movie-Dialogs Corpus. The optional `download_cornell.py` script points to the official Cornell corpus page and a commonly used archive URL.

Official information:
https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html

If the archive URL changes, download the corpus manually from the official Cornell page and convert useful conversations into `data/conversations.json`.

## Deployment
The assignment mentions Heroku. The included `Procfile` is compatible with platforms that support a standard Gunicorn web process. Note that Heroku's old free dyno offering is no longer available; use an available paid/academic option or another compatible cloud platform if your internship accepts it.

## Important
The SQLite database is created locally after training. It is not required in GitHub because `train.py` can rebuild it.
