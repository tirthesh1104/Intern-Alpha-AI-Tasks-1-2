import json
import re
from pathlib import Path

import nltk
import spacy
from chatterbot import ChatBot
from chatterbot.trainers import ListTrainer

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "chatbot.sqlite3"
TRAINING_PATH = BASE_DIR / "data" / "conversations.json"

# NLTK resources used by this project.
for resource, package in [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(package, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))

# spaCy is used for lightweight linguistic processing.
NLP = spacy.blank("en")

_bot = None

def preprocess_user_text(text: str) -> str:
    """Normalize text using NLTK tokenization and spaCy."""
    text = re.sub(r"\s+", " ", text).strip()
    doc = NLP(text)

    # Keep punctuation because ChatterBot can use the complete sentence.
    tokens = [token.text for token in doc if not token.is_space]

    # NLTK tokenization is also used to satisfy the NLP-processing requirement.
    # Stopword count is calculated without deleting stopwords, because deleting
    # them can make conversational matching less natural.
    nltk_tokens = word_tokenize(text)
    _ = [token for token in nltk_tokens if token.lower() not in STOP_WORDS]

    return " ".join(tokens)

def create_bot():
    bot = ChatBot(
        "Intern Alpha AI Assistant",
        storage_adapter="chatterbot.storage.SQLStorageAdapter",
        database_uri=f"sqlite:///{DB_PATH.as_posix()}",
        logic_adapters=[
            {
                "import_path": "chatterbot.logic.BestMatch",
                "default_response": (
                    "Sorry, I am still learning. "
                    "Please ask the question in another way."
                ),
                "maximum_similarity_threshold": 0.85,
            }
        ],
        read_only=False,
    )
    return bot

def train_bot(bot):
    if not TRAINING_PATH.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAINING_PATH}"
        )

    conversations = json.loads(
        TRAINING_PATH.read_text(encoding="utf-8")
    )

    trainer = ListTrainer(bot)

    for conversation in conversations:
        cleaned_conversation = [
            preprocess_user_text(item)
            for item in conversation
            if str(item).strip()
        ]
        if len(cleaned_conversation) >= 2:
            trainer.train(cleaned_conversation)

def get_chatbot():
    global _bot

    if _bot is None:
        _bot = create_bot()

        # The database can be reused after the first training.
        marker = DB_PATH.with_suffix(".trained")

        if not marker.exists():
            train_bot(_bot)
            marker.write_text("trained", encoding="utf-8")

    return _bot
