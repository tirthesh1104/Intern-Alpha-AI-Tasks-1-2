from pathlib import Path

from chatbot_engine import BASE_DIR, DB_PATH, create_bot, train_bot

if __name__ == "__main__":
    bot = create_bot()
    print("Training chatbot from data/conversations.json ...")
    train_bot(bot)

    marker = DB_PATH.with_suffix(".trained")
    marker.write_text("trained", encoding="utf-8")

    print("Training completed.")
    print("You can now run: python app.py")
