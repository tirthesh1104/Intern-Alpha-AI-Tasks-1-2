from flask import Flask, jsonify, render_template, request

from chatbot_engine import get_chatbot, preprocess_user_text

app = Flask(__name__)
chatbot = get_chatbot()

@app.route("/")
def index():
    return render_template("index.html")

@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    user_message = str(data.get("message", "")).strip()

    if not user_message:
        return jsonify({"error": "Please enter a message."}), 400

    cleaned = preprocess_user_text(user_message)
    response = chatbot.get_response(cleaned)

    return jsonify({
        "message": str(response),
        "processed_input": cleaned
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
