from flask import Flask, request, jsonify
from logic.questionnaire import QUESTIONS
from logic.scoring import get_recommendations
from database.load_movies import load_movies_to_chroma

app = Flask(__name__)

@app.route("/questions", methods=["GET"])
def get_questions():
    return jsonify({"questions": QUESTIONS})

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.json
    answers = data.get("answers")

    if not answers or len(answers) != len(QUESTIONS):
        return jsonify({"error": "Invalid or incomplete answers"}), 400

    movies = get_recommendations(answers)
    return jsonify({"recommendations": movies})

@app.route("/init", methods=["GET"])
def initialize():
    load_movies_to_chroma()
    return "Movie dataset embedded and stored in ChromaDB."

if __name__ == "__main__":
    app.run(debug=True)
