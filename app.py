from flask import Flask, render_template, request
import csv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

def load_books():
    with open("book_log_multilingual_books.csv",
              "r", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def recommend_books(book_id):
    books = load_books()

    if len(books) < 2:
        return []

    # Combine genre and description
    features = [
        book["genre"] + " " + book["description"]
        for book in books
    ]

    # Convert text into numerical features
    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(features)

    # Calculate similarity
    similarity = cosine_similarity(matrix)

    # Find selected book
    index = next(
        (i for i, b in enumerate(books)
         if b["book_id"] == book_id),
        None
    )

    if index is None:
        return []

    scores = list(enumerate(similarity[index]))

    # Sort similar books
    scores = sorted(
        scores, key=lambda x: x[1], reverse=True
    )

    # Return top 5 similar books
    recommendations = []

    for i, score in scores[1:6]:
        book = books[i].copy()
        book["similarity"] = round(score * 100, 1)
        recommendations.append(book)

    return recommendations


@app.route("/")
def home():
    books = load_books()

    language = request.args.get("language", "")
    search = request.args.get("search", "").lower()
    book_id = request.args.get("book_id", "")

    filtered_books = books

    if language:
        filtered_books = [
            b for b in filtered_books
            if b["language"].lower() == language.lower()
        ]

    if search:
        filtered_books = [
            b for b in filtered_books
            if search in b["book_name"].lower()
            or search in b["author"].lower()
        ]

    recommendations = []
    selected_book = next(
        (b for b in books if b["book_id"] == book_id),
        None
    )

    if selected_book:
        recommendations = recommend_books(book_id)

    return render_template(
        "index.html",
        books=filtered_books,
        all_books=books,
        language=language,
        search=search,
        recommendations=recommendations,
        selected_book=selected_book,
        book_id=book_id
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
