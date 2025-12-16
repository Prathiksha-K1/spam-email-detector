from flask import Flask, render_template, request
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Training data
emails = [
    "Win money now",
    "Free prize claim",
    "Meeting at 10am",
    "Project discussion tomorrow"
]

labels = [1, 1, 0, 0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        message = request.form["message"]
        data = vectorizer.transform([message])
        prediction = model.predict(data)
        result = "Spam ❌" if prediction[0] == 1 else "Not Spam ✅"
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
