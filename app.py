from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")  # Load trained model

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        message = request.form["message"]
        prediction = model.predict([message])[0]
        return render_template("result.html", message=message, prediction=prediction)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
