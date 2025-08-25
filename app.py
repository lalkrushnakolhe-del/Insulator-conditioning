from flask import Flask, render_template, request
import os
from predict import run_prediction

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "static/outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "images" not in request.files:
            return "No file uploaded!", 400

        files = request.files.getlist("images")
        results = []

        for file in files:
            if file.filename == "":
                continue

            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            status, detected, output_path = run_prediction(filepath)
            results.append({"status": status, "detected": detected, "output": output_path})

        return render_template("index.html", results=results)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
