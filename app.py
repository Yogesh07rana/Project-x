import json
import os
import uuid

from deepfake_detector import highlight_face
from flask import Flask, render_template, request, redirect, url_for
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

app = Flask(__name__)

# ===============================
# Model Setup
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

processor = AutoImageProcessor.from_pretrained("prithivMLmods/Deep-Fake-Detector-Model")
model = AutoModelForImageClassification.from_pretrained("prithivMLmods/Deep-Fake-Detector-Model")
model.to(device)
model.eval()

# ===============================
# Config
# ===============================
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ===============================
# Routes
# ===============================
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    output_image = None
    filename = None

    if request.method == "POST":

        file = request.files.get("image")

        # 🚨 File validation
        if file is None or file.filename == "":
            return "No file uploaded", 400

        if not allowed_file(file.filename):
            return "Invalid file type (only png/jpg/jpeg allowed)", 400

        # Convert image
        image = Image.open(file).convert("RGB")

        # Save image
        filename = f"{uuid.uuid4()}.jpg"
        image_path = os.path.join(UPLOAD_FOLDER, filename)
        image.save(image_path)

        # Model inference
        inputs = processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)
        predicted = torch.argmax(probs)

        # Confidence
        confidence = round(probs[0][predicted].item() * 100, 2)

        # ✅ Correct label mapping
        label = model.config.id2label[predicted.item()]
        result = label.upper()

        # Highlight suspicious region
        try:
            output_image = highlight_face(image_path)
        except Exception as e:
            print("Highlight error:", e)
            output_image = filename  # fallback

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        output_image=output_image,
        uploaded_image=filename
    )


@app.route("/feedback", methods=["POST"])
def feedback():
    name = request.form.get("name")
    rating = request.form.get("rating")
    message = request.form.get("message")
    prediction_correct = request.form.get("prediction_correct")

    data = {
        "name": name,
        "rating": rating,
        "message": message,
        "was_prediction_correct": prediction_correct
    }

    file_path = "feedback.json"

    # Load existing data
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            try:
                feedback_data = json.load(f)
            except json.JSONDecodeError:
                feedback_data = []
    else:
        feedback_data = []

    feedback_data.append(data)

    # Save data
    with open(file_path, "w") as f:
        json.dump(feedback_data, f, indent=4)

    return redirect(url_for('index'))


# ===============================
# Run App
# ===============================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)