import os
import shutil
import cv2

from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename
from flask_cors import CORS
from ultralytics import YOLO


# Flask setup
app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = os.path.join("static", "uploads")
RESULT_FOLDER = os.path.join("static", "results")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

# Make sure folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Load YOLO model
model = YOLO("best.pt")


# Auto-clean function (clears uploads & results before new upload)
def clean_folders():
    for folder in [UPLOAD_FOLDER, RESULT_FOLDER]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        clean_folders()  # auto delete old files

        # Save uploaded image
        file = request.files["file"]
        filename = secure_filename(file.filename)
        img_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(img_path)

        # Show uploaded image immediately
        return render_template("index.html", uploaded_image=img_path)

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Get uploaded file path
    files = os.listdir(app.config["UPLOAD_FOLDER"])
    if not files:
        return "No image uploaded!"
    img_path = os.path.join(app.config["UPLOAD_FOLDER"], files[0])

    # Run YOLO prediction
    results = model(img_path)

    # Process results
    total_items = 0
    out_of_stock = 0

    # Load image with OpenCV
    img = cv2.imread(img_path)

    for r in results:
        for box in r.boxes:
            total_items += 1
            conf = float(box.conf[0])

            # Get bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Check confidence threshold
            if conf < 0.4:
                color = (0, 0, 255)  # Red = out of stock
                out_of_stock += 1
            else:
                color = (0, 255, 0)  # Green = detected item

            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    # Save result image
    result_path = os.path.join(app.config["RESULT_FOLDER"], "result.jpg")
    cv2.imwrite(result_path, img)

    return render_template(
        "result.html",
        result_image=result_path,
        total_items=total_items,
        out_of_stock=out_of_stock,
    )


@app.route("/api/predict", methods=["POST"])  # JSON API for mobile apps
def api_predict():
    clean_folders()
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "file is required"}), 400

    filename = secure_filename(file.filename or "upload.jpg")
    img_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(img_path)

    results = model(img_path)

    total_items = 0
    out_of_stock = 0
    img = cv2.imread(img_path)

    for r in results:
        for box in r.boxes:
            total_items += 1
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if conf < 0.4:
                color = (0, 0, 255)
                out_of_stock += 1
            else:
                color = (0, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    result_path = os.path.join(app.config["RESULT_FOLDER"], "result.jpg")
    cv2.imwrite(result_path, img)

    image_url = url_for("static", filename="results/result.jpg", _external=True)
    return jsonify({
        "total_items": total_items,
        "out_of_stock": out_of_stock,
        "image_url": image_url,
    }), 200


if __name__ == "__main__":
    # Expose on the network for mobile testing; change host if not needed
    app.run(host="0.0.0.0", port=5000, debug=True)







