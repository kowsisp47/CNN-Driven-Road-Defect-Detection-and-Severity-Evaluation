from flask import Flask, render_template, request
from flask_cors import CORS
import os
import cv2
from inference_sdk import InferenceHTTPClient

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 🔑 Your API Key
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="tuNinZKL1j4Kcl6DVBIX"
)

# ================= HOME =================
@app.route('/')
def home():
    return render_template('index.html')

# ================= PREDICT =================
@app.route('/predict', methods=['POST'])
def predict():

    file = request.files.get('image')

    if not file:
        return {"error": "No file uploaded"}

    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)

    filepath = os.path.join(UPLOAD_FOLDER, "input.jpg")
    file.save(filepath)

    # 🔥 Roboflow Detection
    result = CLIENT.infer(filepath, model_id="road-damage-n4g7u/5")

    img = cv2.imread(filepath)
    height, width, _ = img.shape
    total_area = width * height

    crack_count = 0
    pothole_count = 0

    max_confidence = 0
    main_type = "None"
    max_area_ratio = 0   # ✅ FIX

    # ================= PROCESS RESULTS =================
    for pred in result["predictions"]:
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["width"])
        h = int(pred["height"])

        label = pred["class"]
        confidence = pred["confidence"]

        # Track main object
        if confidence > max_confidence:
            max_confidence = confidence
            main_type = label

        # Count objects
        if label == "crack":
            crack_count += 1
            color = (255, 0, 0)

        elif label == "pothole":
            pothole_count += 1
            color = (0, 0, 255)

        else:
            continue

        # ✅ AREA CALCULATION (REAL DAMAGE)
        box_area = w * h
        area_ratio = box_area / total_area

        if area_ratio > max_area_ratio:
            max_area_ratio = area_ratio

        # Draw box
        cv2.rectangle(img, (x - w//2, y - h//2), (x + w//2, y + h//2), color, 2)
        cv2.putText(img, f"{label} {round(area_ratio*100,1)}%",
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2)

    # ================= DAMAGE % =================
    damage_percent = round(max_area_ratio * 100, 2)  # ✅ FIXED

    # ================= SEVERITY =================
    severity_score = (max_area_ratio * 100) + (pothole_count * 5)

    # Crack severity
    # ================= BETTER SEVERITY =================

# Crack severity (more realistic)
    if crack_count == 0:
        crack_severity = "None"

    elif damage_percent < 10:
        crack_severity = "Low"

    elif damage_percent < 30:
        crack_severity = "Moderate"

    else:
        crack_severity = "High"


    # Pothole severity (separate logic)
    if pothole_count == 0:
        pothole_severity = "None"

    elif damage_percent < 20:
        pothole_severity = "Low"

    elif damage_percent < 55:
        pothole_severity = "Moderate"

    else:
        pothole_severity = "High"


    # Final decision
    if pothole_count > 0:
        final_severity = pothole_severity + " Damage"
    elif crack_count > 0:
        final_severity = crack_severity + " Damage"
    else:
        final_severity = "No Damage"

    # ================= SAVE OUTPUT =================
    output_path = os.path.join(UPLOAD_FOLDER, "output.jpg")
    cv2.imwrite(output_path, img)

    # ================= RESPONSE =================
    return {
        "type": main_type.capitalize(),
        "cracks": crack_count,
        "potholes": pothole_count,
        "severity": final_severity,
        "damage": damage_percent,
        "image": "/static/uploads/output.jpg"
    }

# ================= RUN =================
if __name__ == '__main__':
    app.run(debug=True)