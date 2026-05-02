from inference_sdk import InferenceHTTPClient
import cv2
import os

# 🔑 Roboflow API
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="tuNinZKL1j4Kcl6DVBIX"
)

def detect_objects(image_path):

    result = CLIENT.infer(image_path, model_id="road-damage-n4g7u/5")

    img = cv2.imread(image_path)

    crack_count = 0
    pothole_count = 0

    for pred in result["predictions"]:
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["width"])
        h = int(pred["height"])

        class_name = pred["class"]

        # Count objects
        if class_name == "crack":
            crack_count += 1
            color = (255, 0, 0)   # Blue
        elif class_name == "pothole":
            pothole_count += 1
            color = (0, 0, 255)   # Red
        else:
            color = (0, 255, 0)

        # Draw bounding box
        cv2.rectangle(
            img,
            (x - w // 2, y - h // 2),
            (x + w // 2, y + h // 2),
            color,
            2
        )

        # Label
        cv2.putText(
            img,
            class_name,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # Save output image
    output_path = "outputs/detect.jpg"

    if not os.path.exists("outputs"):
        os.makedirs("outputs")

    cv2.imwrite(output_path, img)

    total_count = crack_count + pothole_count

    return total_count, output_path