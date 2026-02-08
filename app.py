from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import torch
app = Flask(__name__)

# Load models

device = "cuda" if torch.cuda.is_available() else "cpu"
human_model = YOLO("yolov8n.pt").to(device)   # default coco model
fire_model = YOLO("fire.pt").to(device)       # your trained model
print("Using device:", device)
camera = cv2.VideoCapture(0)

human_count = 0
fire_status = "SAFE"

def generate_frames():
    global human_count, fire_status

    while True:
        success, frame = camera.read()
        if not success:
            break

        # ----- HUMAN DETECTION -----
        human_results = human_model(frame)

        count = 0

        for r in human_results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                label = human_model.names[cls]

                if label == "person":
                    count += 1

        human_count = count

        # ----- FIRE DETECTION -----
        fire_results = fire_model(frame)

        detected = False

        for r in fire_results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                label = fire_model.names[cls]

                if label.lower() in ["fire", "smoke"]:
                    detected = True

        if detected:
            fire_status = "DETECTED"
        else:
            fire_status = "SAFE"

        # Draw info on frame
        cv2.putText(frame, f"Humans: {human_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        color = (0, 0, 255) if fire_status == "DETECTED" else (0, 255, 0)

        cv2.putText(frame, f"Fire: {fire_status}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    return jsonify({
        "human_count": human_count,
        "fire_status": fire_status
    })


if __name__ == "__main__":
    app.run(debug=True)
