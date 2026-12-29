import json
import os
import sys
from pathlib import Path
import cv2
import numpy as np
from google import genai
from google.genai import types

env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists() and not os.environ.get("GEMINI_API_KEY"):
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")

if not os.environ.get("GEMINI_API_KEY"):
    sys.exit("Error: GEMINI_API_KEY not found in environment or .env")

client = genai.Client()


def find_blue_objects(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([95, 100, 100])
    upper_blue = np.array([135, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    objects = []
    block_idx = 1
    for cnt in contours:
        if cv2.contourArea(cnt) > 800:
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2
            block_id = f"blue_{block_idx}"
            block_idx += 1
            objects.append({"block_id": block_id, "x": int(cx), "y": int(cy)})

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"{block_id} ({cx},{cy})",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
    return objects


def ask_llm_for_plan(coords, command, height, width):
    prompt = f"""
You are a robot arm task planner.
Workspace size: {width}x{height} pixels (origin top-left).
Detected blue blocks: {json.dumps(coords)}
User command: "{command}"

Return a JSON list of move instructions. Each item must have:
- "block_id": string matching one of the detected blocks
- "from": {{"x": int, "y": int}}
- "to": {{"x": int, "y": int}}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    print("\n--- LLM Robot Arm Plan ---")
    print(response.text)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        sys.exit("Error: Could not open webcam (index 0).")

    print("Webcam active. Hold 2-3 blue objects, press 's' to plan, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        detected = find_blue_objects(frame)
        cv2.imshow("OpenCV Robot Vision", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            if detected:
                ask_llm_for_plan(
                    detected,
                    "Align all blue blocks in a horizontal line at y=240",
                    height=480,
                    width=640,
                )
            else:
                print("No blue objects detected. Hold blue items closer or check lighting.")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()