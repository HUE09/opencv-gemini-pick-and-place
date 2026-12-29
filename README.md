# OpenCV + Gemini Pick-and-Place Prototype

This prototype combines real-time OpenCV HSV color tracking with the Gemini API to turn live webcam coordinates into JSON robot arm move plans. Blue objects are detected in a `640x480` frame, labeled with center `(x, y)` coordinates, and sent on demand when you press `s`. The model returns structured `from`/`to` instructions for tasks such as aligning blocks along a horizontal line.

## Install and Run

1. Install dependencies:
   `pip install opencv-python google-genai numpy`
2. Create a `.env` file in the project root with your key (do not commit this file):
   `GEMINI_API_KEY=your_api_key_here`
3. Run the script:
   `python robot_vision_llm.py`

## Limitations

- 2D pixel coordinates are not yet calibrated to a physical robot arm, and HSV thresholds depend on lighting.

## Demo

![Detection and JSON plan](assets/detection_and_plan.png)