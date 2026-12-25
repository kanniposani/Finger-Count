# Finger-Count

A real-time finger-counting project using Python, OpenCV and MediaPipe.

## Setup and run

On macOS, install Python 3 and run these commands in the project folder:

~~~
python3 -m venv .venv
source .venv/bin/activate
pip install mediapipe==0.10.32 opencv-python
python finger_count.py
~~~

Keep hand_landmarker.task alongside the script. Allow camera access when prompted. Show one hand to the camera; press Q or Esc to quit.
