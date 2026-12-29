
from pathlib import Path

PROJECT = Path(__file__).resolve().parent

files = {

    "src/__init__.py": "",

    "src/utils.py": '''
VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

def get_vehicle_name(class_id):
    return VEHICLE_CLASSES.get(class_id, "Unknown")
''',

    "src/tracker.py": '''
class VehicleTracker:

    def __init__(self, model):
        self.model = model

    def track(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[2, 3, 5, 7],
            conf=0.25,
            verbose=False
        )

        return results[0]
''',

    "src/counter.py": '''
from src.utils import get_vehicle_name

class VehicleCounter:

    def __init__(self):
        self.previous_positions = {}
        self.counted_ids = set()

        self.counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

    def update(self, boxes, line_y):

        if boxes.id is None:
            return self.counts

        ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()

        for track_id, class_id, box in zip(
            ids, classes, coordinates
        ):

            x1, y1, x2, y2 = box
            center_y = int((y1 + y2) / 2)

            previous_y = self.previous_positions.get(track_id)

            if previous_y is not None:

                crossed = (
                    previous_y < line_y <= center_y
                    or previous_y > line_y >= center_y
                )

                if crossed and track_id not in self.counted_ids:

                    name = get_vehicle_name(class_id)

                    if name in self.counts:
                        self.counts[name] += 1
                        self.counted_ids.add(track_id)

            self.previous_positions[track_id] = center_y

        return self.counts
''',

    "src/traffic_analyzer.py": '''
class TrafficAnalyzer:

    def __init__(self):
        self.vehicle_samples = []

    def update(self, vehicle_count):
        self.vehicle_samples.append(vehicle_count)

    def analyze(self):

        if not self.vehicle_samples:
            return {
                "average_vehicles": 0,
                "traffic_status": "No Data"
            }

        average = sum(self.vehicle_samples) / len(
            self.vehicle_samples
        )

        if average < 5:
            status = "Low"
        elif average < 15:
            status = "Medium"
        else:
            status = "High"

        return {
            "average_vehicles": round(average, 2),
            "traffic_status": status
        }
''',

    "src/video_processor.py": '''
import cv2
import os

from src.tracker import VehicleTracker
from src.counter import VehicleCounter
from src.traffic_analyzer import TrafficAnalyzer

class VideoProcessor:

    def __init__(self, model):
        self.tracker = VehicleTracker(model)
        self.counter = VehicleCounter()
        self.analyzer = TrafficAnalyzer()

    def process_video(self, input_path, output_path):

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            raise ValueError("Cannot open video")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise ValueError("Cannot create output video")

        line_y = int(height * 0.60)
        frame_count = 0

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                result = self.tracker.track(frame)
                boxes = result.boxes

                active = len(boxes) if boxes is not None else 0

                if active > 0:
                    self.counter.update(boxes, line_y)

                self.analyzer.update(active)

                annotated = result.plot()

                cv2.line(
                    annotated,
                    (0, line_y),
                    (width, line_y),
                    (0, 255, 255),
                    2
                )

                y = 35

                for name, count in self.counter.counts.items():

                    cv2.putText(
                        annotated,
                        f"{name}: {count}",
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    y += 30

                writer.write(annotated)
                frame_count += 1

        finally:
            cap.release()
            writer.release()

        if frame_count == 0:
            raise ValueError("Video contains no readable frames")

        analysis = self.analyzer.analyze()

        return {
            "counts": self.counter.counts,
            "total": sum(self.counter.counts.values()),
            "average_vehicles": analysis["average_vehicles"],
            "traffic_status": analysis["traffic_status"],
            "frames_processed": frame_count,
            "output_path": output_path
        }
''',

    "app/__init__.py": "",

    "app/components.py": '''
import streamlit as st

def show_metrics(data):

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Vehicles", data["total"])
    col2.metric("Average Vehicles", data["average_vehicles"])
    col3.metric("Traffic Status", data["traffic_status"])

def show_vehicle_counts(counts):

    st.subheader("Vehicle Classification")

    columns = st.columns(4)

    for column, (name, count) in zip(columns, counts.items()):
        column.metric(name, count)
''',

    "app/dashboard.py": '''
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import tempfile

from ultralytics import YOLO
from src.video_processor import VideoProcessor
from app.components import show_metrics, show_vehicle_counts

@st.cache_resource
def load_model():
    return YOLO("yolo26n.pt")

def main():

    st.set_page_config(
        page_title="Smart Traffic Monitoring",
        page_icon="🚦",
        layout="wide"
    )

    st.title("🚦 AI Smart Traffic Monitoring System")
    st.write("Vehicle Detection, Tracking and Traffic Analytics")

    uploaded_video = st.file_uploader(
        "Upload traffic video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button("Start Traffic Analysis"):

            input_path = None
            output_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp:
                    temp.write(uploaded_video.getbuffer())
                    input_path = temp.name

                os.makedirs("outputs/processed_videos", exist_ok=True)

                output_path = os.path.abspath(
                    "outputs/processed_videos/traffic_output.mp4"
                )

                with st.spinner("Processing traffic video..."):

                    model = load_model()
                    processor = VideoProcessor(model)

                    data = processor.process_video(
                        input_path,
                        output_path
                    )

                st.success("Analysis completed!")

                show_metrics(data)
                show_vehicle_counts(data["counts"])

                st.subheader("Vehicle Distribution")

                df = pd.DataFrame({
                    "Vehicle": list(data["counts"].keys()),
                    "Count": list(data["counts"].values())
                })

                fig = px.bar(
                    df,
                    x="Vehicle",
                    y="Count",
                    text="Count"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Processed Video")
                st.video(output_path)

                with open(output_path, "rb") as video:
                    st.download_button(
                        "Download Processed Video",
                        video,
                        file_name="traffic_analysis.mp4",
                        mime="video/mp4"
                    )

            except Exception as error:
                st.error(f"Error: {error}")

            finally:
                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

if __name__ == "__main__":
    main()
''',

    "main.py": '''
from app.dashboard import main

if __name__ == "__main__":
    main()
''',

    "requirements.txt": '''
ultralytics
torch
torchvision
opencv-python
streamlit
pandas
numpy
plotly
Pillow
''',

    ".gitignore": '''
.venv/
__pycache__/
*.pyc
.env
*.pt
data/datasets/*
data/input_videos/*
outputs/processed_videos/*
outputs/reports/*
''',

    ".env.example": '''
MODEL_PATH=yolo26n.pt
CONFIDENCE_THRESHOLD=0.25
''',

    "README.md": '''
# AI Smart Traffic Monitoring System

Computer Vision based traffic monitoring application.

## Features
- Vehicle Detection
- Vehicle Tracking
- Vehicle Counting
- Traffic Analysis
- Streamlit Dashboard

## Technologies
Python, PyTorch, YOLO26, OpenCV, ByteTrack, Streamlit

## Run
pip install -r requirements.txt
streamlit run main.py
'''
}

def create_project():

    folders = [
        "app",
        "src",
        "models",
        "data/input_videos",
        "data/datasets",
        "outputs/processed_videos",
        "outputs/reports",
        "notebooks",
        "tests"
    ]

    for folder in folders:
        (PROJECT / folder).mkdir(parents=True, exist_ok=True)

    for file_name, content in files.items():

        file_path = PROJECT / file_name
        file_path.parent.mkdir(parents=True, exist_ok=True)

        if file_path.exists() and file_path.stat().st_size > 0:
            print(f"Skipped existing file: {file_name}")
            continue

        file_path.write_text(
            content.strip() + "\n",
            encoding="utf-8"
        )

        print(f"Created: {file_name}")

    print("\nProject structure created successfully!")

if __name__ == "__main__":
    create_project()