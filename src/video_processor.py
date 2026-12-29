

import cv2
import os
import time

from src.tracker import VehicleTracker
from src.counter import VehicleCounter
from src.traffic_analyzer import TrafficAnalyzer


class VideoProcessor:

    def __init__(self, model):
        self.tracker = VehicleTracker(model)
        self.counter = VehicleCounter()
        self.analyzer = TrafficAnalyzer()

    def process_video(self, input_path, output_path):

        # Reset statistics for every new video
        self.counter = VehicleCounter()
        self.analyzer = TrafficAnalyzer()

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            raise ValueError("Cannot open input video")

        original_width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        original_height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        # Resize video for faster CPU processing
        max_width = 640

        scale = min(
            1.0,
            max_width / original_width
        )

        width = int(original_width * scale)
        height = int(original_height * scale)

        os.makedirs(
            os.path.dirname(output_path) or ".",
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

        # Yellow counting line
        line_y = int(height * 0.60)

        frame_count = 0
        detected_frames = 0

        start_time = time.time()

        # Process every frame for better counting accuracy.
        # Change to 2 for faster but less accurate processing.
        frame_skip = 1

        try:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                # Resize frame
                if scale < 1.0:

                    frame = cv2.resize(
                        frame,
                        (width, height),
                        interpolation=cv2.INTER_AREA
                    )

                # Run vehicle tracking
                if frame_count % frame_skip == 0:

                    result = self.tracker.track(frame)

                    boxes = result.boxes

                    active = (
                        len(boxes)
                        if boxes is not None
                        else 0
                    )

                    # Update vehicle statistics
                    if boxes is not None and active > 0:

                        self.counter.update(
                            boxes,
                            line_y
                        )

                    # Update traffic analyzer
                    self.analyzer.update(active)

                    annotated = result.plot()

                    detected_frames += 1

                else:

                    annotated = frame.copy()

                # Draw counting line
                cv2.line(
                    annotated,
                    (0, line_y),
                    (width, line_y),
                    (0, 255, 255),
                    2
                )

                # Display unique detected vehicles
                y = 35

                cv2.putText(
                    annotated,
                    "DETECTED VEHICLES",
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                y += 35

                for name, count in (
                    self.counter.detected_counts.items()
                ):

                    cv2.putText(
                        annotated,
                        f"{name}: {count}",
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    y += 25

                # Display line crossing total
                total_crossed = sum(
                    self.counter.counts.values()
                )

                cv2.putText(
                    annotated,
                    f"Crossed Line: {total_crossed}",
                    (20, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

                # Display progress
                progress = (
                    frame_count / total_frames * 100
                    if total_frames > 0
                    else 0
                )

                cv2.putText(
                    annotated,
                    f"Progress: {progress:.1f}%",
                    (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                writer.write(annotated)

                frame_count += 1

        finally:

            cap.release()
            writer.release()

        if frame_count == 0:
            raise ValueError(
                "Video contains no readable frames"
            )

        # Calculate traffic statistics
        analysis = self.analyzer.analyze()

        processing_time = time.time() - start_time

        # Calculate final counts
        total_detected = sum(
            self.counter.detected_counts.values()
        )

        total_crossed = sum(
            self.counter.counts.values()
        )

        return {

            # Unique vehicle detection statistics
            "detected_counts":
                self.counter.detected_counts,

            "total_detected":
                total_detected,

            # Yellow-line crossing statistics
            "counts":
                self.counter.counts,

            "total":
                total_crossed,

            # Traffic analysis
            "average_vehicles":
                analysis["average_vehicles"],

            "traffic_status":
                analysis["traffic_status"],

            # Processing information
            "frames_processed":
                frame_count,

            "frames_detected":
                detected_frames,

            "processing_time":
                round(processing_time, 2),

            "processing_fps":
                round(
                    frame_count / processing_time,
                    2
                ) if processing_time > 0 else 0,

            "output_path":
                output_path
        }
