
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import tempfile

from ultralytics import YOLO
from src.video_processor import VideoProcessor
from app.components import show_metrics, show_vehicle_counts


# Load YOLO model only once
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

    st.write(
        "AI-powered Vehicle Detection, Tracking "
        "and Traffic Analytics"
    )

    st.divider()

    st.subheader("Upload Traffic Video")

    uploaded_video = st.file_uploader(
        "Choose a traffic video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button(
            "Start Traffic Analysis",
            type="primary",
            use_container_width=True
        ):

            input_path = None
            output_path = None

            try:

                # Save uploaded video temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp:

                    temp.write(
                        uploaded_video.getbuffer()
                    )

                    input_path = temp.name

                # Create output directory
                os.makedirs(
                    "outputs/processed_videos",
                    exist_ok=True
                )

                output_path = os.path.abspath(
                    "outputs/processed_videos/traffic_output.mp4"
                )

                # Load model and process video
                progress_bar = st.progress(
                    0,
                    text="Loading YOLO model..."
                )

                status_text = st.empty()

                status_text.info(
                    "Preparing video for analysis..."
                )

                model = load_model()

                processor = VideoProcessor(model)

                status_text.info(
                    "Detecting and tracking vehicles. "
                    "Please wait..."
                )

                data = processor.process_video(
                    input_path,
                    output_path
                )

                progress_bar.progress(
                    100,
                    text="Analysis completed!"
                )

                status_text.success(
                    "Traffic analysis completed successfully!"
                )

                st.success("Analysis completed!")

                # --------------------------------
                # SECTION 1: Overall Statistics
                # --------------------------------

                st.header("📊 Traffic Overview")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Unique Vehicles Detected",
                    data["total_detected"]
                )

                col2.metric(
                    "Vehicles Crossed",
                    data["total"]
                )

                col3.metric(
                    "Traffic Density",
                    data["traffic_status"]
                )

                col4.metric(
                    "Processing Time",
                    f'{data["processing_time"]} sec'
                )

                st.divider()

                # --------------------------------
                # SECTION 2: Detected Vehicles
                # --------------------------------

                st.header("🚗 Unique Vehicles Detected")

                detected_counts = data["detected_counts"]

                detected_df = pd.DataFrame({
                    "Vehicle": list(detected_counts.keys()),
                    "Count": list(detected_counts.values())
                })

                fig_detected = px.bar(
                    detected_df,
                    x="Vehicle",
                    y="Count",
                    text="Count",
                    title="Unique Vehicle Detection"
                )

                st.plotly_chart(
                    fig_detected,
                    use_container_width=True
                )

                # --------------------------------
                # SECTION 3: Crossing Statistics
                # --------------------------------

                st.header("🚦 Vehicle Line-Crossing Statistics")

                crossing_counts = data["counts"]

                crossing_df = pd.DataFrame({
                    "Vehicle": list(crossing_counts.keys()),
                    "Count": list(crossing_counts.values())
                })

                fig_crossing = px.bar(
                    crossing_df,
                    x="Vehicle",
                    y="Count",
                    text="Count",
                    title="Vehicles Crossed the Counting Line"
                )

                st.plotly_chart(
                    fig_crossing,
                    use_container_width=True
                )

                # Show detailed counts
                show_vehicle_counts(crossing_counts)

                st.divider()

                # --------------------------------
                # SECTION 4: Processing Information
                # --------------------------------

                st.header("⚙️ Processing Information")

                info1, info2, info3 = st.columns(3)

                info1.metric(
                    "Total Frames",
                    data["frames_processed"]
                )

                info2.metric(
                    "Detection Frames",
                    data["frames_detected"]
                )

                info3.metric(
                    "Processing FPS",
                    data["processing_fps"]
                )

                # --------------------------------
                # SECTION 5: Processed Video
                # --------------------------------

                st.header("🎥 Processed Traffic Video")

                if os.path.exists(output_path):

                    st.video(output_path)

                    with open(output_path, "rb") as video:

                        st.download_button(
                            label="⬇️ Download Processed Video",
                            data=video,
                            file_name="traffic_analysis.mp4",
                            mime="video/mp4",
                            use_container_width=True
                        )

            except Exception as error:

                st.error(
                    f"Processing Error: {error}"
                )

            finally:

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)


if __name__ == "__main__":
    main()
