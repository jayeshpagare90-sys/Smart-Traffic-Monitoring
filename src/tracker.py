
class VehicleTracker:

    def __init__(self, model):
        self.model = model

    def track(self, frame):

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[2, 3, 5, 7],
            conf=0.15,
            imgsz=640,
            max_det=100,
            verbose=False
        )

        return results[0]


