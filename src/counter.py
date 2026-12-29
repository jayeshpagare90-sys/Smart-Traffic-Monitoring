
from src.utils import get_vehicle_name


class VehicleCounter:

    def __init__(self):
        self.previous_positions = {}
        self.counted_ids = set()
        self.detected_ids = {}

        self.counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

        self.detected_counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

    def update(self, boxes, line_y):

        if boxes is None or len(boxes) == 0:
            return self.counts

        if boxes.id is None:
            return self.counts

        ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()

        for track_id, class_id, box in zip(
            ids, classes, coordinates
        ):

            name = get_vehicle_name(class_id)

            # Count each tracked vehicle only once
            if track_id not in self.detected_ids:
                self.detected_ids[track_id] = name

                if name in self.detected_counts:
                    self.detected_counts[name] += 1

            x1, y1, x2, y2 = box
            center_y = int((y1 + y2) / 2)

            previous_y = self.previous_positions.get(track_id)

            if previous_y is not None:

                crossed = (
                    previous_y < line_y <= center_y
                    or previous_y > line_y >= center_y
                )

                if crossed and track_id not in self.counted_ids:

                    if name in self.counts:
                        self.counts[name] += 1
                        self.counted_ids.add(track_id)

            self.previous_positions[track_id] = center_y

        return self.counts
