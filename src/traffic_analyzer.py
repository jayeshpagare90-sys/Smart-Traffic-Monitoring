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
