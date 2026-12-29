VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

def get_vehicle_name(class_id):
    return VEHICLE_CLASSES.get(class_id, "Unknown")
