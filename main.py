import cv2
import csv
import os
from datetime import datetime
from ultralytics import YOLO


# -------------------------
# Load model
# -------------------------

model = YOLO("models/best.pt")


# -------------------------
# Camera
# -------------------------

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW) 

if not cap.isOpened():
    print("Camera not opened")
    exit()


# -------------------------
# Files and folders
# -------------------------

csv_file = "inspection_log.csv"

os.makedirs("defects", exist_ok=True)


if not os.path.exists(csv_file):
    with open(csv_file, mode="w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "bottle_number",
            "timestamp",
            "result",
            "details",
            "image_path"
        ])


# -------------------------
# System state
# -------------------------

bottle_number = 0

already_captured = False
object_in_zone = False

lost_counter = 0
MAX_LOST_FRAMES = 10



# -------------------------
# Inspection function
# -------------------------

def inspect_frame(frame):

    results = model(frame)

    labels = []

    if results[0].boxes is not None and len(results[0].boxes) > 0:

        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

        labels = [
            model.names[i]
            for i in class_ids
        ]


    if "crooked_cap" in labels:

        return (
            "DEFECT",
            "crooked cap",
            results[0].plot()
        )


    elif "cap" not in labels:

        return (
            "DEFECT",
            "missing cap",
            results[0].plot()
        )


    else:

        return (
            "GOOD",
            "ok",
            results[0].plot()
        )



# -------------------------
# CSV logging
# -------------------------

def log_result(number, result, details, image_path):

    with open(csv_file, mode="a", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            number,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            result,
            details,
            image_path
        ])




# -------------------------
# Main loop
# -------------------------

while True:


    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break



    height, width = frame.shape[:2]


    zone_left = int(width * 0.35)
    zone_right = int(width * 0.65)



    # Normal live detection

    results = model(frame)

    annotated = results[0].plot()



    # Draw inspection zone

    cv2.line(
        annotated,
        (zone_left,0),
        (zone_left,height),
        (0,255,0),
        2
    )

    cv2.line(
        annotated,
        (zone_right,0),
        (zone_right,height),
        (0,255,0),
        2
    )



    cv2.putText(
        annotated,
        "Inspection Zone",
        (zone_left-40,25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )



    # -------------------------
    # Find bottle center
    # -------------------------

    bottle_center_x = None


    if results[0].boxes is not None and len(results[0].boxes) > 0:


        boxes = results[0].boxes.xyxy.cpu().numpy()

        classes = results[0].boxes.cls.cpu().numpy().astype(int)


        for box, cls in zip(boxes, classes):


            if model.names[int(cls)] == "bottle":


                x1,y1,x2,y2 = box


                bottle_center_x = int(
                    (x1+x2)/2
                )


                cv2.circle(
                    annotated,
                    (
                        bottle_center_x,
                        int((y1+y2)/2)
                    ),
                    6,
                    (255,0,0),
                    -1
                )


                break




    # -------------------------
    # Inspection zone logic
    # -------------------------


    if bottle_center_x is not None and zone_left <= bottle_center_x <= zone_right:


        lost_counter = 0

        object_in_zone = True


        cv2.putText(
            annotated,
            "IN ZONE",
            (20,80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )



        # Only inspect once

        if not already_captured:


            bottle_number += 1


            capture_frame = frame.copy()


            result, details, inspected_image = inspect_frame(
                capture_frame
            )


            image_path = ""


            # Save defective bottles

            if result == "DEFECT":


                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )


                image_path = (
                    f"defects/"
                    f"bottle_{bottle_number}_{timestamp}.jpg"
                )


                cv2.imwrite(
                    image_path,
                    inspected_image
                )


            log_result(
                bottle_number,
                result,
                details,
                image_path
            )


            print(
                f"Bottle {bottle_number}: {result} - {details}"
            )


            already_captured = True





    else:


        if object_in_zone:


            lost_counter += 1



            if lost_counter > MAX_LOST_FRAMES:


                print(
                    "Bottle left zone"
                )


                object_in_zone = False

                already_captured = False

                lost_counter = 0




    # -------------------------
    # Display status
    # -------------------------

    status = "WAITING"

    if already_captured:
        status = "INSPECTED"



    cv2.putText(
        annotated,
        status,
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,255),
        2
    )



    cv2.imshow(
        "Bottle Inspection System",
        annotated
    )



    if cv2.waitKey(1) & 0xFF == ord("q"):
        break



cap.release()

cv2.destroyAllWindows()