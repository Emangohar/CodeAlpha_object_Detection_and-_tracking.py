import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Step 1: Set up real-time video input (webcam)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print(" Error: Cannot access camera. Close other apps using webcam.")
    exit()
print(" Camera started successfully! Press 'q' to quit.\n")

# Step 2: Load pre-trained YOLOv8 model
model = YOLO('yolov8n.pt')

# Step 3: Initialize DeepSORT tracker
tracker = DeepSort(max_age=30)

# Step 4: Track previous positions to compute direction
previous_positions = {}

# Step 5: Process frames
while True:
    ret, frame = cap.read()
    if not ret:
        print(" Frame not captured. Exiting...")
        break

    results = model(frame, verbose=False)

    detections = []
    for r in results[0].boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = r
        label = model.names[int(class_id)]
        detections.append(([x1, y1, x2 - x1, y2 - y1], score, label))

    # Step 6: Apply DeepSORT tracking
    tracks = tracker.update_tracks(detections, frame=frame)

    label_count = 1  # start label numbering from 1

    for track in tracks:
        if not track.is_confirmed():
            continue

        x1, y1, x2, y2 = map(int, track.to_ltrb())
        track_id = track.track_id
        label = track.get_det_class() or "object"

        # Compute object center
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

        # Compute movement direction
        direction = ""
        if track_id in previous_positions:
            px, py = previous_positions[track_id]
            dx, dy = cx - px, cy - py
            if abs(dx) > abs(dy):
                direction = "Right" if dx > 0 else "Left"
            else:
                direction = "Down" if dy > 0 else "Up"
        previous_positions[track_id] = (cx, cy)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Label text with numbering
        text = f"Label {label_count}: {label} | ID {track_id} ({direction})"
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        label_count += 1

    # Step 7: Display output
    cv2.imshow("YOLOv8 + DeepSORT Object Tracking (with Labels)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(" Program ended successfully.")
