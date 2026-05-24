import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture(0)

yolo_model = YOLO('yolov8n.pt')

if not cap.isOpened():
    print('Мындай камера жок')
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print('Camera is empty')
        break

    predict = yolo_model(frame, stream=True)
    for i in predict:
        for n in i.boxes:
            cls = int(n.cls[0])
            conf = float(n.conf[0])
            label = yolo_model.names[cls]

            if conf < 0.5:
                continue

            new_conf = round(100 * conf)
            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}:{new_conf}%', (x, y), cv2.FONT_HERSHEY_COMPLEX, 1,
                        (255, 255, 0), 1)

    cv2.imshow('Frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()