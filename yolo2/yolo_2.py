import cv2
from torchgen.api.types import symIntArrayRefT
from ultralytics import YOLO
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent.parent
test_video = BASE_DIR / 'test_videos' / 'test1.mp4'


cap = cv2.VideoCapture(0)

yolo_model = YOLO('yolov8n.pt')

if not cap.isOpened():
    print('Мындай камера жок')
    exit()


while True:
    ret, frame = cap.read()
    start_time = time.time()

    if not ret:
        print('Camera is empty')
        break

    predict = yolo_model(frame, stream=True, conf=0.5)

    counter_person = 0
    for i in predict:
        for n in i.boxes:

            cls = int(n.cls[0])
            conf = float(n.conf[0])
            label = yolo_model.names[cls]

            if label == 'person':
                counter_person += 1

            new_conf = round(100 * conf)
            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}:{new_conf}%', (x, y), cv2.FONT_HERSHEY_COMPLEX, 1,
                        (255, 255, 0), 1)
    cv2.putText(frame, f'Count Person: {counter_person}', (0, 80),
                cv2.FONT_HERSHEY_COMPLEX, 1.7, (0, 0, 255), 1)
    end_time = time.time()
    fps = 1 / (end_time - start_time)
    cv2.putText(frame, f'FPS: {round(fps)}', (0, 120),
                cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 1)
    start_time = end_time

    cv2.imshow('Frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()