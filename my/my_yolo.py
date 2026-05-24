import time
import cv2
import os
from datetime import datetime
from ultralytics import YOLO
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
test_videos = BASE_DIR / 'test_videos' / 'dog_video2.mp4'
test_images = BASE_DIR / 'test_images' / 'photo_2025-11-12_15-44-29.jpg'

cap = cv2.VideoCapture(test_images)

yolo_model = YOLO('yolov8n.pt')

if not cap.isOpened():
    print('This camera is not working')
    exit()

classes = ['person' ,'airplane', 'car', 'cat', 'dog']

path_images = '../my_images'
os.makedirs(path_images, exist_ok=True)

while True:
    start_time = time.time()
    ret, frame = cap.read()

    counter_person = 0

    if not ret:
        print('There is no frame')
        break

    predict = yolo_model(frame, stream=True, conf=0.5)

    for i in predict:
        for n in i.boxes:

            cls = int(n.cls[0])
            conf = float(n.conf[0])
            label = yolo_model.names[cls]
            new_conf = round(100 * conf)

            if label in classes:
                counter_person += 1

                x, y, w, h = map(int, n.xyxy[0])
                cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
                cv2.putText(frame, f'{label}:{new_conf}%', (x, y-15), cv2.FONT_HERSHEY_COMPLEX, 1,
                            (255, 255, 0), 2)

    time_format = datetime.now().strftime('%d-%m-%Y %H:%M:%S')
    cv2.putText(frame, f'Time: {time_format}', (0, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 2)
    cv2.putText(frame, 'II-17', (315, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255), 5)

    end_time = time.time()
    fps = 1 / (end_time - start_time)
    cv2.putText(frame, f'FPS:{round(fps)}', (0, 70), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 3)

    start_time = end_time

    resized = cv2.resize(frame, (500, 400))

    cv2.imshow('Video', resized)

    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        format_time = datetime.now().strftime('%H_%M_%S')
        cv2.imwrite(f'{path_images}/screen_{format_time}.png', frame)

cap.release()
cv2.destroyAllWindows()