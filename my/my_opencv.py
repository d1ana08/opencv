import time
import cv2
import os
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
test_videos = BASE_DIR / 'test_videos' / 'airplane_video1.mp4'
test_images = BASE_DIR / 'test_images' / 'photo_2025-11-12_15-44-29.jpg'


cap = cv2.VideoCapture(test_images)

counter = 0

if not cap.isOpened():
    print('This camera is not working')
    exit()

path_images = '../my_images'
os.makedirs(path_images, exist_ok=True)
path_videos = '../my_videos'
os.makedirs(path_videos, exist_ok=True)


video_type = 1

video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
video_fps = int(cap.get(cv2.CAP_PROP_FPS))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
time_format = datetime.now().strftime('%d_%m_%Y_%H_%M_%S')
format_video = f'{path_videos}/video_{time_format}.mp4'
out = cv2.VideoWriter(format_video, fourcc, video_fps, (video_width, video_height))

while True:
    start_time = time.time()
    ret, frame = cap.read()

    if not ret:
        print('There is no frame')
        break

    cv2.putText(frame, 'II-17', (230, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255), 5)

    end_time = time.time()
    fps = 30
    cv2.putText(frame, f'FPS:{fps}', (0, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 255), 1)
    time_format = datetime.now().strftime('%d-%m-%Y %H:%M:%S')
    cv2.putText(frame, f'Time: {time_format}', (0, 70), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 1)

    resized = cv2.resize(frame,(600, 600))

    cv2.imshow('Video', resized)

    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        screen_format = f'../my_images/screen_{counter}.png'
        cv2.imwrite(screen_format, frame)

        counter += 1

cap.release()
cv2.destroyAllWindows()














