import os
import cv2
import time
from datetime import datetime

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print('Мындай камера жок')
    exit()

path_images = '../images'
os.makedirs(path_images, exist_ok=True)
path_videos = '../videos'
os.makedirs(path_videos, exist_ok=True)

counter = 0

print('2 - for color gray')
print('3 - for color kontur')
print('4 - for размытие')

video_type = 1

video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
video_fps = float(cap.get(cv2.CAP_PROP_FPS))

if video_fps == 0:
    video_fps = 30.0

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
time_format = datetime.now().strftime('%d_%m_%Y_%H_%M_%S')
format_video = f'{path_videos}/video_{time_format}.mp4'
out = cv2.VideoWriter(format_video, fourcc, video_fps, (video_width, video_height))


while True:
    start_time = time.time()
    ret, frame = cap.read()


    if not ret:
        print('Camera is empty')
        break

    end_time = time.time()
    #fps = round(1 / (end_time - start_time))
    fps = 30
    cv2.putText(frame, f'FPS: {fps}', (0, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 1)

    if video_type == 2:
        new_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif video_type == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        new_frame = cv2.Canny(gray, 50, 100)
    elif video_type == 4:
        new_frame = cv2.GaussianBlur(frame, (35, 35), 0)
    else:
        new_frame = frame

    cv2.imshow('Frame', new_frame)
    out.write(new_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        screen_format = f'images/screen_{counter}.png'
        cv2.imwrite(screen_format, frame)


        counter += 1

    elif key == ord('2'):
        video_type = 2
    elif key == ord('3'):
        video_type = 3
    elif key == ord('4'):
        video_type = 4
    elif key == ord('1'):
        video_type = 1

cap.release()
cv2.destroyAllWindows()



