import cv2
import time
from datetime import datetime

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print('Мындай камера жок')
    exit()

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

    cv2.imshow('Frame', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        time_format = datetime.now().strftime('%d_%m_%Y_%H_%M_%S')
        screen_format = f'scree_{time_format}.png'
        cv2.imwrite(screen_format, frame)

cap.release()
cv2.destroyAllWindows()



