import cv2

cap = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


if not cap.isOpened():
    print('Камера ачылган жок')
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print('Camera id empty')
        break

    image_data = face_cascade.detectMultiScale(frame, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    for (x, y, w, h) in image_data:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0 , 255), 1)
        cv2.putText(frame, f'Face', (x, y - 10),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 255), 1)

    cv2.imshow('Frame', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()





































