import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)

with mp_hands.Hands(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        image = frame.copy()
        h, w, _ = image.shape

        # Define piano key boxes
        num_keys = 30
        key_width = w // num_keys
        key_height = 150
        keys = []

        for i in range(num_keys):
            x1 = i * key_width
            y1 = h - key_height
            x2 = x1 + key_width
            y2 = h
            keys.append((x1, y1, x2, y2))

        active_key = -1

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            # Get index fingertip (landmark 8)
            index_tip = hand_landmarks.landmark[8]
            finger_x = int(index_tip.x * w)
            finger_y = int(index_tip.y * h)

            # Draw fingertip
            cv2.circle(image, (finger_x, finger_y), 10, (0, 255, 0), -1)

            # Check if fingertip is inside any key
            for i, (x1, y1, x2, y2) in enumerate(keys):
                if x1 < finger_x < x2 and y1 < finger_y < y2:
                    active_key = i

        # Draw piano keys
        for i, (x1, y1, x2, y2) in enumerate(keys):
            if i == active_key:
                color = (0, 255, 0)  # Green when pressed
            else:
                color = (255, 255, 255)  # White default

            cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 2)

        cv2.imshow("Virtual Piano", image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()