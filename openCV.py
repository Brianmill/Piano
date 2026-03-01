import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)

with mp_hands.Hands(min_detection_confidence=0.7,
                    min_tracking_confidence=0.5, max_num_hands=2) as hands:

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

        active_keys = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                finger_locations = []

                # Get pinky fingertip (landmark 20)
                finger_tip = hand_landmarks.landmark[20]
                finger_x = int(finger_tip.x * w)
                finger_y = int(finger_tip.y * h)
                finger_locations.append((finger_x, finger_y))

                # Get ring fingertip (landmark 16)
                finger_tip = hand_landmarks.landmark[16]
                finger_x = int(finger_tip.x * w)
                finger_y = int(finger_tip.y * h)
                finger_locations.append((finger_x, finger_y))

                # Get middle fingertip (landmark 12)
                finger_tip = hand_landmarks.landmark[12]
                finger_x = int(finger_tip.x * w)
                finger_y = int(finger_tip.y * h)
                finger_locations.append((finger_x, finger_y))

                # Get index fingertip (landmark 8)
                finger_tip = hand_landmarks.landmark[8]
                finger_x = int(finger_tip.x * w)
                finger_y = int(finger_tip.y * h)
                finger_locations.append((finger_x, finger_y))

                # Get thumb fingertip (landmark 4)
                finger_tip = hand_landmarks.landmark[4]
                finger_x = int(finger_tip.x * w)
                finger_y = int(finger_tip.y * h)
                finger_locations.append((finger_x, finger_y))

                # Draw fingertip
                for (finger_x, finger_y) in finger_locations:
                    cv2.circle(image, (finger_x, finger_y), 10, (0, 255, 0), -1)

                # Check if fingertip is inside any key
                for i, (x1, y1, x2, y2) in enumerate(keys):
                    for (finger_x, finger_y) in finger_locations:
                        if x1 < finger_x < x2 and y1 < finger_y < y2:
                            active_keys.append(i)

        # Draw piano keys
        for i, (x1, y1, x2, y2) in enumerate(keys):
            if i in active_keys:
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