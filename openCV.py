import cv2
import mediapipe as mp
import musicalbeeps


# 🎵 Initialize musicalbeeps player
player = musicalbeeps.Player(volume=0.3, mute_output=False)

old_positions = None
threshold = 0.1

# Map 30 visual keys → notes
notes = [
    "C4","D4","E4","F4","G4","A4","B4",
    "C5","D5","E5","F5","G5","A5","B5",
    "C6","D6","E6","F6","G6","A6","B6",
    "C7","D7","E7","F7","G7","A7","B7",
    "C8","D8"
]

def detect_press(old_position, new_position, threshold):

    moved = []
    if old_position is None:
        return [False] * len(new_position)  # No movement if we have no previous data
    for o, n in zip(old_position, new_position):
        if abs(o - n) > threshold:
            moved.append(True)
        else:
            moved.append(False)
    return moved
            

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


cap = cv2.VideoCapture(0)


previous_active_keys = set()


with mp_hands.Hands(min_detection_confidence=0.7,
                    min_tracking_confidence=0.5,
                    max_num_hands=4) as hands:


    while True:
        ret, frame = cap.read()
        if not ret:
            break


        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)


        image = frame.copy()
        h, w, _ = image.shape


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


        active_keys = set()


        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:


                mp_drawing.draw_landmarks(
                    image, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )


                finger_indices = [4, 8, 12, 16, 20]

                new_positions = [hand_landmarks.landmark[i].y for i in finger_indices]
                movements = detect_press(old_positions, new_positions, threshold)

                for i, moved in enumerate(movements):
                    if moved:
                        print(f"Finger {finger_indices[i]} moved!")

                 # Update old_positions for next frame
                old_positions = new_positions.copy()

                for idx in finger_indices:
                    finger_tip = hand_landmarks.landmark[idx]
                    finger_x = int(finger_tip.x * w)
                    finger_y = int(finger_tip.y * h)

                    cv2.circle(image, (finger_x, finger_y), 10, (0, 255, 0), -1)


                    for i, (x1, y1, x2, y2) in enumerate(keys):
                        if x1 < finger_x < x2 and y1 < finger_y < y2:
                            active_keys.add(i)

        else:
            # No hand detected — reset old_positions if needed
            old_positions = None

        # 🎵 Play only newly pressed keys
        new_keys = active_keys - previous_active_keys


        for key in new_keys:
            if key < len(notes):
                player.play_note(notes[key], 0.5)


        previous_active_keys = active_keys.copy()


        # Draw piano keys
        for i, (x1, y1, x2, y2) in enumerate(keys):
            if i in active_keys:
                color = (0, 255, 0)
            else:
                color = (255, 255, 255)


            cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 2)

            # Draw letter in center
            letter = notes[i][0]  # example
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            thickness = 2

            # Calculate position to roughly center the text
            text_size = cv2.getTextSize(letter, font, font_scale, thickness)[0]
            text_x = x1 + (x2 - x1 - text_size[0]) // 2
            text_y = y1 + (y2 - y1 + text_size[1]) // 2

            cv2.putText(image, letter, (text_x, text_y), font, font_scale, (0, 0, 0), thickness)


        cv2.imshow("Virtual Piano", image)


        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()