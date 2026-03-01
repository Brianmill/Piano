import cv2
import mediapipe as mp
import fluidsynth
import os
import sys


# --- CONFIGURATION ---
# SoundFont should be in the same folder as this script
SF2_FILE = "FluidR3_GM.sf2"

old_positions = {
    "Left": None,
    "Right": None
}

threshold = 0.065

def setup_synth():
    try:
        # On Mac, FluidSynth is usually in the system path after 'brew install'
        fs = fluidsynth.Synth()
        
        # 'coreaudio' is the native high-performance driver for macOS
        fs.start(driver='coreaudio') 
        
        # Get path to SoundFont relative to script
        sf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), SF2_FILE)
        
        if not os.path.exists(sf_path):
            print(f"⚠️ SoundFont not found at {sf_path}. Searching common locations...")
            # Common Homebrew location for default SoundFonts if you have them
            alt_path = "/usr/local/share/soundfonts/default.sf2"
            sf_path = alt_path if os.path.exists(alt_path) else sf_path


        sfid = fs.sfload(sf_path)
        fs.program_select(0, sfid, 0, 0) 
        return fs
    except Exception as e:
        print(f"\n[SYNTH ERROR] {e}")
        print("Make sure you ran 'brew install fluidsynth' in Terminal.")
        sys.exit(1)


# --- INITIALIZATION ---
fs = setup_synth()
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


# MIDI mapping (Middle C = 60)
midi_notes = [
    60, 62, 64, 65, 67, 69, 71,  
    72, 74, 76, 77, 79, 81, 83,  
    84, 86, 88, 89, 91, 93, 95,  
    96, 98, 100, 101, 103, 105, 107, 108, 110
]

NOTE_NAMES = [
    "C","D","E","F","G","A","B",
]

cap = cv2.VideoCapture(0)
previous_active_keys = set()


with mp_hands.Hands(min_detection_confidence=0.7, 
                    min_tracking_confidence=0.5, 
                    max_num_hands=2) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        num_keys = 30
        key_width = w // num_keys
        key_height = 250
        vertical_offset = int(h * 0.15)
        keys = [(i * key_width, h - key_height - vertical_offset, (i + 1) * key_width, h - vertical_offset) for i in range(num_keys)]
        active_keys = set()
        all_fingertips = []
        tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
        pressed_fingers = []
        
        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):

                hand_label = handedness.classification[0].label

                # --- Get new fingertip Y positions ---
                new_positions = [hand_landmarks.landmark[i].y for i in tip_ids]

                # --- Detect downward movement ---
                if old_positions[hand_label] is not None:
                    for i, (o, n) in enumerate(zip(old_positions[hand_label], new_positions)):
                        if (n - o) > threshold:  # downward movement only
                            pressed_fingers.append(tip_ids[i])

                # Update stored positions
                old_positions[hand_label] = new_positions.copy()

                # --- Collect fingertip positions + detect key hits ---
                for idx in tip_ids:
                    finger_tip = hand_landmarks.landmark[idx]
                    fx = int(finger_tip.x * w)
                    fy = int(finger_tip.y * h)

                    all_fingertips.append((fx, fy))

                    for i, (x1, y1, x2, y2) in enumerate(keys):
                        if x1 < fx < x2 and y1 < fy < y2:
                            active_keys.add(i)
                
                
                #for idx in pressed_fingers:
                    #finger_tip = hand_landmarks.landmark[idx]
                    #fx = int(finger_tip.x * w)
                    #fy = int(finger_tip.y * h)
                    #for i, (x1, y1, x2, y2) in enumerate(keys):
                        #if x1 < fx < x2 and y1 < fy < y2:
                            #active_keys.add(i)

            # Draw piano
            for i in range(num_keys):
                x1 = i * key_width
                y1 = h - key_height - vertical_offset
                y2 = h - vertical_offset
                color = (0, 255, 0) if i in active_keys else (255, 255, 255)

                cv2.rectangle(frame, (x1, y1), (x1 + key_width, y2), color, -1)
                cv2.rectangle(frame, (x1, y1), (x1 + key_width, y2), (255, 0, 0), 1)

                note_index = i % len(NOTE_NAMES) 
                label = NOTE_NAMES[note_index] 
                # Center the text 
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 2.2, 4)[0] 
                tx = x1 + (key_width - text_size[0]) // 2 
                cv2.putText(frame, label, (tx, h - vertical_offset - (key_height // 2) + 20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 4)

            # Draw fingertip circles (always on top)
            for (fx, fy) in all_fingertips:
                cv2.circle(frame, (fx, fy), 10, (0, 0, 255), -1)

                # Audio Logic
                for k in (active_keys - previous_active_keys):
                    if k < len(midi_notes):
                        fs.noteon(0, midi_notes[k], 100)
                for k in (previous_active_keys - active_keys):
                    if k < len(midi_notes):
                        fs.noteoff(0, midi_notes[k])


                previous_active_keys = active_keys.copy()

        else:
            old_positions["Left"] = None  # Reset if no hands are detected
            old_positions["Right"] = None

        cv2.imshow("Virtual Piano - Mac Edition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()
fs.delete()
