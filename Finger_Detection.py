import cv2
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Finger tip and base landmark IDs
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_BASES = [2, 5, 9, 13, 17]
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

def get_raised_fingers(landmarks):
    raised = []

    # Thumb: compare tip x vs base x (horizontal check)
    if landmarks[4].x < landmarks[3].x:
        raised.append("Thumb")

    # Other fingers: compare tip y vs base y (vertical check)
    for i in range(1, 5):
        if landmarks[FINGER_TIPS[i]].y < landmarks[FINGER_BASES[i]].y:
            raised.append(FINGER_NAMES[i])

    return raised


cap = cv2.VideoCapture(0)
print("Starting webcam... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for mirror view
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    lines = ["No hand detected"]

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm = hand_landmarks.landmark
            raised = get_raised_fingers(lm)

            if raised:
                lines = [f"{f} Finger" for f in raised]
            else:
                lines = ["No fingers raised"]

    # Display each finger name on its own line
    for i, line in enumerate(lines):
        y = 40 + i * 35
        cv2.putText(frame, line, (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Finger Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()