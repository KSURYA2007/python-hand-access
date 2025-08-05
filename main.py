import cv2
import mediapipe as mp
import pyautogui

# Initialize camera and MediaPipe
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw = mp.solutions.drawing_utils
screen_w, screen_h = pyautogui.size()

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # Flip for natural mirror view
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get landmarks
            landmarks = hand_landmarks.landmark

            # Index finger tip
            x = landmarks[8].x
            y = landmarks[8].y

            # Thumb tip (for pinch/click detection)
            thumb_x = landmarks[4].x
            thumb_y = landmarks[4].y

            # Convert to screen coordinates
            screen_x = int(screen_w * x)
            screen_y = int(screen_h * y)

            pyautogui.moveTo(screen_x, screen_y)

            # Check for pinch (distance between index tip and thumb tip)
            dist_x = abs(screen_x - int(screen_w * thumb_x))
            dist_y = abs(screen_y - int(screen_h * thumb_y))

            if dist_x < 40 and dist_y < 40:
                pyautogui.click()
                pyautogui.sleep(0.3)  # prevent multiple clicks

    cv2.imshow("Virtual Mouse", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
