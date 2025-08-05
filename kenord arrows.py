import time
import cv2
import mediapipe as mp
import pyautogui

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()
prev_x, prev_y = 0, 0
threshold = 50  # Minimum movement in pixels to trigger arrow key press

cooldown = 0.5  # Cooldown time in seconds
last_press_time = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)  # Mirror image for natural interaction
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    current_time = time.time()

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            x_sum = sum([lm.x for lm in hand_landmarks.landmark])
            y_sum = sum([lm.y for lm in hand_landmarks.landmark])
            count = len(hand_landmarks.landmark)

            avg_x = x_sum / count
            avg_y = y_sum / count

            curr_x = int(avg_x * screen_w)
            curr_y = int(avg_y * screen_h)

            dx = curr_x - prev_x
            dy = curr_y - prev_y

            # Only allow key press if cooldown period has passed
            if current_time - last_press_time > cooldown:
                if abs(dx) > threshold:
                    if dx > 0:
                        pyautogui.press('right')
                        print("➡️ RIGHT")
                    else:
                        pyautogui.press('left')
                        print("⬅️ LEFT")
                    last_press_time = current_time

                elif abs(dy) > threshold:
                    if dy > 0:
                        pyautogui.press('down')
                        print("⬇️ DOWN")
                    else:
                        pyautogui.press('up')
                        print("⬆️ UP")
                    last_press_time = current_time

            prev_x, prev_y = curr_x, curr_y

    cv2.imshow("Arrow Key Controller - Whole Hand", img)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key to exit
        break

cap.release()
cv2.destroyAllWindows()
