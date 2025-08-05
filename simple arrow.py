import time
import cv2
import mediapipe as mp
import pyautogui
import math

cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw = mp.solutions.drawing_utils

cooldown = 0.5  # Cooldown time between key presses
last_press_time = 0

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    current_time = time.time()

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = hand_landmarks.landmark

            # Get hand orientation using z-coordinates
            wrist_z = landmarks[mp_hands.HandLandmark.WRIST].z
            index_mcp_z = landmarks[mp_hands.HandLandmark.INDEX_FINGER_MCP].z

            # Get thumb tip and index finger tip positions (for open/closed hand)
            thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            thumb_pos = (int(thumb_tip.x * img.shape[1]), int(thumb_tip.y * img.shape[0]))
            index_pos = (int(index_tip.x * img.shape[1]), int(index_tip.y * img.shape[0]))
            hand_open_distance = distance(thumb_pos, index_pos)

            if current_time - last_press_time > cooldown:
                # Detect front/back of hand
                if wrist_z < index_mcp_z:
                    pyautogui.press('right')
                    time.sleep(3)
                    print("👉 PALM FACING - RIGHT")
                    last_press_time = current_time
                else:
                    pyautogui.press('left')
                    print("👈 BACK OF HAND - LEFT")
                    last_press_time = current_time

                # Detect open/close hand
                if hand_open_distance > 60:
                    pyautogui.press('up')
                    print("🖐️ OPEN HAND -> UP")
                    last_press_time = current_time
                elif hand_open_distance < 40:
                    pyautogui.press('down')
                    print("✊ CLOSED HAND -> DOWN")
                    last_press_time = current_time

    cv2.imshow("Arrow Key Controller - Full Gesture", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
