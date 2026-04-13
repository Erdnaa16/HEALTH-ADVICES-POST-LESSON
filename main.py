import cv2
import mediapipe as mp

# Initialize Mediapipe Hand Tracking
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Health Questions Data
questions = [
    {"q": "I have a high body temperature. What is it?", "L": "Fever", "R": "Cold", "correct": "L"},
    {"q": "My throat is sore and I'm making noise.", "L": "Headache", "R": "Cough", "correct": "R"},
    {"q": "My mouth hurts when I eat.", "L": "Toothache", "R": "Stomachache", "correct": "L"},
    {"q": "My belly feels painful.", "L": "Cold", "R": "Stomachache", "correct": "R"}
]

def run_game():
    cap = cv2.VideoCapture(0)
    current_q = 0
    score = 0
    feedback = ""
    cooldown = 0  # Prevents rapid-fire selections

    while cap.isOpened():
        success, img = cap.read()
        if not success: break
        
        img = cv2.flip(img, 1) # Mirror for natural movement
        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # UI Overlay
        cv2.rectangle(img, (0, 0), (w, 80), (255, 255, 255), -1) # Header
        if current_q < len(questions):
            q_data = questions[current_q]
            cv2.putText(img, q_data["q"], (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            # Draw Buttons
            cv2.rectangle(img, (50, 400), (250, 470), (200, 0, 0), 2) # Left
            cv2.putText(img, f"LEFT: {q_data['L']}", (60, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0), 2)
            
            cv2.rectangle(img, (w-250, 400), (w-50, 470), (0, 0, 200), 2) # Right
            cv2.putText(img, f"RIGHT: {q_data['R']}", (w-240, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
        else:
            cv2.putText(img, f"Finished! Score: {score}/{len(questions)}", (w//4, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        # Hand Detection Logic
        if results.multi_hand_landmarks and current_q < len(questions) and cooldown == 0:
            for hand_lms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)
                
                # Get Index Finger Tip position (Landmark 8)
                index_pos = hand_lms.landmark[8]
                cx, cy = int(index_pos.x * w), int(index_pos.y * h)
                
                # Highlight the pointer
                cv2.circle(img, (cx, cy), 15, (0, 255, 255), -1)

                # Check Selection
                choice = None
                if cx < 250 and 400 < cy < 470: # Left Zone
                    choice = "L"
                elif cx > w-250 and 400 < cy < 470: # Right Zone
                    choice = "R"

                if choice:
                    if choice == q_data["correct"]:
                        score += 1
                        feedback = "Correct!"
                    else:
                        feedback = "Wrong!"
                    
                    current_q += 1
                    cooldown = 30 # Wait ~1 second before next question

        if cooldown > 0:
            cooldown -= 1
            cv2.putText(img, feedback, (w//2 - 50, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)

        cv2.imshow("Health Movement Detector", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_game()
