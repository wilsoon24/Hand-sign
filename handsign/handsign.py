import cv2
import mediapipe as mp
from gtts import gTTS
import pygame
import os
import time
import threading
from queue import Queue

# === Inisialisasi Mediapipe ===
mpHands = mp.solutions.hands
hands = mpHands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

# === Inisialisasi pygame mixer ===
pygame.mixer.init()
sound_queue = Queue()

# === Worker pemutar suara ===
def sound_worker():
    while True:
        text = sound_queue.get()
        if text is None:
            break
        try:
            # Buat file mp3 unik agar tidak bentrok
            filename = f"temp_{int(time.time()*1000)}.mp3"
            tts = gTTS(text=text, lang='id')
            tts.save(filename)

            # Load dan play langsung pakai Sound object
            sound = pygame.mixer.Sound(filename)
            sound.play()

            # Tunggu sampai selesai
            time.sleep(sound.get_length())

        except Exception as e:
            print("Gagal memutar suara:", e)
        finally:
            if os.path.exists(filename):
                os.remove(filename)
        sound_queue.task_done()

# Jalankan thread pemutar suara
threading.Thread(target=sound_worker, daemon=True).start()

def speak(text):
    sound_queue.put(text)

# === Kamera ===
cap = cv2.VideoCapture(0)
last_word = ""
cooldown = 1.5
last_time = 0

while True:
    success, img = cap.read()
    if not success:
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    word = ""

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            lmList = []
            h, w, c = img.shape
            for id, lm in enumerate(handLms.landmark):
                lmList.append((int(lm.x * w), int(lm.y * h)))

            if lmList:
                tips = [4, 8, 12, 16, 20]
                fingers = []

                # Jempol
                if lmList[tips[0]][0] > lmList[tips[0] - 1][0]:
                    fingers.append(1)
                else:
                    fingers.append(0)

                # 4 jari lainnya
                for id in range(1, 5):
                    if lmList[tips[id]][1] < lmList[tips[id] - 2][1]:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                # Tentukan kata berdasarkan gesture
                if fingers == [1,1,1,1,1]:
                    word = "hi"
                elif fingers == [0,1,1,0,0]:
                    word = "nama"
                elif fingers == [0,1,0,0,0]:
                    word = "saya"
                elif fingers == [0,0,0,0,1]:
                    word = "gustav"
                elif fingers == [0,1,0,0,1]:
                    word = "terimakasih"
                elif fingers == [0,0,0,0,0]:
                    word = "hidup jokowi"

    # Jika gesture berubah atau cooldown habis
    if word != "" and (word != last_word or time.time() - last_time > cooldown):
        last_word = word
        last_time = time.time()
        print("Kata:", word)
        speak(word)

    if word != "":
        cv2.putText(img, word.upper(), (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

    cv2.imshow("Hand Sign Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
sound_queue.put(None)
