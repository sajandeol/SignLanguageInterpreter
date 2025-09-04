import os
import pickle

import mediapipe as mp
import cv2
import matplotlib.pyplot as plt


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

DATA_DIR = './data'

data = []
labels = []
for dir_ in os.listdir(DATA_DIR):
    dir_path = os.path.join(DATA_DIR, dir_)
    
    # Skip if not a directory
    if not os.path.isdir(dir_path):
        continue
        
    # Get list of image files in the directory
    img_files = [f for f in os.listdir(dir_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    # Skip empty directories
    if not img_files:
        print(f"Warning: Directory {dir_} is empty, skipping...")
        continue
    
    print(f"Processing directory: {dir_} with {len(img_files)} images")
    
    for img_path in img_files:
        data_aux = []

        x_ = []
        y_ = []

        img = cv2.imread(os.path.join(dir_path, img_path))
        
        # Check if image was loaded successfully
        if img is None:
            print(f"Warning: Could not load image {img_path}, skipping...")
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.process(img_rgb)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y

                    x_.append(x)
                    y_.append(y)

                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))

            data.append(data_aux)
            labels.append(dir_)
        else:
            print(f"Warning: No hand landmarks detected in {img_path}")

print(f"Dataset created successfully!")
print(f"Total samples: {len(data)}")
print(f"Labels: {set(labels)}")

# Only save if we have data
if data:
    f = open('data.pickle', 'wb')
    pickle.dump({'data': data, 'labels': labels}, f)
    f.close()
    print("Data saved to data.pickle")
else:
    print("No data to save. Please ensure you have images with hand landmarks in your data directories.")
