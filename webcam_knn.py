import cv2
import numpy as np
import pickle

# Load Model yang sudah dilatih
try:
    with open("knn_model.pkl", 'rb') as f:
        knn = pickle.load(f)
    print("Model KNN berhasil dimuat!")
except:
    print("Error: Jalankan train_model.py dulu!")
    exit()

def get_hu_moments_realtime(roi_binary):
    """Versi ekstraksi fitur untuk webcam"""
    contours, _ = cv2.findContours(roi_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None, None
    
    cnt = max(contours, key=cv2.contourArea)
    
    # Filter noise kecil (tetap gunakan ambang batas luas kontur)
    if cv2.contourArea(cnt) < 2000:
        return None, None
        
    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments).flatten()
    # Log transformation
    hu = -np.sign(hu) * np.log10(np.abs(hu))
    
    return hu, cnt

def run_webcam():
    cap = cv2.VideoCapture(0)
    
    # --- KONFIGURASI WARNA (Sesuai dengan data_collection.py) ---
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        
        # ROI (Area Kotak Hijau)
        cv2.rectangle(frame, (350, 50), (650, 350), (0, 255, 0), 2)
        roi = frame[50:350, 350:650]
        
        # 1. Preprocessing (DISAMAKAN DENGAN DATA_COLLECTION.PY)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Filter Halus (Identik dengan data_collection.py)
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=2) # <--- Ditambahkan agar sama
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        # 2. Prediksi dengan KNN
        features, cnt = get_hu_moments_realtime(mask)
        
        label = "Menunggu..."
        color = (0, 255, 255) # Kuning
        
        if features is not None:
            prediction = knn.predict(features.reshape(1, -1))
            label = prediction[0] 
            
            # Visualisasi Kontur
            cv2.drawContours(roi, [cnt], -1, (0, 0, 255), 2)
            
            if label == 'rock': color = (0, 0, 255)      # Merah
            elif label == 'paper': color = (0, 255, 0)   # Hijau
            elif label == 'scissors': color = (255, 0, 0)# Biru

        # Tampilkan Teks Hasil
        cv2.putText(roi, label.upper(), (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, color, 2, cv2.LINE_AA)
        
        cv2.imshow("Webcam KNN", frame)
        cv2.imshow("Mask (Sama dengan Koleksi Data)", mask) 
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_webcam()