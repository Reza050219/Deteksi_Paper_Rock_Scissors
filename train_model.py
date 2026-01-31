import cv2
import numpy as np
import os
import pickle
from sklearn.neighbors import KNeighborsClassifier

# --- KONFIGURASI ---
DATASET_DIR = "my_dataset" 
MODEL_FILENAME = "knn_model.pkl"

def get_hu_moments(img):
    # Karena kita load pakai mode 0 (grayscale), gambar sudah 1 channel.
    # Kita threshold lagi sekedar memastikan biner murni (hitam pekat & putih bersih)
    _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    
    # Cari Kontur
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None
    
    cnt = max(contours, key=cv2.contourArea)
    
    # Hitung Moments
    moments = cv2.moments(cnt)
    # Hindari pembagian nol jika area terlalu kecil / noise
    if moments["m00"] == 0: 
        return None
    
    hu_moments = cv2.HuMoments(moments).flatten()
    
    # Log scale supaya angkanya lebih mudah dicerna oleh KNN
    # (Menggunakan logaritma agar range angka tidak terlalu jauh)
    hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments))
    
    return hu_moments

def train():
    print("Memulai proses pembelajaran (Training)...")
    data_features = []
    data_labels = []
    
    classes = ["rock", "paper", "scissors"]
    
    for label in classes:
        path = os.path.join(DATASET_DIR, label)
        if not os.path.exists(path):
            print(f"Folder tidak ditemukan: {path}. Jalankan data_collection.py dulu!")
            continue
            
        print(f"Mempelajari kelas: {label}...")
        
        # Cek isi folder
        files = os.listdir(path)
        if len(files) == 0:
            print(f"  Warning: Folder {label} kosong!")
            continue

        for file in files:
            img_path = os.path.join(path, file)
            
            # --- PERBAIKAN UTAMA ADA DISINI ---
            # Angka 0 artinya: Load sebagai GRAYSCALE (1 Channel)
            # Jangan biarkan kosong atau 1 (Color)
            img = cv2.imread(img_path, 0) 
            
            if img is not None:
                features = get_hu_moments(img)
                if features is not None:
                    data_features.append(features)
                    data_labels.append(label)

    if len(data_features) == 0:
        print("Error: Tidak ada data yang bisa dipelajari. Cek folder my_dataset!")
        return

    # Convert ke format NumPy
    X = np.array(data_features)
    y = np.array(data_labels)

    print(f"Total data valid dipelajari: {len(X)} sampel.")

    # --- PROSES MACHINE LEARNING (KNN) ---
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X, y)
    
    # Simpan Model ke file
    with open(MODEL_FILENAME, 'wb') as f:
        pickle.dump(knn, f)
        
    print(f"Pelatihan SUKSES! Model disimpan sebagai '{MODEL_FILENAME}'")

if __name__ == "__main__":
    train()