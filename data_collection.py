import cv2
import os
import numpy as np

# --- KONFIGURASI ---
DATA_DIR = "my_dataset"
CLASSES = ["rock", "paper", "scissors"]
SAMPLES_PER_CLASS = 30  # Target tambahan foto per sesi

# Buat folder
for label in CLASSES:
    path = os.path.join(DATA_DIR, label)
    os.makedirs(path, exist_ok=True)

def collect_data():
    cap = cv2.VideoCapture(0)
    
    # Nilai HSV (Sesuaikan dengan kalibrasi Anda)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    current_class_index = 0
    is_collecting = False
    
    # --- LOGIKA BARU: HITUNG FILE YANG SUDAH ADA ---
    # Kita cek dulu di folder saat ini sudah ada berapa file?
    current_label = CLASSES[current_class_index]
    current_path = os.path.join(DATA_DIR, current_label)
    # Hitung jumlah file png yang sudah ada
    existing_files = len([name for name in os.listdir(current_path) if name.endswith('.png')])
    
    counter = existing_files # Mulai counter dari jumlah file terakhir
    target_count = counter + SAMPLES_PER_CLASS # Targetnya nambah 30 dari posisi sekarang

    print(f"--- KELAS: {current_label.upper()} ---")
    print(f"Sudah ada data: {existing_files} foto.")
    print(f"Akan mengambil sampai: {target_count} foto.")
    print("Tekan 'SPACE' untuk mulai. Tekan 'n' untuk lanjut kelas lain.")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        
        # ROI
        cv2.rectangle(frame, (350, 50), (650, 350), (0, 255, 0), 2)
        roi = frame[50:350, 350:650]
        
        # Preprocessing
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Filter Halus
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        # Tampilkan Info
        cv2.putText(frame, f"Target: {CLASSES[current_class_index].upper()}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        # Tampilkan progress: (File saat ini) / (Target berhenti)
        cv2.putText(frame, f"Count: {counter}/{target_count}", (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # Logika Simpan
        if is_collecting and counter < target_count:
            save_path = os.path.join(DATA_DIR, CLASSES[current_class_index], f"{counter}.png")
            cv2.imwrite(save_path, mask)
            counter += 1
            cv2.putText(frame, "REC...", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        elif counter >= target_count and is_collecting:
            is_collecting = False
            cv2.putText(frame, "SELESAI SESI INI! Tekan 'n'", (10, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Kamera", frame)
        cv2.imshow("Mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' ') and not is_collecting:
            is_collecting = True
        elif key == ord('n'):
            # Pindah ke kelas berikutnya
            if current_class_index < len(CLASSES) - 1:
                current_class_index += 1
                is_collecting = False
                
                # --- UPDATE COUNTER UNTUK KELAS BARU ---
                current_label = CLASSES[current_class_index]
                current_path = os.path.join(DATA_DIR, current_label)
                existing_files = len([name for name in os.listdir(current_path) if name.endswith('.png')])
                counter = existing_files
                target_count = counter + SAMPLES_PER_CLASS
                
                print(f"--- GANTI KE: {current_label.upper()} ---")
                print(f"Mulai dari index: {counter}")
            else:
                print("Selesai semua kelas. Tekan 'q'.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    collect_data()