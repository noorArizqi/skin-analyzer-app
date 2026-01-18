import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import joblib
import threading
import time
import os

# --- Konfigurasi ---
MODEL_PATH = "skin_model.pkl"
SVD_PATH = "svd.pkl"
CLASS_NAMES = ['AKIEC', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'VASC']

# --- Penjelasan Medis ---
CLASS_DESCRIPTIONS = {
    'AKIEC': "Actinic Keratoses (AKIEC): Lesi prakanker yang disebabkan oleh paparan sinar UV berlebihan. Sering muncul sebagai bercak kasar, bersisik, atau keropeng pada kulit yang terkena matahari.",
    'BCC': "Basal Cell Carcinoma (BCC): Jenis kanker kulit paling umum. Tumbuh lambat, jarang menyebar, tetapi bisa merusak jaringan sekitar jika tidak diobati. Biasanya muncul sebagai benjolan mengkilap atau luka yang tidak sembuh.",
    'BKL': "Benign Keratosis (BKL): Kelainan kulit jinak seperti tahi lalat, lentigo, atau keratosis seboroik. Tidak berbahaya, tapi kadang sulit dibedakan dari lesi ganas secara visual.",
    'DF': "Dermatofibroma (DF): Benjolan jinak akibat pertumbuhan berlebih sel fibroblas. Umumnya keras, coklat-kemerahan, dan sering muncul di kaki. Tidak berbahaya.",
    'MEL': "Melanoma (MEL): Kanker kulit paling berbahaya. Dapat menyebar cepat ke organ lain. Ciri-ciri: bentuk tidak simetris, warna tidak merata, diameter >6mm, batas tidak tegas.",
    'NV': "Melanocytic Nevi (NV): Tahi lalat biasa (nevus). Umumnya jinak, bulat/oval, warna coklat seragam, dan stabil sepanjang waktu.",
    'VASC': "Vascular Lesions (VASC): Kelainan pembuluh darah seperti angioma, hemangioma, atau purpura. Muncul sebagai bintik merah, ungu, atau biru akibat perdarahan atau pelebaran kapiler."
}

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# --- Muat model ---
try:
    clf = joblib.load(MODEL_PATH)
    svd = joblib.load(SVD_PATH)
except Exception as e:
    messagebox.showerror("Error", f"Gagal memuat model:\n{e}")
    exit()

# --- Bangun base_model MobileNetV2 ---
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

# --- Variabel Global ---
cap = None
is_capturing = False
current_frame = None
last_prediction = None

# --- Fungsi Prediksi ---
def predict_image(img_array):
    try:
        # Resize ke ukuran input model
        img_resized = cv2.resize(img_array, (224, 224))
        
        # Preprocess gambar
        x = img_resized.astype(np.float32)
        x = preprocess_input(x)
        x = np.expand_dims(x, axis=0)
        
        # Ekstraksi fitur
        feat = base_model.predict(x, verbose=0).flatten()
        
        # Reduksi dimensi
        feat_reduced = svd.transform([feat])
        
        # Prediksi
        pred_proba = clf.predict_proba(feat_reduced)[0]
        idx = np.argmax(pred_proba)
        result = CLASS_NAMES[idx]
        confidence = float(pred_proba[idx]) * 100
        
        return result, confidence, pred_proba, img_resized
    except Exception as e:
        messagebox.showerror("Error", f"Gagal menganalisis gambar:\n{e}")
        return None, None, None, None

# --- Fungsi Deteksi Area Lesi (Bounding Box Sederhana) ---
def detect_lesion_bbox(img_array):
    """Deteksi area lesi dengan thresholding warna"""
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Temukan kontur
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    
    # Ambil kontur terbesar
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Pastikan bounding box tidak terlalu kecil
    if w < 20 or h < 20:
        return None
        
    return (x, y, w, h)

# --- Fungsi Simpan Hasil ---
def save_result(original_img, bbox, result, confidence):
    try:
        # Buat folder hasil jika belum ada
        os.makedirs("hasil_prediksi", exist_ok=True)
        
        # Tambahkan bounding box ke gambar
        img_pil = Image.fromarray(original_img)
        draw = ImageDraw.Draw(img_pil)
        
        if bbox:
            x, y, w, h = bbox
            draw.rectangle([x, y, x+w, y+h], outline="red", width=3)
        
        # Simpan gambar
        timestamp = int(time.time())
        img_path = f"hasil_prediksi/prediksi_{timestamp}.png"
        img_pil.save(img_path)
        
        # Simpan teks — GUNAKAN ENCODING UTF-8!
        txt_path = f"hasil_prediksi/prediksi_{timestamp}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"Prediksi: {result}\n")
            f.write(f"Keyakinan: {confidence:.2f}%\n")
            f.write(f"Penjelasan: {CLASS_DESCRIPTIONS.get(result, 'Tidak tersedia')}\n")
            f.write("\n⚠️ DISCLAIMER MEDIS:\n")
            f.write("Hasil ini hanya untuk tujuan edukasi dan demonstrasi.\n")
            f.write("Ini BUKAN diagnosis medis resmi.\n")
            f.write("Konsultasikan ke dokter kulit untuk diagnosis yang akurat.")
        
        messagebox.showinfo("Sukses", f"Hasil disimpan di:\n{img_path}\n{txt_path}")
        return img_path
    except Exception as e:
        messagebox.showerror("Error", f"Gagal menyimpan hasil:\n{e}")
        return None

# --- Fungsi Upload Gambar ---
def upload_and_predict():
    global current_frame, last_prediction
    file_path = filedialog.askopenfilename(
        title="Pilih gambar lesi kulit",
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )
    if not file_path:
        return
    
    # Baca gambar
    img = cv2.imread(file_path)
    if img is None:
        messagebox.showerror("Error", "Gagal membaca gambar.")
        return
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Prediksi
    result, conf, pred_probs, img_resized = predict_image(img_rgb)
    if result is None:
        return
    
    # Deteksi bounding box
    bbox = detect_lesion_bbox(img_rgb)
    
    # Simpan hasil terakhir
    last_prediction = {
        'original_img': img_rgb,
        'bbox': bbox,
        'result': result,
        'confidence': conf,
        'pred_probs': pred_probs
    }
    
    # Tampilkan hasil
    display_result(result, conf, pred_probs, img_rgb, bbox)

# --- Fungsi Simpan Hasil (Tombol) ---
def save_result_button():
    global last_prediction
    if last_prediction is None:
        messagebox.showwarning("Peringatan", "Belum ada hasil prediksi untuk disimpan.")
        return
    
    save_result(
        last_prediction['original_img'],
        last_prediction['bbox'],
        last_prediction['result'],
        last_prediction['confidence']
    )

# --- Fungsi Aktifkan Kamera ---
def start_camera():
    global cap, is_capturing, current_frame
    if cap is not None:
        stop_camera()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Error", "Gagal membuka kamera.")
        cap = None
        return
    
    is_capturing = True
    current_frame = None
    
    # Mulai thread untuk capture frame
    threading.Thread(target=capture_frames, daemon=True).start()
    
    # Mulai update UI
    update_camera_display()

# --- Fungsi Capture Frame ---
def capture_frames():
    global current_frame
    while is_capturing and cap is not None:
        ret, frame = cap.read()
        if ret:
            current_frame = frame.copy()
        time.sleep(0.05)  # ~20 FPS

# --- Fungsi Update Display Kamera ---
def update_camera_display():
    global current_frame, last_prediction
    if is_capturing and current_frame is not None:
        # Tampilkan frame kamera
        img_rgb = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_thumb = img_pil.resize((320, 240))
        photo = ImageTk.PhotoImage(img_thumb)
        camera_label.config(image=photo)
        camera_label.image = photo
        
        # Prediksi real-time
        result, conf, pred_probs, img_resized = predict_image(img_rgb)
        if result is not None:
            bbox = detect_lesion_bbox(img_rgb)
            last_prediction = {
                'original_img': img_rgb,
                'bbox': bbox,
                'result': result,
                'confidence': conf,
                'pred_probs': pred_probs
            }
            display_result(result, conf, pred_probs, img_rgb, bbox)
    
    if is_capturing:
        root.after(100, update_camera_display)

# --- Fungsi Stop Kamera ---
def stop_camera():
    global cap, is_capturing
    is_capturing = False
    if cap is not None:
        cap.release()
        cap = None
    camera_label.config(image=None)
    result_label.config(text="Upload gambar atau aktifkan kamera")
    description_label.config(text="")
    disclaimer_label.config(text="")

# --- Fungsi Tampilkan Hasil ---
def display_result(result, confidence, probabilities, image, bbox=None):
    # Tampilkan teks hasil
    result_text = f"🔍 Prediksi: {result}\n📊 Keyakinan: {confidence:.2f}%"
    result_label.config(text=result_text)
    
    # Tampilkan penjelasan medis
    description = CLASS_DESCRIPTIONS.get(result, "Penjelasan tidak tersedia.")
    description_label.config(text=description, wraplength=350, justify="left")
    
    # Tampilkan disclaimer medis
    disclaimer = "⚠️ DISCLAIMER MEDIS:\nHasil ini hanya untuk tujuan edukasi dan demonstrasi. Ini BUKAN diagnosis medis resmi. Konsultasikan ke dokter kulit untuk diagnosis yang akurat."
    disclaimer_label.config(text=disclaimer, wraplength=350, justify="left")
    
    # Tampilkan bar chart probabilitas
    plot_probabilities(probabilities)

# --- Fungsi Plot Probabilitas ---
def plot_probabilities(probs):
    fig, ax = plt.subplots(figsize=(4, 2))
    bars = ax.bar(range(len(CLASS_NAMES)), probs, color='skyblue', edgecolor='black')
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    ax.set_ylim(0, 1)
    ax.set_title("Probabilitas Tiap Kelas")
    ax.grid(axis='y', alpha=0.3)
    
    # Highlight bar terbesar
    max_idx = np.argmax(probs)
    bars[max_idx].set_color('#14b8a6')
    
    # Hapus plot lama
    for widget in prob_frame.winfo_children():
        widget.destroy()
    
    # Tampilkan plot baru
    canvas = FigureCanvasTkAgg(fig, master=prob_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

# --- GUI Utama ---
root = tk.Tk()
root.title("Skin Analyzer AI - Real-Time Camera")
root.geometry("900x800")
root.resizable(False, False)

# Header
header = tk.Frame(root, bg="#f8fafc", height=80)
header.pack(fill=tk.X)
title = tk.Label(header, text="Skin Analyzer AI", font=("Arial", 20, "bold"), bg="#f8fafc", fg="#14b8a6")
title.pack(pady=10)
subtitle = tk.Label(header, text="Prototipe Model Ensemble Hibrida", font=("Arial", 12), bg="#f8fafc", fg="#6b7280")
subtitle.pack()

# Main Content
main_frame = tk.Frame(root)
main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

# Kolom Kiri: Kamera & Upload
left_frame = tk.Frame(main_frame)
left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10)

# Tombol Upload
upload_btn = tk.Button(left_frame, text="📁 Upload Gambar", command=upload_and_predict, font=("Arial", 12), bg="#14b8a6", fg="white", width=15)
upload_btn.pack(pady=5)

# Tombol Simpan Hasil
save_btn = tk.Button(left_frame, text="💾 Simpan Hasil", command=save_result_button, font=("Arial", 12), bg="#f59e0b", fg="white", width=15)
save_btn.pack(pady=5)

# Tombol Kamera
camera_btn_frame = tk.Frame(left_frame)
camera_btn_frame.pack(pady=5)
start_cam_btn = tk.Button(camera_btn_frame, text="🎥 Aktifkan Kamera", command=start_camera, font=("Arial", 12), bg="#6b7280", fg="white", width=15)
start_cam_btn.pack(side=tk.LEFT, padx=5)
stop_cam_btn = tk.Button(camera_btn_frame, text="🛑 Matikan Kamera", command=stop_camera, font=("Arial", 12), bg="#dc2626", fg="white", width=15)
stop_cam_btn.pack(side=tk.LEFT, padx=5)

# Preview Kamera
camera_label = tk.Label(left_frame, bg="#f8fafc", relief="solid", width=320, height=240)
camera_label.pack(pady=10)

# Kolom Kanan: Hasil & Probabilitas
right_frame = tk.Frame(main_frame)
right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10)

# Label Hasil
result_label = tk.Label(right_frame, text="Upload gambar atau aktifkan kamera", font=("Arial", 14), fg="#1e40af", justify="center", wraplength=300)
result_label.pack(pady=10)

# Label Penjelasan Medis
description_label = tk.Label(right_frame, text="", font=("Arial", 10), fg="#6b7280", bg="#f8fafc", wraplength=350, justify="left")
description_label.pack(pady=5)

# Label Disclaimer Medis
disclaimer_label = tk.Label(right_frame, text="", font=("Arial", 9), fg="#dc2626", bg="#f8fafc", wraplength=350, justify="left")
disclaimer_label.pack(pady=5)

# Frame untuk Bar Chart
prob_frame = tk.Frame(right_frame, bg="white", relief="sunken", borderwidth=1)
prob_frame.pack(fill=tk.BOTH, expand=True, pady=10)

# Footer
footer = tk.Label(root, text="© 2025 Prototipe Aplikasi CNN. Dibuat untuk tujuan demonstrasi.", font=("Arial", 9), fg="gray")
footer.pack(side="bottom", pady=5)

# Jalankan GUI
root.mainloop()