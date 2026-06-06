import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score
import os

# TensorFlow kütüphaneleri
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Çıktıları kaydetmek için outputs klasörünü otomatik oluşturalım
os.makedirs("../outputs", exist_ok=True)

print("1. Veri seti UCI'dan yükleniyor...")
cdc_diabetes_health_indicators = fetch_ucirepo(id=891) 

X = cdc_diabetes_health_indicators.data.features
y = cdc_diabetes_health_indicators.data.targets

print(f"Veri başarıyla yüklendi! Toplam Örnek: {X.shape[0]}, Özellik Sayısı: {X.shape[1]}")

# 2. Veriyi Bölme (%70 Eğitim, %15 Doğrulama, %15 Test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print("\nVeri Seti Bölünme Sonuçları:")
print(f"Eğitim Seti (Train): {X_train.shape}")
print(f"Doğrulama Seti (Val): {X_val.shape}")
print(f"Test Seti (Test): {X_test.shape}")

# 3. Ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# 4. 1D CNN İçin Boyut Dönüştürme (3D yapıyoruz)
X_train_cnn = np.expand_dims(X_train_scaled, axis=-1)
X_val_cnn = np.expand_dims(X_val_scaled, axis=-1)
X_test_cnn = np.expand_dims(X_test_scaled, axis=-1)

# Sınıf Dengesizliği İçin Class Weight Hesaplama
target_col = y.columns[0]
y_train_flat = y_train[target_col].values
classes = np.unique(y_train_flat)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train_flat)
class_weights = dict(zip(classes, weights))
print(f"\nHesaplanan Sınıf Ağırlıkları (Class Weights): {class_weights}")

# --- AŞAMA 3: 1D CNN MODEL MİMARİSİ ---
print("\n1D CNN Modeli inşa ediliyor...")

model = Sequential([
    Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(X_train_cnn.shape[1], 1)),
    MaxPooling1D(pool_size=2),
    
    Conv1D(filters=64, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    
    Flatten(),
    
    Dense(64, activation='relu'),
    Dropout(0.3),
    
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', 
              loss='binary_crossentropy', 
              metrics=['accuracy', tf.keras.metrics.Recall(name='sensitivity')])

model.summary()

# --- AŞAMA 3.2: MODELİN EĞİTİLMESİ ---
print("\nModel eğitimi başlıyor...")
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train_cnn, y_train_flat,
    epochs=20,
    batch_size=128,
    validation_data=(X_val_cnn, y_val.values),
    class_weight=class_weights,
    callbacks=[early_stop],
    verbose=1
)

print("\nModel Eğitimi Tamamlandı!")

# --- AŞAMA 4: TEST VERİSİ İLE DEĞERLENDİRME ---
print("\n--- AŞAMA 4: TEST VERİSİ İLE DEĞERLENDİRME ---")

# 1. Test seti üzerinde tahmin üretme
y_pred_prob = model.predict(X_test_cnn)
y_pred = (y_pred_prob > 0.5).astype(int)
y_test_flat = y_test.values.flatten()

# 2. Karışıklık Matrisi Elemanlarını Çıkarma
cm = confusion_matrix(y_test_flat, y_pred)
tn, fp, fn, tp = cm.ravel()

# 3. İstenen Yaygın Değerlendirme Ölçütlerinin Hesaplanması
accuracy = accuracy_score(y_test_flat, y_pred)
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
f_measure = f1_score(y_test_flat, y_pred)

print("\n================ ÖDEV METRİKLERİ ================")
print(f"Accuracy (Doğruluk)     : %{accuracy*100:.2f}")
print(f"Sensitivity (Duyarlılık): %{sensitivity*100:.2f}")
print(f"Specificity (Özgüllük)  : %{specificity*100:.2f}")
print(f"F-measure (F1-Skor)     : %{f_measure*100:.2f}")
print("=================================================\n")

# 4. GÖRSELLEŞTİRME: Eğitim Geçmişi Grafikleri
plt.figure(figsize=(12, 5))

# Loss Grafiği
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Eğitim Kaybı (Train Loss)')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı (Val Loss)')
plt.title('Model Kayıp (Loss) Eğrisi')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Sensitivity Grafiği
plt.subplot(1, 2, 2)
plt.plot(history.history['sensitivity'], label='Eğitim Duyarlılığı (Train Sensitivity)')
plt.plot(history.history['val_sensitivity'], label='Doğrulama Duyarlılığı (Val Sensitivity)')
plt.title('Model Duyarlılık (Sensitivity) Eğrisi')
plt.xlabel('Epoch')
plt.ylabel('Sensitivity')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('../outputs/loss_sensitivity_curves.png', dpi=300)
plt.show()

# 5. GÖRSELLEŞTİRME: Karmaşıklık Matrisi (Confusion Matrix)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Sağlıklı (0)', 'Diyabet (1)'], 
            yticklabels=['Sağlıklı (0)', 'Diyabet (1)'])
plt.title('Karmaşıklık Matrisi (Confusion Matrix)')
plt.ylabel('Gerçek Sınıf')
plt.xlabel('Tahmin Edilen Sınıf')
plt.tight_layout()
plt.savefig('../outputs/confusion_matrix.png', dpi=300)
plt.show()

print("\nGrafikler 'outputs/' klasörüne başarıyla kaydedildi!")