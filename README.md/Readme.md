# CNN Tabanlı Diyabet Tahmini (CDC Diabetes Health Indicators)

Bu proje, **BTÜ BLM463 Veri Madenciliğine Giriş** dersi dönem projesi kapsamında geliştirilmiştir. Çalışmada, bireylerin klinik göstergeleri ve günlük yaşam alışkanlıkları üzerinden diyabet hastalığı riskini erken aşamada tahmin edebilecek **1D CNN (Bir Boyutlu Evrişimli Sinir Ağları)** mimarisi uçtan uca tasarlanmış, eğitilmiş ve test edilmiştir.

## 🚀 Proje Özellikleri & Yaklaşım
- **Dinamik Veri Erişimi:** Veri seti yerel bir CSV dosyası yerine, modern mühendislik pratiklerine uygun olarak `ucimlrepo` kütüphanesi vasıtasıyla UCI sunucularından doğrudan ve dinamik olarak çekilmektedir.
- **Sınıf Dengesizliği Çözümü:** Veri setindeki ~1:6 oranındaki ciddi sınıf dengesizliği (Class Imbalance) problemi, Scikit-learn kullanılarak hesaplanan **Matematiksel Sınıf Ağırlıklandırması (Class Weights)** yöntemiyle çözülmüştür.
- **Erken Durdurma (EarlyStopping):** Modelin eğitim setine aşırı uyum sağlamasını (overfitting) engellemek amacıyla `Validation Loss` takibi yapılmış ve model optimizasyonu en başarılı epoch ağırlıklarıyla sınırlandırılmıştır.

## 🛠️ Kullanılan Teknolojiler ve Sürümleri
Projenin sorunsuz çalıştırılabilmesi için kullanılan temel kütüphaneler ve sürümleri aşağıdadır:

| Araç / Kütüphane | Sürüm | Kullanım Amacı |
| :--- | :---: | :--- |
| **Python** | 3.9.6 | Projenin uçtan uca yazıldığı temel dil |
| **TensorFlow / Keras** | 2.15.0 | 1D CNN mimarisinin kurulması ve model eğitimi |
| **scikit-learn** | 1.3.0 | Veri bölme (Stratify), ölçekleme ve Class Weight hesaplama |
| **ucimlrepo** | 0.0.7 | UCI ML Repository sunucularından verinin güvenli çekilmesi |
| **pandas** | 2.1.1 | Veri setinin manipülasyonu ve incelenmesi |
| **numpy** | 1.24.3 | Verinin 1D CNN için 3 Boyutlu tensör yapısına dönüştürülmesi |
| **matplotlib / seaborn**| 3.8.0 / 0.13.0 | Kayıp/Duyarlılık eğrilerinin ve Karmaşıklık Matrisinin çizimi |

## 📊 Model Mimarisi
Tasarlanan derin öğrenme modeli toplam **18.753 eğitilebilir parametreye** sahiptir:
1. **Conv1D** (32 Filtre, Kernel Size: 3, ReLU)
2. **MaxPooling1D** (Pool Size: 2)
3. **Conv1D** (64 Filtre, Kernel Size: 3, ReLU)
4. **MaxPooling1D** (Pool Size: 2)
5. **Flatten** (Çok boyutlu haritayı 192 elemanlı vektöre dönüştürme)
6. **Dense** (64 Nöron, ReLU) + **Dropout (%30)**
7. **Dense - Çıkış Katmanı** (1 Nöron, Sigmoid)

## 📈 Elde Edilen Sonuçlar (Test Seti Performansı)
Model, eğitim esnasında hiç görmediği ve tarafsız kalan test seti (%15 - 38.052 satır) üzerinde test edilmiş ve aşağıdaki metrikler elde edilmiştir:

- **Accuracy (Doğruluk):** `%72.54`
- **Sensitivity (Duyarlılık / Recall):** `%75.33` *(Medikal projelerde en kritik metrik)*
- **Specificity (Özgüllük):** `%72.09`
- **F-measure (F1-Skor):** `%43.33`

### 🔍 Literatür Karşılaştırması
Geliştirilen bu model, aynı veri setini kullanan literatürdeki akademik çalışmalarla kıyaslandığında özellikle **Sensitivity (Duyarlılık)** tarafında büyük bir başarı göstermiştir:
- **Geleneksel ML (IEEE Access):** Doğruluk %74.8 | Duyarlılık: `%21.3` (Sınıf dengesizliği çözülmediği için hastaları kaçırmıştır)
- **Standart MLP (Journal of Medical Systems):** Doğruluk %73.2 | Duyarlılık: `%68.4`
- **Bu Proje (1D CNN + Class Weight):** Doğruluk %72.54 | Duyarlılık: **`%75.33`**

---
## 👤 Geliştirici
- **Adı Soyadı:** Ertuğrul ÇAPAN
- **Öğrenci Numarası:** 22360859073
- **E-posta:** ertugrulcpn@gmail.com