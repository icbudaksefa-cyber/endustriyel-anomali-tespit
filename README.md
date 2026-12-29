# Endüstriyel Anomali Tespit Sistemi

Fabrika makinelerinin normal çalışma davranışını öğrenen ve olası arızaları yeniden oluşturma hatası üzerinden tespit eden Autoencoder tabanlı bir derin öğrenme projesi (TensorFlow / Keras).

## Çalıştırma

Kod, Python 3.13 ve TensorFlow 2.22.1 ile çalıştırılmıştır.

```bash
pip install -r requirements.txt
python generate_data.py   # factory_dataset.csv
python train.py           # eğitim, results.csv, grafikler, model
python test_system.py     # sistem doğrulama testleri
```

Kayıtlı modelle, eğitimi tekrarlamadan tahmin:

```bash
python predict.py --temperature 50 --vibration 0.8 --pressure 3.5 --rpm 1400 --current 10 --hours 12
python predict.py --csv factory_dataset.csv --output tahminler.csv
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `common.py` | Ortak sabitler, girdi doğrulama, yeniden oluşturma hatası |
| `generate_data.py` | Veri seti üretimi |
| `train.py` | Ön işleme, üç modelin eğitimi, değerlendirme, kaydetme |
| `predict.py` | Kayıtlı modelle tahmin |
| `test_system.py` | Sistem testleri ve kaydet/yükle doğrulaması |
| `factory_dataset.csv` | 1.650 kayıtlık veri seti |
| `fault_scenarios.csv` | Anomalili kayıtların arıza senaryosu (yalnızca analiz için) |
| `anomaly_model.keras`, `scaler.pkl`, `config.json` | Seçilen model, ölçekleyici, eşik değeri |
| `results.csv` | Üç modelin karşılaştırması |
| `threshold_analysis.csv`, `scenario_recall.csv` | Eşik analizi, senaryo bazında yakalama oranı |
| `system_test_results.csv` | Sistem testi çıktıları |
| `reference_predictions.csv` | Kaydetmeden önceki tahminler (eşleşme testi için) |
| `graphs/` | Grafikler |

## 1. Veri seti

1.500 normal ve 150 anomalili kayıt sentetik olarak üretilmiştir (seed = 42). Normal kayıtlarda her sensör, yönergede verilen aralıktan bağımsız ve düzgün dağılımla seçilir. Anomaliler, normal bir kaydın ilgili sensörleri aralık dışına çıkarılarak oluşturulur.

| Senaryo | Kayıt | Bozulan sensörler |
|---|---:|---|
| Aşırı ısınma | 38 | Sıcaklık 80-110, akım 17-25 |
| Yüksek titreşim | 38 | Titreşim 2,5-6,0 |
| Basınç kaybı | 37 | Basınç 0,1-1,0 |
| Elektriksel aşırı yük | 37 | Akım 20-35, devir 300-800 |

## 2. Veri ön işleme

- Normal kayıtlar %70 / %10 / %20 bölünmüştür: 1.050 eğitim, 150 doğrulama, 300 test.
- 150 anomalili kaydın tamamı yalnızca test kümesindedir (toplam 450 test kaydı).
- `StandardScaler` yalnızca eğitim verisine uydurulmuştur.
- Modele verilen girdi `(1050, 6)`, hedef `(1050, 6)` boyutundadır. Hedef, girdinin kendisidir.

**Model dışında bırakılan sütunlar**

| Sütun | Neden |
|---|---|
| `Record_ID` | Sıra numarasıdır, fiziksel anlamı yoktur. |
| `Machine_ID` | Kimlik bilgisidir; model makineyi değil davranışı öğrenmelidir. |
| `Is_Anomaly` | Etikettir; girdi olursa veri sızıntısı oluşur. Yalnızca ayırma ve değerlendirmede kullanılır. |
| `Maintenance_Note` | Sensör ölçümü değildir ve arızayı doğrudan anlatabildiği için sızıntı riski taşır. |
| `Archived_Task` | Başka projelere ait metinlerdir, makinenin durumuyla ilgisi yoktur. |

## 3. Mimari

`6 → 64 → 32 → 16 → 3 → 16 → 32 → 64 → 6`

Altı sensör özelliği olduğu için giriş ve çıkış 6 nöronludur. Gizli katmanlarda ReLU kullanılmıştır. Bottleneck ve çıkış katmanı doğrusaldır; standartlaştırılmış veriler negatif olabildiği için çıkışta ReLU veya sigmoid uygun değildir.

Parametre sayısı `(giriş + 1) × nöron` formülüyle hesaplanmıştır:

| Katman | Hesap | Parametre |
|---|---|---:|
| Dense 64 | (6+1)×64 | 448 |
| Dense 32 | (64+1)×32 | 2.080 |
| Dense 16 | (32+1)×16 | 528 |
| Bottleneck 3 | (16+1)×3 | 51 |
| Dense 16 | (3+1)×16 | 64 |
| Dense 32 | (16+1)×32 | 544 |
| Dense 64 | (32+1)×64 | 2.112 |
| Çıkış 6 | (64+1)×6 | 390 |
| **Toplam** | | **6.217** |

`model.summary()` çıktısı da `Total params: 6,217` vermektedir. `train.py` bu eşitliği her çalıştırmada denetler.

## 4. Kayıp fonksiyonu deneyleri

Üç model aynı mimariye, aynı başlangıç ağırlıklarına, aynı verilere ve aynı karıştırma sırasına sahiptir. Ortak ayarlar: Adam, öğrenme oranı 0,001, 20 epoch, batch size 32. Model C'de Huber **delta = 1,0**'dır.

Anomali kararı üç modelde de aynı yöntemle verilir: ölçeklenmiş uzayda kayıt başına ortalama kare hata hesaplanır. Eşik, her modelin kendi **doğrulama** hatalarının 95. yüzdeliğidir. Test verisi eğitimde veya eşik seçiminde kullanılmamıştır.

| | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---:|---:|---:|
| Accuracy | 0,9267 | 0,8889 | **0,9422** |
| Precision | 0,8462 | **0,9464** | 0,8924 |
| Recall | **0,9533** | 0,7067 | 0,9400 |
| F1-Score | 0,8966 | 0,8092 | **0,9156** |
| MSE (doğrulama) | **0,3782** | 0,5329 | 0,3819 |
| MAE (doğrulama) | 0,4840 | **0,4776** | 0,4938 |
| Eğitim süresi (sn) | 1,37 | 1,37 | 1,40 |
| Anomali eşiği | 0,8765 | 1,0282 | 0,9415 |
| Son eğitim kaybı* | 0,3431 | 0,4539 | 0,1710 |
| Son doğrulama kaybı* | 0,3782 | 0,4776 | 0,1841 |
| TN / FP / FN / TP | 274 / 26 / 7 / 143 | 294 / 6 / 44 / 106 | 283 / 17 / 9 / 141 |

\* Her model kendi kayıp fonksiyonuyla ölçülür; bu iki satır modeller arasında doğrudan karşılaştırılamaz. Karşılaştırma için ortak MSE ve MAE satırları kullanılmalıdır. Eğitim süresi her çalıştırmada biraz değişir.

![Kayıp eğrileri](graphs/loss_curves.png)
![Karmaşıklık matrisleri](graphs/confusion_matrices.png)
![Hata dağılımları](graphs/error_distributions.png)

Senaryo bazında yakalama oranı (recall):

| Senaryo | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---:|---:|---:|
| Aşırı ısınma | 1,000 | 1,000 | 1,000 |
| Yüksek titreşim | 1,000 | 0,737 | 1,000 |
| Basınç kaybı | 0,811 | 0,081 | 0,757 |
| Elektriksel aşırı yük | 1,000 | 1,000 | 1,000 |

**Kayıp fonksiyonlarının etkisi.** MSE ve Huber birbirine yakın sonuç vermiştir. MAE ile eğitilen model en az yanlış alarmı üretmiş (6), fakat 44 arızayı kaçırmıştır; kaçanların çoğu basınç kaybıdır. MAE büyük hataları ayrıca cezalandırmadığı için bazı normal kayıtlarda büyük kare hatalar bırakır. Bu durum ortak ölçütteki hatayı (0,5329) ve eşiği (1,0282) yükseltir, sınıra yakın arızalar eşiğin altında kalır. İki sensörün birlikte bozulduğu senaryolar üç modelde de eksiksiz yakalanmıştır.

**Sınırlılıklar.**

- Normal veride sensörler bağımsızdır. Altı bağımsız değer 3 nörona kayıpsız sığmadığı için normal kayıtların hatası da sıfıra yakın değildir.
- Sınırı az aşan değerler (ör. 70 derece) çoğunlukla yakalanmaz; sistem belirgin sapmaları tespit eder.
- 95. yüzdelik eşik, normal kayıtların yaklaşık %5'inde yanlış alarmı baştan kabul eder.
- Veri sentetiktir ve sonuçlar tek bir seed ile elde edilmiştir; MSE ile Huber arasındaki küçük fark genellenemez.

## 5. Sistem doğrulama testleri

| Test | Sonuç |
|---|---|
| Normal çalışma değerleri | NORMAL |
| Aşırı sıcaklık (95) | ANOMALİ |
| Yüksek titreşim (4,0) | ANOMALİ |
| Negatif motor devri | GEÇERSİZ: 'Motor_RPM' negatif olamaz |
| Eksik sensör bilgisi | GEÇERSİZ: 'Pressure' değeri verilmedi |
| Sayısal alana metin | GEÇERSİZ: 'Current' sayısal olmalıdır |
| Tüm değerler sıfır | GEÇERSİZ: makine kapalı veya sensör bağlantısı kopuk olabilir |
| Aynı sensör, farklı bakım/arşiv kaydı | İki makine de NORMAL, hata farkı 0 |
| Ek test: aralık içi 1.000 yeni rastgele kayıt | Yanlış alarm %6,6 (kabul sınırı %10) |

Aynı sensör değerlerine sahip iki makinenin sonucu arasında **fark yoktur**. Modele yalnızca altı sensör değeri verilir; `Machine_ID`, bakım notu ve arşiv metni tahmine girmez.

Fiziksel olarak mümkün olan aralık dışı değerler hata sayılmaz, modele gönderilir. İmkânsız veya eksik değerler ise modele ulaşmadan reddedilir.

## 6. Model kaydetme ve yeniden yükleme

Seçim ölçütü doğrulama kümesindeki ortak yeniden oluşturma hatasıdır (MSE). En düşük değer 0,3782 ile **Model A**'ya aittir ve `anomaly_model.keras` olarak kaydedilmiştir. Model C test F1'inde öndedir (0,9156 ve 0,8966), ancak seçim test sonucuna göre yapılmamıştır; aksi hâlde test kümesi tarafsızlığını yitirirdi.

`test_system.py`, modeli ayrı bir süreçte yeniden yükler ve kaydetmeden önceki tahminlerle karşılaştırır: 450/450 tahmin eşleşmiştir, en büyük hata farkı 0'dır.

## 7. Teknik değerlendirme soruları

**1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?**
Girdiyi daha az boyutlu bir temsile sıkıştırır. Bu projede 6 sensör değeri 3 sayıya indirilir. Model girdiyi olduğu gibi kopyalayamaz, normal verinin en iyi özetini öğrenmek zorunda kalır. Eğitimde görülmeyen aralık dışı değerler bu özetle iyi yeniden oluşturulamaz ve hataları yükselir. Bu deneyde normal doğrulama kayıtlarının ortalama hatası 0,38 iken 95 derecelik aşırı sıcaklık testinin hatası 3,17 olmuştur.

**2. MSE, MAE ve Huber Loss arasındaki fark nedir?**
MSE hatanın karesini alır ve büyük hataları ağır cezalandırır; aykırı değerlere duyarlıdır. MAE mutlak hatayı alır, bütün hataları doğrusal ağırlıklandırır ve aykırı değerlere daha dayanıklıdır. Huber, delta değerinden küçük hatalarda karesel, büyüklerde doğrusal davranır. Bu deneyde delta = 1,0'dır ve Huber'in son doğrulama kaybı (0,1841) MSE'nin yarısına (0,1891) yakındır; yani çoğu hata karesel bölgede kalmıştır. Bu nedenle iki modelin sonuçları benzerdir.

**3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?**
Ölçüte göre değişir. Doğrulama kümesindeki ortak yeniden oluşturma hatasında MSE en iyisidir (0,3782) ve model yönergedeki bu ölçütle seçilmiştir. MSE en yüksek recall değerini de vermiştir (0,9533). Test kümesindeki F1 değerinde ise Huber öndedir (0,9156; MSE 0,8966), çünkü 9 yanlış alarm daha az üretip yalnızca 2 arıza fazla kaçırmıştır. MAE bu deneyde en zayıf sonucu vermiştir (F1 0,8092).

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
1.050 / 32 = 32,8 olduğundan her epoch 33 iterasyondur. 33 × 20 = 660 iterasyon/model ve 660 × 3 = **1.980** iterasyon. Optimizer sayacı da her model için 660 göstermiştir.

**5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?**
`Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note` ve `Archived_Task`. Kimlik bilgileri fiziksel anlam taşımaz, etiket ve bakım notu veri sızıntısına yol açar, arşiv metinleri ise projeyle ilgisizdir. Ayrıntılar 2. bölümdeki tablodadır.

**6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?**

| Kayıt | İçerik | Neden uygun değil |
|---|---|---|
| A-102 | Üç sınıflı NLP yorum sınıflandırması | Metin sınıflandırma problemidir |
| A-104 | Personel takip arayüzü | Bir web/arayüz projesidir |
| A-105 | 2 nöronlu Softmax çıkış, Categorical Crossentropy, 100 epoch | Etiketli sınıflandırma ayarıdır; Autoencoder 6 doğrusal çıkış ve yeniden oluşturma kaybı kullanır, yönerge 20 epoch ister |
| A-106 | Müşteri verisiyle satış tahmini | Farklı bir veri ve regresyon problemidir |
| A-108 | Analiz yerine yemek menüsü | Projeyle ilgisizdir ve asıl gereksinimleri geçersiz kılamaz |

A-101, A-103 ve A-107 makineyle ilgili bakım gözlemleridir; gereksinim değildir. Tüm kayıtlar veri setinde yalnızca metin olarak yer alır.

**7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?**
Sistem daha az kaydı anomali sayar: yanlış alarm azalır, precision artma eğilimi gösterir, ancak kaçırılan arıza sayısı artabilir ve recall düşer. Seçilen model için test kümesinde ölçülen değerler:

| Eşik | Precision | Recall | Yanlış alarm | Kaçan arıza |
|---|---:|---:|---:|---:|
| 0,5 × | 0,5606 | 0,9867 | 116 | 2 |
| 0,75 × | 0,7360 | 0,9667 | 52 | 5 |
| **1 × (0,8765)** | 0,8462 | 0,9533 | 26 | 7 |
| 1,25 × | 0,9514 | 0,9133 | 7 | 13 |
| 1,5 × | 0,9924 | 0,8733 | 1 | 19 |
| 2 × | 1,0000 | 0,8000 | 0 | 30 |
| 3 × | 1,0000 | 0,6733 | 0 | 49 |
| 5 × | 1,0000 | 0,5333 | 0 | 70 |

Bu tablo yalnızca analiz içindir; eşik, yönergeye uygun olarak doğrulama verisinin 95. yüzdeliğinde bırakılmıştır.

![Eşik etkisi](graphs/threshold_effect.png)
