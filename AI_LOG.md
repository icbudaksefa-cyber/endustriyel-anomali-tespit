# Yapay Zekâ Kullanım Kaydı

**Kullanılan araç:** Claude (Claude Code)

**Kullanım kapsamı:** Veri üretimi, model eğitimi, tahmin ve test kodları ile README taslağı yapay zekâ tarafından hazırlanmış ve çalıştırılmıştır. README'deki sayılar bu çalıştırmaların gerçek çıktılarıdır.

## Kodda yapılan düzenlemeler

Aşağıdaki düzenlemeler geliştirme sırasında yapay zekâ aracı tarafından yapılmıştır.

| Konu | İlk durum | Düzenleme |
|---|---|---|
| Bağımlılıklar | `numpy` sürümü sınırsızdı | `numpy<2.6` sınırı eklendi |
| Normal veri üretimi | Sensörler gizli bir ilişkiyle birlikte değişiyordu | Yönergedeki aralıklardan bağımsız örnekleme yapıldı |
| Arıza senaryoları | Sınıra yakın değerler ve aralık içi bir "tutarsızlık" senaryosu vardı | Belirgin aralık dışı dört senaryo tanımlandı |
| Eşik analizi | Dar bir aralık deneniyordu | Eşiğin 0,5-5 katı incelendi |
| `predict.py` | Boş veya sütunu eksik CSV dosyasında çöküyordu | Kontrollü hata mesajı eklendi |
| `test_system.py` | Yalnızca tek bir normal örnek deneniyordu | Aralık içi 1.000 rastgele kayıtla yanlış alarm testi eklendi |

## Karşılaşılan sorunlar

1. **NumPy / TensorFlow uyumsuzluğu:** NumPy 2.6.0 ile TensorFlow 2.22.1 içe aktarılırken `AttributeError: 'builtin_function_or_method' object has no attribute '_tf_api_names'` hatası alındı. NumPy 2.5.5'e geçilerek çözüldü.
2. **Yanıltıcı derecede iyi sonuç:** İlk veri tasarımında recall 1,0 çıkıyordu. Ancak yönergenin normal aralıklarından rastgele seçilen kayıtların %99,9'u anomali sayılıyordu; model aralıkları değil, veri üretiminde eklenen gizli ilişkiyi öğrenmişti. Veri üretimi yönergedeki tanıma göre düzeltildi. Yanlış alarm oranı %6,6'ya indi, seçilen modelin recall değeri 0,9533 oldu.
3. **Arşivdeki ilgisiz gereksinimler:** A-102, A-104, A-105, A-106 ve A-108 kayıtları başka projelere ait talimatlar içeriyordu. Bunlar uygulanmadı, yalnızca veri olarak saklandı.

## Doğrulama yöntemleri

- Parametre sayısı elle hesaplandı (6.217) ve `model.count_params()` ile karşılaştırıldı.
- İterasyon sayısı (660/model) optimizer sayacından okundu.
- Kod temiz bir klasörde sıfırdan yeniden çalıştırıldı; eğitim süresi dışındaki tüm sonuçlar aynı çıktı.
- Performans değerleri `train.py` dışında, kayıtlı model ve veri setinden ayrıca hesaplandı.
- Yönergedeki sekiz sistem testi `test_system.py` ile çalıştırıldı, tamamı geçti. Aralık içi 1.000 rastgele kayıt testi de geçti.
- Kaydedilen model ayrı bir süreçte yüklendi; 450/450 tahmin eşleşti.
- `predict.py` komut satırından geçerli ve geçersiz girdilerle ayrıca denendi.

## Benim yaptıklarım

Kodları yapay zekâya yazdırdım, elle bir değişiklik yapmadım. GitHub'a koymadan önce yönergeyi baştan okuyup projeyi tekrar kontrol etmesini istedim. Veri setindeki hata da o sırada çıktı ve düzeltildi.

README'yi okudum. Sonra predict.py'yi kendim çalıştırdım, sıcaklığa 95 yazınca anomali verdi.
