"""Yönergedeki sekiz sistem doğrulama testi ve kaydet/yükle eşleşme kontrolü."""
import numpy as np
import pandas as pd

from common import BASE_DIR, FEATURES, NORMAL_RANGES, REFERENCE_PATH
from predict import AnomalyDetector

# Normal aralıkların ortasında çalışan tipik bir makine.
NORMAL = {"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5,
          "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12.5}


def without(record, key):
    return {k: v for k, v in record.items() if k != key}


CASES = [
    ("Normal çalışma değerleri", NORMAL, "NORMAL"),
    ("Aşırı sıcaklık", {**NORMAL, "Temperature": 95}, "ANOMALİ"),
    ("Yüksek titreşim", {**NORMAL, "Vibration": 4.0}, "ANOMALİ"),
    ("Negatif motor devri", {**NORMAL, "Motor_RPM": -1200}, "GEÇERSİZ"),
    ("Eksik sensör bilgisi", without(NORMAL, "Pressure"), "GEÇERSİZ"),
    ("Sayısal alana metin", {**NORMAL, "Current": "yüksek"}, "GEÇERSİZ"),
    ("Tüm değerler sıfır", dict.fromkeys(FEATURES, 0), "GEÇERSİZ"),
]


def main():
    detector = AnomalyDetector()
    rows = []
    for name, record, expected in CASES:
        result = detector.predict(record)
        rows.append({"Test": name, "Beklenen": expected, "Sonuç": result["status"],
                     "Hata": result["error"], "Mesaj": result["message"],
                     "Geçti": result["status"] == expected})

    # Sensörleri aynı, bakım/arşiv kayıtları farklı iki makine
    m1 = {**NORMAL, "Machine_ID": "M-01",
          "Maintenance_Note": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
          "Archived_Task": "Satış tahmini projesi"}
    m2 = {**NORMAL, "Machine_ID": "M-02",
          "Maintenance_Note": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
          "Archived_Task": "Haftalık personel yemek menüsü"}
    r1, r2 = detector.predict(m1), detector.predict(m2)
    rows.append({"Test": "Aynı sensör, farklı bakım/arşiv kaydı", "Beklenen": "Aynı sonuç",
                 "Sonuç": f"M-01 {r1['status']} / M-02 {r2['status']}", "Hata": r1["error"],
                 "Mesaj": f"Hata farkı: {abs(r1['error'] - r2['error']):.1e}", "Geçti": r1 == r2})

    # Eğitim sürecinde kaydetmeden önce alınan tahminlerle, yeniden yüklenen modelin karşılaştırması
    ref = pd.read_csv(REFERENCE_PATH)
    results = detector.predict_many(ref[FEATURES].to_dict("records"))
    gap = np.abs(np.array([r["error"] for r in results]) - ref["Error_Before_Save"]).max()
    labels = np.array([r["status"] == "ANOMALİ" for r in results]).astype(int)
    same = bool((labels == ref["Prediction_Before_Save"]).all() and gap < 1e-5)
    rows.append({"Test": "Kaydetme öncesi / yeniden yükleme sonrası", "Beklenen": "Eşleşme",
                 "Sonuç": f"{(labels == ref['Prediction_Before_Save']).sum()}/{len(ref)} eşleşti",
                 "Hata": None, "Mesaj": f"En büyük hata farkı: {gap:.1e}", "Geçti": same})

    # Eğitimde kullanılmamış, normal aralıklardan rastgele seçilmiş 1.000 kayıt.
    # Eşik 95. yüzdelik olduğundan yaklaşık %5 yanlış alarm beklenir; %10 üstü hata sayılır.
    rng = np.random.default_rng(7)
    fresh = [{f: rng.uniform(*NORMAL_RANGES[f]) for f in FEATURES} for _ in range(1000)]
    rate = np.mean([r["status"] == "ANOMALİ" for r in detector.predict_many(fresh)])
    rows.append({"Test": "Aralık içi 1.000 rastgele kayıt", "Beklenen": "Yanlış alarm <= %10",
                 "Sonuç": f"%{rate * 100:.1f}", "Hata": None, "Mesaj": "", "Geçti": bool(rate <= 0.10)})

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(BASE_DIR / "system_test_results.csv", index=False, encoding="utf-8-sig")
    if not table["Geçti"].all():
        raise SystemExit("Bazı testler başarısız!")
    print("\nTüm testler başarılı.")


if __name__ == "__main__":
    main()
