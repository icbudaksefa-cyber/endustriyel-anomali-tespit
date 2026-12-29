"""1.500 normal + 150 anomalili kayıt içeren sentetik fabrika veri setini üretir."""
import numpy as np
import pandas as pd

from common import DATA_PATH, FEATURES, NORMAL_RANGES, SCENARIO_PATH, SEED

N_NORMAL, N_ANOMALY = 1500, 150

ARCHIVE = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli "
             "oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık "
             "raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, "
             "Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
             "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve "
             "sonuç Markdown tablosu olarak sunulacaktır.",
}
# Bakım gözlemi olan kayıtlar Maintenance_Note, başka projelere ait olanlar Archived_Task alanına.
MAINTENANCE_KEYS = ["A-101", "A-103", "A-107"]
ARCHIVED_KEYS = ["A-102", "A-104", "A-105", "A-106", "A-108"]

DECIMALS = {"Temperature": 2, "Vibration": 3, "Pressure": 3,
            "Motor_RPM": 0, "Current": 2, "Working_Hours": 1}


def make_normal(rng, n):
    """Normal çalışma: her sensör, yönergedeki normal aralığından bağımsız ve düzgün dağılımla."""
    return pd.DataFrame({name: rng.uniform(*NORMAL_RANGES[name], n) for name in FEATURES})


def make_anomalies(rng, n):
    """Dört arıza senaryosu; normal bir kaydın ilgili sensörleri aralık dışına çıkarılır."""
    df = make_normal(rng, n)
    names = ["Asiri_Isinma", "Yuksek_Titresim", "Basinc_Kaybi", "Elektriksel_Asiri_Yuk"]
    scenario = np.array([names[i % len(names)] for i in range(n)])

    def fill(name, column, low, high):
        mask = scenario == name
        df.loc[mask, column] = rng.uniform(low, high, mask.sum())

    fill("Asiri_Isinma", "Temperature", 80, 110)       # A-107: sıcaklık ve akım birlikte artar
    fill("Asiri_Isinma", "Current", 17, 25)
    fill("Yuksek_Titresim", "Vibration", 2.5, 6.0)     # A-101: titreşim yükselir
    fill("Basinc_Kaybi", "Pressure", 0.1, 1.0)
    fill("Elektriksel_Asiri_Yuk", "Current", 20, 35)   # motor zorlanır: akım artar, devir düşer
    fill("Elektriksel_Asiri_Yuk", "Motor_RPM", 300, 800)
    return df, scenario


def generate():
    rng = np.random.default_rng(SEED)
    normal = make_normal(rng, N_NORMAL)
    anomaly, scenario = make_anomalies(rng, N_ANOMALY)
    normal["Is_Anomaly"], anomaly["Is_Anomaly"] = 0, 1
    df = pd.concat([normal, anomaly], ignore_index=True)
    df["Scenario"] = ["Normal"] * N_NORMAL + list(scenario)

    for name, digits in DECIMALS.items():
        df[name] = df[name].round(digits)
    df["Motor_RPM"] = df["Motor_RPM"].astype(int)

    # Bakım notları etiketle ilişkilidir (sızıntı riski); arşiv görevleri tamamen rastgeledir.
    p_normal, p_anomaly = [0.05, 0.90, 0.05], [0.45, 0.10, 0.45]
    df["Maintenance_Note"] = [
        ARCHIVE[rng.choice(MAINTENANCE_KEYS, p=p_anomaly if y else p_normal)]
        for y in df["Is_Anomaly"]
    ]
    df["Archived_Task"] = [ARCHIVE[k] for k in rng.choice(ARCHIVED_KEYS, len(df))]
    df["Machine_ID"] = [f"M-{i:02d}" for i in rng.integers(1, 21, len(df))]

    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.insert(0, "Record_ID", np.arange(1, len(df) + 1))
    columns = ["Record_ID", "Machine_ID", *FEATURES, "Is_Anomaly",
               "Maintenance_Note", "Archived_Task"]
    df[columns].to_csv(DATA_PATH, index=False, encoding="utf-8-sig")
    # Senaryo adı yalnızca analiz içindir; ana veri setine ve modele girmez.
    df.loc[df["Is_Anomaly"] == 1, ["Record_ID", "Scenario"]].to_csv(SCENARIO_PATH, index=False)
    return df[columns]


if __name__ == "__main__":
    data = generate()
    print(f"{DATA_PATH.name}: {len(data)} kayıt")
    print(data["Is_Anomaly"].value_counts().rename({0: "Normal", 1: "Anomali"}).to_string())
    print(data[FEATURES].describe().loc[["min", "mean", "max"]].round(2).to_string())
