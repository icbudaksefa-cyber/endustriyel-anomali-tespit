"""Eğitim, tahmin ve test kodlarının ortak kullandığı sabitler ve fonksiyonlar."""
import math
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "factory_dataset.csv"
SCENARIO_PATH = BASE_DIR / "fault_scenarios.csv"
MODEL_PATH = BASE_DIR / "anomaly_model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
CONFIG_PATH = BASE_DIR / "config.json"
RESULTS_PATH = BASE_DIR / "results.csv"
REFERENCE_PATH = BASE_DIR / "reference_predictions.csv"
GRAPH_DIR = BASE_DIR / "graphs"

SEED = 42

# Modelin gördüğü tek bilgi bu altı sensör özelliğidir (sıra önemlidir).
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]

NORMAL_RANGES = {
    "Temperature": (35, 65),
    "Vibration": (0.1, 1.5),
    "Pressure": (2, 5),
    "Motor_RPM": (1000, 1800),
    "Current": (5, 15),
    "Working_Hours": (1, 24),
}

# Fiziksel olarak negatif olamayacak büyüklükler (sıcaklık bilinçli olarak hariç).
NON_NEGATIVE = ["Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]


class InvalidSensorInput(ValueError):
    """Modele verilmeden reddedilmesi gereken sensör girdisi."""


def validate_record(record):
    """Tek bir kaydı doğrular ve FEATURES sırasında float listesi döndürür.

    Aralık dışı ama fiziksel olarak mümkün değerler (ör. 95 derece) hata değildir;
    onları değerlendirmek modelin görevidir. FEATURES dışındaki alanlar yok sayılır.
    """
    values = []
    for name in FEATURES:
        raw = record.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raise InvalidSensorInput(f"Eksik sensör bilgisi: '{name}' değeri verilmedi.")
        if isinstance(raw, (bool, np.bool_)):
            raise InvalidSensorInput(f"'{name}' sayısal olmalıdır, alınan değer: {raw!r}.")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise InvalidSensorInput(
                f"'{name}' sayısal olmalıdır, alınan değer: {raw!r}."
            ) from None
        if math.isnan(value):
            raise InvalidSensorInput(f"Eksik sensör bilgisi: '{name}' değeri boş (NaN).")
        if math.isinf(value):
            raise InvalidSensorInput(f"'{name}' sonlu bir sayı olmalıdır.")
        if name in NON_NEGATIVE and value < 0:
            raise InvalidSensorInput(f"'{name}' negatif olamaz, alınan değer: {value:g}.")
        values.append(value)
    if all(v == 0 for v in values):
        raise InvalidSensorInput(
            "Tüm sensör değerleri sıfır: makine kapalı veya sensör bağlantısı kopuk olabilir."
        )
    return values


def reconstruction_error(model, x_scaled):
    """Kayıt başına yeniden oluşturma hatası (ölçeklenmiş uzayda kare hata ortalaması).

    Hangi kayıpla eğitildiğinden bağımsız olarak üç modele de aynı ölçüt uygulanır.
    """
    reconstructed = model.predict(x_scaled, batch_size=256, verbose=0)
    return np.mean(np.square(x_scaled - reconstructed), axis=1)
