"""Kayıtlı modelle, yeniden eğitim yapmadan anomali tahmini.

Örnekler:
  python predict.py --temperature 50 --vibration 0.8 --pressure 3.5 --rpm 1400 --current 10 --hours 12
  python predict.py --csv factory_dataset.csv --output tahminler.csv
"""
import argparse
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np
import pandas as pd

from common import (CONFIG_PATH, FEATURES, MODEL_PATH, SCALER_PATH, InvalidSensorInput,
                    reconstruction_error, validate_record)


class AnomalyDetector:
    def __init__(self):
        for path in (MODEL_PATH, SCALER_PATH, CONFIG_PATH):
            if not path.exists():
                raise FileNotFoundError(f"{path.name} bulunamadı. Önce train.py çalıştırılmalı.")
        from tensorflow import keras
        self.model = keras.models.load_model(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if self.config["features"] != FEATURES:
            raise ValueError("config.json içindeki özellik sırası kodla uyuşmuyor.")
        self.threshold = self.config["threshold"]

    def predict_many(self, records):
        """Her kayıt için sonuç döndürür; geçersiz kayıtlar diğerlerini durdurmaz."""
        results, valid, positions = [], [], []
        for i, record in enumerate(records):
            try:
                valid.append(validate_record(record))
                positions.append(i)
                results.append(None)
            except InvalidSensorInput as exc:
                results.append({"status": "GEÇERSİZ", "error": None, "message": str(exc)})
        if valid:
            scaled = self.scaler.transform(np.array(valid, dtype=float))
            for i, error in zip(positions, reconstruction_error(self.model, scaled)):
                status = "ANOMALİ" if error > self.threshold else "NORMAL"
                results[i] = {"status": status, "error": float(error), "message": ""}
        return results

    def predict(self, record):
        return self.predict_many([record])[0]


def main():
    parser = argparse.ArgumentParser(description="Endüstriyel anomali tahmini")
    options = dict(zip(FEATURES, ["temperature", "vibration", "pressure", "rpm", "current", "hours"]))
    for feature, option in options.items():
        # Metin olarak alınır; tür kontrolünü validate_record yapar.
        parser.add_argument(f"--{option}", help=feature)
    parser.add_argument("--csv", help="Toplu tahmin için CSV dosyası")
    parser.add_argument("--output", help="Toplu tahmin sonucunun yazılacağı CSV")
    args = parser.parse_args()

    if args.csv:
        try:
            df = pd.read_csv(args.csv, encoding="utf-8-sig")
        except (OSError, ValueError) as exc:
            sys.exit(f"HATA: CSV okunamadı: {exc}")
        missing = [name for name in FEATURES if name not in df.columns]
        if missing:
            sys.exit(f"HATA: CSV dosyasında eksik sütunlar var: {', '.join(missing)}")
        if df.empty:
            sys.exit("HATA: CSV dosyasında kayıt yok.")
        results = pd.DataFrame(AnomalyDetector().predict_many(df.to_dict("records")))
        df["Prediction"], df["Reconstruction_Error"] = results["status"], results["error"]
        df["Message"] = results["message"]
        print(df["Prediction"].value_counts().to_string())
        if args.output:
            df.to_csv(args.output, index=False, encoding="utf-8-sig")
            print("Kaydedildi:", args.output)
        return

    record = {feature: getattr(args, option) for feature, option in options.items()}
    try:
        validate_record(record)  # geçersiz girdide TensorFlow'u boşuna yükleme
    except InvalidSensorInput as exc:
        sys.exit(f"HATA: {exc}")
    detector = AnomalyDetector()
    result = detector.predict(record)
    print(f"Sonuç: {result['status']}")
    print(f"Yeniden oluşturma hatası: {result['error']:.6f} (eşik: {detector.threshold:.6f})")


if __name__ == "__main__":
    main()
