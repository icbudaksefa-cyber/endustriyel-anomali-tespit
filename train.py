"""Üç Autoencoder'ı (MSE / MAE / Huber) eğitir, karşılaştırır ve en iyisini kaydeder."""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

from common import (BASE_DIR, CONFIG_PATH, DATA_PATH, FEATURES, GRAPH_DIR, MODEL_PATH,
                    REFERENCE_PATH, RESULTS_PATH, SCALER_PATH, SCENARIO_PATH, SEED,
                    reconstruction_error)

EPOCHS, BATCH_SIZE, LEARNING_RATE = 20, 32, 0.001
HUBER_DELTA = 1.0
PERCENTILE = 95
LOSSES = {
    "Model A (MSE)": lambda: keras.losses.MeanSquaredError(),
    "Model B (MAE)": lambda: keras.losses.MeanAbsoluteError(),
    "Model C (Huber)": lambda: keras.losses.Huber(delta=HUBER_DELTA),
}


def build_autoencoder():
    n = len(FEATURES)
    return keras.Sequential([
        layers.Input(shape=(n,), name="giris"),
        layers.Dense(64, activation="relu", name="encoder_64"),
        layers.Dense(32, activation="relu", name="encoder_32"),
        layers.Dense(16, activation="relu", name="encoder_16"),
        layers.Dense(3, activation="linear", name="bottleneck"),
        layers.Dense(16, activation="relu", name="decoder_16"),
        layers.Dense(32, activation="relu", name="decoder_32"),
        layers.Dense(64, activation="relu", name="decoder_64"),
        layers.Dense(n, activation="linear", name="cikis"),
    ], name="autoencoder")


def manual_parameter_count():
    """Dense katman parametresi = (giriş + 1 bias) x nöron."""
    sizes = [len(FEATURES), 64, 32, 16, 3, 16, 32, 64, len(FEATURES)]
    total = 0
    for a, b in zip(sizes, sizes[1:]):
        print(f"  ({a} + 1) x {b} = {(a + 1) * b}")
        total += (a + 1) * b
    return total


def prepare_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    print("Model girdileri    :", FEATURES)
    print("Model dışı sütunlar:", [c for c in df.columns if c not in FEATURES])
    normal, anomaly = df[df["Is_Anomaly"] == 0], df[df["Is_Anomaly"] == 1]
    train, rest = train_test_split(normal, train_size=0.70, random_state=SEED)
    val, test_normal = train_test_split(rest, train_size=1 / 3, random_state=SEED)
    test = pd.concat([test_normal, anomaly])

    scaler = StandardScaler().fit(train[FEATURES].to_numpy(float))  # yalnızca eğitim verisi
    x = {name: scaler.transform(part[FEATURES].to_numpy(float))
         for name, part in [("train", train), ("val", val), ("test", test)]}
    print(f"Eğitim {x['train'].shape} | Doğrulama {x['val'].shape} | Test {x['test'].shape} "
          f"({len(test_normal)} normal + {len(anomaly)} anomali)")
    print(f"Modele verilen girdi (x): {x['train'].shape}, hedef (y = x): {x['train'].shape}")
    return x, test, scaler


def train_models(x):
    keras.utils.set_random_seed(SEED)
    reference = build_autoencoder()
    initial_weights = reference.get_weights()
    reference.summary()
    print("Elle parametre hesabı:")
    manual = manual_parameter_count()
    print(f"  Toplam = {manual} | model.count_params() = {reference.count_params()}")
    assert manual == reference.count_params()

    # İlk çağrının TensorFlow başlangıç maliyeti Model A'nın süresine yazılmasın.
    warmup = build_autoencoder()
    warmup.compile(optimizer="adam", loss="mse")
    warmup.fit(x["train"], x["train"], epochs=1, batch_size=BATCH_SIZE, verbose=0)

    runs = {}
    for name, make_loss in LOSSES.items():
        keras.utils.set_random_seed(SEED)  # üç modelde de aynı karıştırma sırası
        model = build_autoencoder()
        model.set_weights(initial_weights)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                      loss=make_loss())
        start = time.perf_counter()
        history = model.fit(x["train"], x["train"], validation_data=(x["val"], x["val"]),
                            epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
        seconds = time.perf_counter() - start
        iterations = int(model.optimizer.iterations.numpy())
        runs[name] = dict(model=model, history=history.history, seconds=seconds,
                          iterations=iterations)
        print(f"{name}: {seconds:.2f} sn, {iterations} iterasyon, "
              f"loss={history.history['loss'][-1]:.4f}, "
              f"val_loss={history.history['val_loss'][-1]:.4f}")
    return runs


def evaluate(runs, x, y_test):
    rows = []
    for name, run in runs.items():
        model = run["model"]
        val_error = reconstruction_error(model, x["val"])
        threshold = float(np.percentile(val_error, PERCENTILE))  # test verisi kullanılmaz
        test_error = reconstruction_error(model, x["test"])
        prediction = (test_error > threshold).astype(int)
        val_diff = x["val"] - model.predict(x["val"], verbose=0)
        run.update(threshold=threshold, val_error=val_error, test_error=test_error,
                   prediction=prediction)
        tn, fp, fn, tp = confusion_matrix(y_test, prediction).ravel()
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, prediction),
            "Precision": precision_score(y_test, prediction),
            "Recall": recall_score(y_test, prediction),
            "F1_Score": f1_score(y_test, prediction),
            "MSE": np.mean(val_diff ** 2),           # doğrulama kümesi, ölçekli uzay
            "MAE": np.mean(np.abs(val_diff)),
            "Training_Time_s": run["seconds"],
            "Anomaly_Threshold": threshold,
            "Final_Train_Loss": run["history"]["loss"][-1],
            "Final_Val_Loss": run["history"]["val_loss"][-1],
            "Iterations": run["iterations"],
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
    return pd.DataFrame(rows)


def threshold_sweep(run, y_test):
    """Seçilen eşiğin katlarında davranışı inceler (yalnızca analiz; eşik seçiminde kullanılmaz)."""
    rows = []
    for factor in [0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5]:
        t = run["threshold"] * factor
        pred = (run["test_error"] > t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        rows.append({"Threshold_Factor": factor, "Threshold": t,
                     "Precision": precision_score(y_test, pred, zero_division=0),
                     "Recall": recall_score(y_test, pred), "FP": fp, "FN": fn})
    return pd.DataFrame(rows)


def draw_graphs(runs, y_test, best, sweep):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, run) in zip(axes, runs.items()):
        epochs = range(1, EPOCHS + 1)
        ax.plot(epochs, run["history"]["loss"], label="Eğitim")
        ax.plot(epochs, run["history"]["val_loss"], label="Doğrulama")
        ax.set(title=name, xlabel="Epoch", ylabel="Kayıp (kendi fonksiyonu)")
        ax.legend()
    save(fig, "loss_curves.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, run) in zip(axes, runs.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, run["prediction"], display_labels=["Normal", "Anomali"],
            cmap="Blues", colorbar=False, ax=ax)
        ax.set(title=name, xlabel="Tahmin", ylabel="Gerçek")
    save(fig, "confusion_matrices.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, run) in zip(axes, runs.items()):
        bins = np.logspace(np.log10(run["test_error"].min()), np.log10(run["test_error"].max()), 40)
        ax.hist(run["test_error"][y_test == 0], bins=bins, alpha=0.7, label="Normal")
        ax.hist(run["test_error"][y_test == 1], bins=bins, alpha=0.7, label="Anomali")
        ax.axvline(run["threshold"], color="black", linestyle="--", label="Eşik")
        ax.set(title=name, xscale="log", xlabel="Yeniden oluşturma hatası (log)", ylabel="Kayıt")
        ax.legend()
    save(fig, "error_distributions.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sweep["Threshold_Factor"], sweep["Precision"], marker="o", label="Precision")
    ax.plot(sweep["Threshold_Factor"], sweep["Recall"], marker="s", label="Recall")
    ax.set(title=f"Eşik değerinin etkisi - {best}",
           xlabel="Seçilen eşiğin katı", ylabel="Skor")
    ax.legend()
    save(fig, "threshold_effect.png")


def save(fig, filename):
    GRAPH_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(GRAPH_DIR / filename, dpi=130)
    plt.close(fig)


def main():
    print(f"TensorFlow {tf.__version__}")
    x, test, scaler = prepare_data()
    y_test = test["Is_Anomaly"].to_numpy()
    runs = train_models(x)
    results = evaluate(runs, x, y_test)
    print("\n" + results.round(4).to_string(index=False))
    print("Toplam iterasyon:", results["Iterations"].sum())

    # Seçim ölçütü: doğrulama kümesindeki ortak yeniden oluşturma hatası (MSE sütunu).
    best = results.loc[results["MSE"].idxmin(), "Model"]
    results["Selected"] = results["Model"] == best
    results.round(6).to_csv(RESULTS_PATH, index=False)
    run = runs[best]
    print("Seçilen model:", best)

    scenarios = test[["Record_ID"]].merge(pd.read_csv(SCENARIO_PATH), how="left")["Scenario"]
    recall = pd.DataFrame({n: pd.Series(r["prediction"]).groupby(scenarios.to_numpy()).mean()
                           for n, r in runs.items()})
    print("\nSenaryo bazında yakalama oranı:\n" + recall.round(3).to_string())
    recall.round(4).to_csv(BASE_DIR / "scenario_recall.csv", index_label="Scenario")
    sweep = threshold_sweep(run, y_test)
    print("\nEşik analizi:\n" + sweep.round(4).to_string(index=False))
    sweep.round(6).to_csv(BASE_DIR / "threshold_analysis.csv", index=False)
    draw_graphs(runs, y_test, best, sweep)

    run["model"].save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    config = {
        "model_name": best, "threshold": run["threshold"],
        "threshold_percentile": PERCENTILE, "error_metric": "kayıt başına MSE (ölçekli uzay)",
        "features": FEATURES, "huber_delta": HUBER_DELTA, "epochs": EPOCHS,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "seed": SEED,
    }
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    # Kaydetmeden ÖNCEKİ tahminler; test_system.py bunları ayrı bir süreçte karşılaştırır.
    reference = test[["Record_ID", *FEATURES]].copy()
    reference["Error_Before_Save"] = run["test_error"]
    reference["Prediction_Before_Save"] = run["prediction"]
    reference.to_csv(REFERENCE_PATH, index=False)

    reloaded = reconstruction_error(keras.models.load_model(MODEL_PATH), x["test"])
    difference = np.abs(reloaded - run["test_error"]).max()
    assert difference < 1e-6, "Yeniden yüklenen model farklı tahmin üretiyor!"
    print(f"\nKaydet/yükle doğrulaması başarılı, en büyük fark: {difference:.2e}")


if __name__ == "__main__":
    main()
