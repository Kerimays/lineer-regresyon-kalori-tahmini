import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1) CSV YOLUNU BURAYA YAZ
CSV_PATH = "calories.csv"  # örn: "Calories.csv" veya indirip koyduğun dosya adı


def load_or_create_demo_data(csv_path: str) -> pd.DataFrame:
    """
    CSV bulunursa onu okur.
    Bulunmazsa demo (örnek) veri üretir ki kodun çalışması ve çıktı üretmesi garanti olsun.
    """
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)

        # Olası kolon isimlerini normalize etmeye çalışalım
        # (Bazı datasetlerde kolonlar farklı yazılabiliyor.)
        df.columns = [c.strip() for c in df.columns]

        return df

    # --- DEMO VERİ (CSV yoksa) ---
    rng = np.random.default_rng(42)
    n = 800
    age = rng.integers(18, 60, n)
    height = rng.normal(170, 10, n).clip(145, 200)
    weight = rng.normal(72, 14, n).clip(45, 120)
    duration = rng.integers(10, 120, n)
    heart_rate = (rng.normal(130, 18, n) + 0.25 * duration).clip(80, 200)
    body_temp = (rng.normal(37.0, 0.35, n) + 0.01 * duration).clip(36.0, 40.5)

    calories = (
        3.5 * duration
        + 0.6 * (heart_rate - 110)
        + 0.35 * (weight - 65)
        - 0.08 * (age - 30)
        + 8.0 * (body_temp - 37.0)
        + rng.normal(0, 18, n)
    ).clip(10, None)

    df = pd.DataFrame({
        "Age": age,
        "Height": np.round(height, 1),
        "Weight": np.round(weight, 1),
        "Duration": duration,
        "Heart_Rate": np.round(heart_rate, 0),
        "Body_Temp": np.round(body_temp, 2),
        "Calories": np.round(calories, 1),
    })
    return df


def main():
    df = load_or_create_demo_data(CSV_PATH)

    # 2) Hedef sütun (y) ve özellikler (X)
    # Datasetin hedef sütunu genellikle "Calories"
    target_col = "Calories"
    if target_col not in df.columns:
        raise ValueError(f"Hedef sütun bulunamadı: '{target_col}'. CSV kolonlarını kontrol et.")

    # Sayısal olmayan kolonlar varsa one-hot encoding uygulayabiliriz (opsiyonel)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Kategorik kolonlar için (varsa) one-hot
    X = pd.get_dummies(X, drop_first=True)

    # 3) Train/Test bölme
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4) Model eğitimi
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5) Tahmin
    y_pred = model.predict(X_test)

    # 6) Metrikler
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    print("MODEL: Lineer Regresyon")
    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    # 7) Grafikler (ekran çıktısı için kaydet)
    os.makedirs("outputs", exist_ok=True)

    # Gerçek vs Tahmin
    plt.figure()
    plt.scatter(y_test, y_pred, s=18)
    mn = float(min(y_test.min(), y_pred.min()))
    mx = float(max(y_test.max(), y_pred.max()))
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("Gerçek Kalori")
    plt.ylabel("Tahmin Edilen Kalori")
    plt.title("Gerçek vs Tahmin (Lineer Regresyon)")
    plt.savefig("outputs/gercek_vs_tahmin.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Residuals
    residuals = y_test - y_pred
    plt.figure()
    plt.scatter(y_pred, residuals, s=18)
    plt.axhline(0)
    plt.xlabel("Tahmin Edilen Kalori")
    plt.ylabel("Hata (Gerçek - Tahmin)")
    plt.title("Hata (Residual) Grafiği")
    plt.savefig("outputs/residuals.png", dpi=200, bbox_inches="tight")
    plt.close()

    print("\nGrafikler kaydedildi: outputs/gercek_vs_tahmin.png ve outputs/residuals.png")


if __name__ == "__main__":
    main()
