import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import yfinance as yf

# Bước 0: Tải dữ liệu
output_dir = "stock_data"
os.makedirs(output_dir, exist_ok=True)
file_path = os.path.join(output_dir, "AMZN.csv")

if not os.path.exists(file_path):
    print("Tải dữ liệu từ Yahoo Finance...")
    data = yf.download("AMZN", start="2021-01-01", end="2024-12-12")
    data.to_csv(file_path)
else:
    print(f"Dữ liệu đã tồn tại tại {file_path}")

# Bước 1: Xử lý dữ liệu
df = pd.read_csv(file_path, index_col=0)  # Sử dụng cột đầu tiên làm chỉ số (Date)
df.index = pd.to_datetime(df.index, errors='coerce')  # Chuyển chỉ số thành datetime
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')  # Chuyển 'Close' thành số, thay thế giá trị không hợp lệ bằng NaN
df = df.dropna(subset=['Close'])  # Loại bỏ các hàng có giá trị NaN trong cột 'Close'

data = df['Close'].values.reshape(-1, 1)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

time_step = 60
X, y = [], []
for i in range(time_step, len(scaled_data)):
    X.append(scaled_data[i-time_step:i, 0])
    y.append(scaled_data[i, 0])

X, y = np.array(X), np.array(y)
X_reshaped = X.reshape(X.shape[0], X.shape[1], 1)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Bước 2: Mô hình LSTM
model = Sequential()
model.add(LSTM(100, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model.add(LSTM(100, return_sequences=False))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=1)

lstm_preds = model.predict(X_test)
lstm_preds = scaler.inverse_transform(lstm_preds.reshape(-1, 1))
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))

# Đánh giá các mô hình truyền thống
X_flat = X.reshape(X.shape[0], -1)  # Reshape để phù hợp với mô hình sklearn
X_train_flat, X_test_flat = X_flat[:split], X_flat[split:]

lr_model = LinearRegression()
ridge_model = Ridge(alpha=1.0)
lasso_model = Lasso(alpha=0.1)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

def evaluate_model(model, name):
    model.fit(X_train_flat, y_train)
    preds = model.predict(X_test_flat)
    preds_rescaled = scaler.inverse_transform(preds.reshape(-1, 1))

    mse = mean_squared_error(y_test_rescaled, preds_rescaled)
    r2 = r2_score(y_test_rescaled, preds_rescaled)
    print(f"{name} - MSE: {mse:.2f}, R2: {r2:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(y_test_rescaled, label="Thực tế", color="blue")
    plt.plot(preds_rescaled, label=f"{name} Dự đoán", color="red")
    plt.title(f"{name} - Kết quả Dự đoán")
    plt.xlabel("Thời gian")
    plt.ylabel("Giá cổ phiếu (USD)")
    plt.legend()
    plt.grid(True)
    plt.show()

    return preds_rescaled

# Đánh giá các mô hình
lr_preds = evaluate_model(lr_model, "Linear Regression")
ridge_preds = evaluate_model(ridge_model, "Ridge Regression")
lasso_preds = evaluate_model(lasso_model, "Lasso Regression")
rf_preds = evaluate_model(rf_model, "Random Forest")

# So sánh kết quả giữa các mô hình
plt.figure(figsize=(12, 6))
plt.plot(y_test_rescaled, label="Giá Thực tế", color="blue")
plt.plot(lstm_preds, label="LSTM", color="red")
plt.plot(lr_preds, label="Linear Regression", color="orange")
plt.plot(ridge_preds, label="Ridge", color="purple")
plt.plot(lasso_preds, label="Lasso", color="green")
plt.plot(rf_preds, label="Random Forest", color="brown")
plt.title("So sánh kết quả dự đoán giữa các mô hình")
plt.xlabel("Thời gian")
plt.ylabel("Giá cổ phiếu (USD)")
plt.legend()
plt.grid(True)
plt.show()

# Tóm tắt kết quả MSE và R²
results = {
    "Mô hình": ["Linear Regression", "Ridge Regression", "Lasso Regression", "Random Forest", "LSTM"],
    "MSE": [mean_squared_error(y_test_rescaled, lr_preds),
            mean_squared_error(y_test_rescaled, ridge_preds),
            mean_squared_error(y_test_rescaled, lasso_preds),
            mean_squared_error(y_test_rescaled, rf_preds),
            mean_squared_error(y_test_rescaled, lstm_preds)],
    "R²": [r2_score(y_test_rescaled, lr_preds),
           r2_score(y_test_rescaled, ridge_preds),
           r2_score(y_test_rescaled, lasso_preds),
           r2_score(y_test_rescaled, rf_preds),
           r2_score(y_test_rescaled, lstm_preds)]
}

df_results = pd.DataFrame(results)
print("\n--- Bảng so sánh các mô hình ---")
print(df_results)
