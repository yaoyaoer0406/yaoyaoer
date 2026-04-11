import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# =========================
# 1. 原始数据
# =========================
data = [
    {"name": "N", "I": 0.5, "Y": 1.0, "M": 939.0},
    {"name": "Lambda", "I": 0.0, "Y": 0.0, "M": 1116.0},
    {"name": "Sigma", "I": 1.0, "Y": 0.0, "M": 1193.0},
    {"name": "Xi", "I": 0.5, "Y": -1.0, "M": 1318.0},
]


# =========================
# 2. GMO公式（你的模型）
# M = -188.26Y + 39.14 I(I+1) - 17.03Y^2 + 1115.50
# =========================
def gmo_formula(Y, I):
    return -188.26 * Y + 39.14 * I * (I + 1) - 17.03 * (Y ** 2) + 1115.50


# =========================
# 3. 构造真实值 & 预测值
# =========================
y_true = []
y_pred = []

for d in data:
    Y = d["Y"]
    I = d["I"]
    M_true = d["M"]

    M_pred = gmo_formula(Y, I)

    y_true.append(M_true)
    y_pred.append(M_pred)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# =========================
# 4. 计算指标
# =========================
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

# =========================
# 5. 输出结果
# =========================
print(f"MSE  = {mse:.4f}")
print(f"RMSE = {rmse:.4f}")
print(f"MAE  = {mae:.4f}")
print(f"R^2  = {r2:.4f}")

# =========================
# 6. 可选：查看每个粒子的预测值
# =========================
for i, d in enumerate(data):
    print(f"{d['name']}: True={y_true[i]}, Pred={y_pred[i]:.2f}")