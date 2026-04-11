import numpy as np
import pandas as pd
from pysr import PySRRegressor

# =========================================
# 1. octet 数据：先用 isospin-averaged 的 4 个八重态平均质量
#    N, Lambda, Sigma, Xi
# =========================================
# I: isospin
# Y: hypercharge = B + S, 对重子 B=1
# M: mass in MeV
data = pd.DataFrame({
    "name": ["N", "Lambda", "Sigma", "Xi"],
    "I":    [0.5, 0.0, 1.0, 0.5],
    "Y":    [1.0, 0.0, 0.0, -1.0],
    "M":    [939.0, 1116.0, 1193.0, 1318.0],
})

# 输入特征：只给 I 和 Y
X = data[["I", "Y"]].values
y = data["M"].values

# =========================================
# 2. 建立 PySR 模型
#    只限制算子库，不指定公式形式
# =========================================
model = PySRRegressor(
    # 搜索规模
    niterations=2000,
    populations=20,
    population_size=50,

    # 控制表达式复杂度
    maxsize=12,
    maxdepth=6,
    parsimony=1e-2,

    # 只允许低阶代数组合
    binary_operators=["+", "-", "*"],
    unary_operators=[],

    # 惩罚过多常数，鼓励更简单的式子
    complexity_of_constants=2,

    # 结果选择
    model_selection="best",

    # 可复现性
    random_state=0,
    deterministic=True,
    parallelism="serial",

    # 输出更安静一点
    progress=True,
    verbosity=1,
)

# =========================================
# 3. 训练
# =========================================
model.fit(X, y)

# =========================================
# 4. 查看候选公式
# =========================================
print("\n=== Hall of fame equations ===")
print(model.equations_[["equation", "loss", "complexity"]])

print("\n=== Best equation (SymPy) ===")
print(model.sympy())

# =========================================
# 5. 用最佳公式做预测
# =========================================
y_pred = model.predict(X)

result = data.copy()
result["M_pred"] = y_pred
result["residual"] = result["M_pred"] - result["M"]

print("\n=== Fit result ===")
print(result)

# =========================================
# 6. 手动检查 GMO 关系：
#    (N + Xi)/2 ?= (3 Lambda + Sigma)/4
# =========================================
M_dict = dict(zip(result["name"], result["M_pred"]))

lhs = 0.5 * (M_dict["N"] + M_dict["Xi"])
rhs = 0.25 * (3 * M_dict["Lambda"] + M_dict["Sigma"])

print("\n=== GMO relation check on fitted masses ===")
print(f"(N + Xi)/2 = {lhs:.6f}")
print(f"(3*Lambda + Sigma)/4 = {rhs:.6f}")
print(f"Difference = {lhs - rhs:.6f}")