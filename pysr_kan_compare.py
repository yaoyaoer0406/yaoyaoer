import numpy as np
import pandas as pd
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Tuple, Optional

from pysr import PySRRegressor
import sympy as sp
from sklearn.metrics import mean_squared_error


# =========================================================
# 0. 数据：采用 Chin. Phys. Lett. 39, 111201 (2022) 中的
#    baryon octet + decuplet 的 isospin-averaged masses
# =========================================================

def build_baryon_dataset() -> pd.DataFrame:
    # name, multiplet, Y, I, M(MeV)
    rows = [
        # octet
        ("N",       "octet",    1.0, 0.5,  939.0),
        ("Lambda",  "octet",    0.0, 0.0, 1116.0),
        ("Sigma",   "octet",    0.0, 1.0, 1193.0),
        ("Xi",      "octet",   -1.0, 0.5, 1318.0),

        # decuplet
        ("Delta",   "decuplet", 1.0, 1.5, 1232.0),
        ("Sigma*",  "decuplet", 0.0, 1.0, 1385.0),
        ("Xi*",     "decuplet",-1.0, 0.5, 1533.0),
        ("Omega",   "decuplet",-2.0, 0.0, 1672.0),
    ]
    df = pd.DataFrame(rows, columns=["name", "multiplet", "Y", "I", "M"])
    df["I2"] = df["I"] ** 2
    df["Y2"] = df["Y"] ** 2
    df["II1"] = df["I"] * (df["I"] + 1.0)  # I(I+1)
    return df


# =========================================================
# 1. 你的 KAN 结果手动填这里
#    - 如果你有 KAN 对每个 baryon 的预测质量，就填 predictions
#    - 如果你只有公式，就把公式抄成 sympy 字符串
# =========================================================

@dataclass
class KANResult:
    # 你最终整理后的 octet/decuplet 统一公式，建议填入最终论文使用版本
    # 变量名必须使用 I, Y
    formula_str: Optional[str] = None

    # 如果你已有对完整 8 个点的预测值，直接填 dict
    # 例如 {"N": 938.9, "Lambda": 1115.8, ...}
    predictions: Optional[Dict[str, float]] = None

    # 训练日志如果是 MSE，可自动转 RMSE
    # 例如 [1.27e-2, 4.60e-3, ...]
    train_loss_history: Optional[List[float]] = None
    test_loss_history: Optional[List[float]] = None

    # 说明 KAN loss 是否就是 MSE。若 None，则按 pykan 默认 MSE 处理
    loss_is_mse: Optional[bool] = True


# =========================================================
# 2. PySR 拟合
# =========================================================

def make_features(df: pd.DataFrame, feature_mode: str = "raw") -> Tuple[np.ndarray, List[str]]:
    """
    feature_mode:
        - raw:     [I, Y]
        - guided:  [I, Y, I2, Y2, II1]
    """
    if feature_mode == "raw":
        cols = ["I", "Y"]
    elif feature_mode == "guided":
        cols = ["I", "Y", "I2", "Y2", "II1"]
    else:
        raise ValueError("feature_mode must be 'raw' or 'guided'")
    return df[cols].values.astype(float), cols


def fit_pysr(
    df: pd.DataFrame,
    feature_mode: str = "raw",
    niterations: int = 3000,
    random_state: int = 0,
) -> Tuple[PySRRegressor, List[str]]:
    X, feature_cols = make_features(df, feature_mode)
    y = df["M"].values.astype(float)

    model = PySRRegressor(
        niterations=niterations,
        populations=20,
        population_size=50,
        maxsize=14,
        maxdepth=6,
        parsimony=2e-2,
        binary_operators=["+", "-", "*"],
        unary_operators=[],
        complexity_of_constants=2,
        model_selection="best",
        random_state=random_state,
        deterministic=True,
        parallelism="serial",   # 为 deterministic 所需
        progress=False,
        verbosity=0,
    )

    model.fit(X, y)
    return model, feature_cols


# =========================================================
# 3. 表达式工具
# =========================================================

def get_best_sympy_expr(model: PySRRegressor) -> sp.Expr:
    expr = model.sympy()
    return sp.expand(expr)


def substitute_feature_names(expr: sp.Expr, feature_cols: List[str]) -> sp.Expr:
    """
    把 PySR 的 x0, x1, ... 换成 I, Y, I2, Y2, II1
    """
    subs = {}
    for i, col in enumerate(feature_cols):
        subs[sp.Symbol(f"x{i}")] = sp.Symbol(col)
    return sp.expand(expr.subs(subs))


def expression_complexity(expr: sp.Expr) -> int:
    """
    用 sympy 的 count_ops 作为简洁性指标之一
    数值越小越简洁
    """
    return int(sp.count_ops(expr, visual=False))


def evaluate_expr_on_df(expr: sp.Expr, df: pd.DataFrame) -> np.ndarray:
    I, Y = sp.symbols("I Y")
    I2, Y2, II1 = sp.symbols("I2 Y2 II1")

    f = sp.lambdify((I, Y, I2, Y2, II1), expr, "numpy")
    return np.array(f(
        df["I"].values,
        df["Y"].values,
        df["I2"].values,
        df["Y2"].values,
        df["II1"].values,
    ), dtype=float)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# =========================================================
# 4. 物理可解释性评分
# =========================================================

def interpretability_report(expr: sp.Expr) -> Dict[str, object]:
    """
    给出一个简单、可写进论文的解释性分析：
    - 是否出现 Y
    - 是否出现 I(I+1) 或至少 I2
    - 是否出现 Y2
    - 是否出现明显不自然的交叉项 I*Y
    - 是否接近 GMO 形式:
        a + b*Y + c*II1 + d*Y2, 且 d/c ≈ -1/4
    """
    I, Y, I2, Y2, II1 = sp.symbols("I Y I2 Y2 II1")

    expanded = sp.expand(expr)

    has_Y   = expanded.has(Y)
    has_I2  = expanded.has(I2) or expanded.has(I**2)
    has_Y2  = expanded.has(Y2) or expanded.has(Y**2)
    has_II1 = expanded.has(II1)

    # 是否有交叉项 I*Y
    has_IY = False
    for term in sp.Add.make_args(expanded):
        powers = term.as_powers_dict()
        if powers.get(I, 0) != 0 and powers.get(Y, 0) != 0:
            has_IY = True
            break

    # 尝试投影到 GMO 基底: [1, Y, II1, Y2]
    # 若表达式只落在这组基底上，就能直接提取系数
    c0 = expanded.coeff(1)
    cY = expanded.coeff(Y)
    cII1 = expanded.coeff(II1)
    cY2 = expanded.coeff(Y2)

    # 去掉这四部分后是否还剩别的项
    residual = sp.expand(expanded - (c0 + cY*Y + cII1*II1 + cY2*Y2))
    within_gmo_basis = (residual == 0)

    ratio = None
    gmo_like = False
    if within_gmo_basis and cII1 != 0:
        ratio = float(sp.N(cY2 / cII1))
        # GMO 要求 cY2 / cII1 ≈ -1/4
        if abs(ratio + 0.25) < 0.10:
            gmo_like = True

    score = 0
    score += int(has_Y)
    score += int(has_Y2)
    score += int(has_II1 or has_I2)
    score += int(not has_IY)
    score += int(within_gmo_basis)
    score += int(gmo_like)

    return {
        "has_Y": has_Y,
        "has_Y2": has_Y2,
        "has_II1_or_I2": (has_II1 or has_I2),
        "has_IY_cross_term": has_IY,
        "within_gmo_basis": within_gmo_basis,
        "coef_ratio_Y2_over_II1": ratio,
        "gmo_like": gmo_like,
        "interpretability_score": score,  # 0~6，越高越好
    }


# =========================================================
# 5. 样本效率：逐步减少训练样本，看能否恢复“GMO-like”
# =========================================================

def sample_efficiency_test(
    df: pd.DataFrame,
    feature_mode: str = "raw",
    subset_sizes: List[int] = [4, 5, 6, 7, 8],
    max_trials_per_size: int = 40,
    niterations: int = 2000,
    random_seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)

    records = []
    idx_all = list(range(len(df)))

    for k in subset_sizes:
        combos = list(combinations(idx_all, k))
        rng.shuffle(combos)
        combos = combos[:min(len(combos), max_trials_per_size)]

        success = 0
        rmses = []
        complexities = []

        for subset in combos:
            train_df = df.iloc[list(subset)].reset_index(drop=True)
            try:
                model, feature_cols = fit_pysr(
                    train_df,
                    feature_mode=feature_mode,
                    niterations=niterations,
                    random_state=random_seed,
                )
                expr = substitute_feature_names(get_best_sympy_expr(model), feature_cols)

                # 在完整 8 个点上测试泛化 RMSE
                y_pred_full = evaluate_expr_on_df(expr, df)
                y_true_full = df["M"].values
                full_rmse = rmse(y_true_full, y_pred_full)

                rep = interpretability_report(expr)
                if rep["gmo_like"]:
                    success += 1

                rmses.append(full_rmse)
                complexities.append(expression_complexity(expr))

            except Exception:
                continue

        records.append({
            "n_train": k,
            "n_trials": len(combos),
            "gmo_like_success_rate": success / max(len(combos), 1),
            "mean_fullset_rmse": np.mean(rmses) if rmses else np.nan,
            "mean_complexity": np.mean(complexities) if complexities else np.nan,
        })

    return pd.DataFrame(records)


# =========================================================
# 6. KAN 指标：把你的结果转换成可比较表
# =========================================================

def build_kan_metrics(df: pd.DataFrame, kan: KANResult) -> Dict[str, object]:
    y_true = df["M"].values

    expr = None
    complexity = None
    interp = None
    y_pred = None

    if kan.formula_str is not None:
        I, Y = sp.symbols("I Y")
        local_dict = {"I": I, "Y": Y}
        expr = sp.expand(sp.sympify(kan.formula_str, locals=local_dict))
        complexity = expression_complexity(expr)

        # 为了复用 interpretability_report，把 I(I+1) 显式替成 II1
        II1 = sp.Symbol("II1")
        expr_for_report = sp.expand(expr.subs(I*(I+1), II1))
        interp = interpretability_report(expr_for_report)

        f = sp.lambdify((I, Y), expr, "numpy")
        y_pred = np.array(f(df["I"].values, df["Y"].values), dtype=float)

    elif kan.predictions is not None:
        y_pred = np.array([kan.predictions[name] for name in df["name"]], dtype=float)

    rmse_val = None
    if y_pred is not None:
        rmse_val = rmse(y_true, y_pred)

    last_train_rmse = None
    last_test_rmse = None
    if kan.train_loss_history:
        if kan.loss_is_mse:
            last_train_rmse = float(np.sqrt(kan.train_loss_history[-1]))
        else:
            last_train_rmse = float(kan.train_loss_history[-1])
    if kan.test_loss_history:
        if kan.loss_is_mse:
            last_test_rmse = float(np.sqrt(kan.test_loss_history[-1]))
        else:
            last_test_rmse = float(kan.test_loss_history[-1])

    return {
        "method": "KAN",
        "formula": str(expr) if expr is not None else None,
        "rmse_fullset": rmse_val,
        "complexity": complexity,
        "interpretability": interp,
        "last_train_rmse": last_train_rmse,
        "last_test_rmse": last_test_rmse,
    }


# =========================================================
# 7. 运行主程序
# =========================================================

def main():
    df = build_baryon_dataset()
    print("=== Dataset ===")
    print(df[["name", "multiplet", "Y", "I", "M"]], "\n")

    # -----------------------------------------------------
    # A. 填你的 KAN 结果
    # -----------------------------------------------------
    # 你图 1 的 octet 公式是：
    # M8 = -188.26 Y + 39.14 I(I+1) - 17.03 Y^2 + 1115.50
    #
    # 若你有 decuplet 或统一公式，请改成最终论文里的那条。
    # 如果暂时只有 octet 式，不要把它和 8 点全数据 RMSE 放在同一表里；
    # 应分成 octet-only 比较。
    #
    # 这里只演示格式。
    kan_result = KANResult(
        formula_str="-188.26*Y + 39.14*I*(I+1) - 17.03*Y**2 + 1115.50",
        predictions=None,
        train_loss_history=[1.27e-2, 4.60e-3, 7.87e-4, 8.79e-3, 4.04e-3, 3.64e-9, 5.19e-8, 2.92e-11],
        test_loss_history =[1.29e-2, 4.60e-3, 7.85e-4, 8.81e-3, 4.05e-3, 1.37e-9, 5.32e-10, 9.99e-13],
        loss_is_mse=True,
    )
    kan_metrics = build_kan_metrics(df[df["multiplet"] == "octet"].reset_index(drop=True), kan_result)

    # -----------------------------------------------------
    # B. PySR：raw 模式（主基线）
    # -----------------------------------------------------
    octet_df = df[df["multiplet"] == "octet"].reset_index(drop=True)

    model_raw, raw_cols = fit_pysr(octet_df, feature_mode="raw", niterations=3000, random_state=0)
    expr_raw = substitute_feature_names(get_best_sympy_expr(model_raw), raw_cols)
    pred_raw = evaluate_expr_on_df(expr_raw, octet_df)
    rmse_raw = rmse(octet_df["M"].values, pred_raw)
    comp_raw = expression_complexity(expr_raw)
    interp_raw = interpretability_report(expr_raw)

    print("=== PySR (raw features: I, Y) ===")
    print("Expression:", expr_raw)
    print("RMSE:", rmse_raw)
    print("Complexity:", comp_raw)
    print("Interpretability:", interp_raw)
    print()

    # -----------------------------------------------------
    # C. PySR：guided 模式（附加参考，不建议作为主结论）
    # -----------------------------------------------------
    model_guided, guided_cols = fit_pysr(octet_df, feature_mode="guided", niterations=3000, random_state=0)
    expr_guided = substitute_feature_names(get_best_sympy_expr(model_guided), guided_cols)
    pred_guided = evaluate_expr_on_df(expr_guided, octet_df)
    rmse_guided = rmse(octet_df["M"].values, pred_guided)
    comp_guided = expression_complexity(expr_guided)
    interp_guided = interpretability_report(expr_guided)

    print("=== PySR (guided features: I, Y, I2, Y2, II1) ===")
    print("Expression:", expr_guided)
    print("RMSE:", rmse_guided)
    print("Complexity:", comp_guided)
    print("Interpretability:", interp_guided)
    print()

    # -----------------------------------------------------
    # D. 样本效率
    # -----------------------------------------------------
    se_raw = sample_efficiency_test(
        octet_df,
        feature_mode="raw",
        subset_sizes=[2, 3, 4],
        max_trials_per_size=20,
        niterations=2000,
        random_seed=0,
    )

    se_guided = sample_efficiency_test(
        octet_df,
        feature_mode="guided",
        subset_sizes=[2, 3, 4],
        max_trials_per_size=20,
        niterations=2000,
        random_seed=0,
    )

    print("=== Sample efficiency: PySR raw ===")
    print(se_raw, "\n")

    print("=== Sample efficiency: PySR guided ===")
    print(se_guided, "\n")

    # -----------------------------------------------------
    # E. 汇总表
    # -----------------------------------------------------
    summary_rows = [
        {
            "Method": "KAN (your formula, octet)",
            "RMSE": kan_metrics["rmse_fullset"],
            "Complexity": kan_metrics["complexity"],
            "InterpretabilityScore": None if kan_metrics["interpretability"] is None else kan_metrics["interpretability"]["interpretability_score"],
            "GMO_like": None if kan_metrics["interpretability"] is None else kan_metrics["interpretability"]["gmo_like"],
            "LastTrainRMSE": kan_metrics["last_train_rmse"],
            "LastTestRMSE": kan_metrics["last_test_rmse"],
        },
        {
            "Method": "PySR raw (octet)",
            "RMSE": rmse_raw,
            "Complexity": comp_raw,
            "InterpretabilityScore": interp_raw["interpretability_score"],
            "GMO_like": interp_raw["gmo_like"],
            "LastTrainRMSE": None,
            "LastTestRMSE": None,
        },
        {
            "Method": "PySR guided (octet)",
            "RMSE": rmse_guided,
            "Complexity": comp_guided,
            "InterpretabilityScore": interp_guided["interpretability_score"],
            "GMO_like": interp_guided["gmo_like"],
            "LastTrainRMSE": None,
            "LastTestRMSE": None,
        },
    ]

    summary_df = pd.DataFrame(summary_rows)
    print("=== Summary table ===")
    print(summary_df)

    # 保存
    summary_df.to_csv("comparison_summary.csv", index=False)
    se_raw.to_csv("sample_efficiency_pysr_raw.csv", index=False)
    se_guided.to_csv("sample_efficiency_pysr_guided.csv", index=False)


if __name__ == "__main__":
    main()