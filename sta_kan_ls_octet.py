import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def stability_test_ls(df, n_trials=500, noise_std=5):
    """重新定义 LS 的测试函数，方便在这个脚本里一键运行"""
    masses = df["M"].values
    a_list, b_list, c_list = [], [], []

    # 固定随机种子保证 LS 每次画图的背景蓝图也是一致的
    np.random.seed(42)

    for _ in range(n_trials):
        noisy_mass = masses + np.random.normal(0, noise_std, size=len(masses))
        Y = df["Y"].values
        gmo = df["gmo_term"].values
        X = np.column_stack([Y, gmo, np.ones(len(Y))])
        params, *_ = np.linalg.lstsq(X, noisy_mass, rcond=None)

        a_list.append(params[0])
        b_list.append(params[1])
        c_list.append(params[2])

    return np.array(a_list), np.array(b_list), np.array(c_list)


def plot_dual_stability(ls_params, kan_params, label, true_val, save_name):
    plt.figure(figsize=(8, 5))

    # 清理 KAN 可能提取失败导致的 NaN 值
    kan_params = kan_params[~np.isnan(kan_params)]

    # ==================== 1. 绘制最小二乘法 (蓝色) ====================
    mu_ls = np.mean(ls_params)
    sigma_ls = np.std(ls_params) + 1e-9  # 防止除零

    counts_ls, bins_ls = np.histogram(ls_params, bins=30)
    weights_ls = counts_ls / np.max(counts_ls)

    plt.bar(bins_ls[:-1], weights_ls, width=np.diff(bins_ls), align='edge',
            alpha=0.5, color='#1f77b4', edgecolor='white', label='Least Squares (500 trials)')

    # LS 的高斯拟合线
    x_axis_ls = np.linspace(true_val - 4 * sigma_ls, true_val + 4 * sigma_ls, 200)
    y_axis_ls = np.exp(-0.5 * ((x_axis_ls - mu_ls) / sigma_ls) ** 2)
    plt.plot(x_axis_ls, y_axis_ls, color='#1f77b4', lw=2, label='LS Gaussian Fit')

    # ==================== 2. 绘制 KAN (橙色) ====================
    if len(kan_params) > 0:
        mu_kan = np.mean(kan_params)
        sigma_kan = np.std(kan_params) + 1e-9

        # KAN 样本少(50次)，适当减少 bins 的数量让柱状图更饱满
        counts_kan, bins_kan = np.histogram(kan_params, bins=15)
        weights_kan = counts_kan / np.max(counts_kan)

        plt.bar(bins_kan[:-1], weights_kan, width=np.diff(bins_kan), align='edge',
                alpha=0.6, color='#ff7f0e', edgecolor='white', label='KAN (50 trials)')

        # KAN 的高斯拟合线
        # x轴范围取两者中较宽的那个，保证两条曲线都能画全
        max_sigma = max(sigma_ls, sigma_kan)
        x_axis_kan = np.linspace(true_val - 4 * max_sigma, true_val + 4 * max_sigma, 200)
        y_axis_kan = np.exp(-0.5 * ((x_axis_kan - mu_kan) / sigma_kan) ** 2)
        plt.plot(x_axis_kan, y_axis_kan, color='#ff7f0e', lw=2.5, linestyle='-', label='KAN Gaussian Fit')
    else:
        print(f"警告: KAN 参数 {label} 全局为空，无法绘制！")

    # ==================== 3. 绘制真实基准线 (红色虚线) ====================
    plt.axvline(true_val, color='red', linestyle='--', lw=2, label=f'True Value ({true_val})')

    # ==================== 4. 图像格式美化 ====================
    # 强制横坐标以 True Value 为中心绝对对称
    max_dev = max(abs(np.min(ls_params) - true_val), abs(np.max(ls_params) - true_val))
    if len(kan_params) > 0:
        max_dev = max(max_dev, abs(np.min(kan_params) - true_val), abs(np.max(kan_params) - true_val))

    plt.xlim(true_val - 1.2 * max_dev, true_val + 1.2 * max_dev)
    plt.ylim(0, 1.15)  # 留出顶部空间给图例

    plt.xlabel(f"Parameter {label}")
    plt.ylabel("Relative Weight (0 - 1)")
    plt.title(f"Stability Comparison (σ = 5 MeV noise): Parameter {label}")

    plt.grid(alpha=0.3)
    plt.legend(loc='upper right', framealpha=0.9)

    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved {save_name} (Center: {true_val})")


def main():
    # 1. 获取最小二乘法的数据
    try:
        octet = pd.read_csv("octet_ls_results.csv")
        ls_a, ls_b, ls_c = stability_test_ls(octet, n_trials=500, noise_std=5)
    except FileNotFoundError:
        print("错误: 未找到 octet_ls_results.csv，请检查路径。")
        return

    # 2. 读取我们刚才生成的 KAN 测试数据
    try:
        kan_data = np.load("kan_stability_results.npz")
        kan_a = kan_data['a']
        kan_b = kan_data['b']
        kan_c = kan_data['c']
    except FileNotFoundError:
        print("错误: 未找到 kan_stability_results.npz，请先运行上一个脚本。")
        return

    # 3. 绘制双色对比图
    plot_dual_stability(ls_params=ls_a, kan_params=kan_a, label="a", true_val=-189.5001,
                        save_name="comparison_param_a.png")
    plot_dual_stability(ls_params=ls_b, kan_params=kan_b, label="b", true_val=40.0001,
                        save_name="comparison_param_b.png")
    plot_dual_stability(ls_params=ls_c, kan_params=kan_c, label="c", true_val=1111.4999,
                        save_name="comparison_param_c.png")


if __name__ == "__main__":
    main()