# import numpy as np
# import matplotlib.pyplot as plt
# import pandas as pd
#
# def stability_test(df, n_trials=10, noise_std=5):
#
#     masses = df["M"].values
#
#     a_list = []
#     b_list = []
#     c_list = []
#
#     for _ in range(n_trials):
#
#         noisy_mass = masses + np.random.normal(0, noise_std, size=len(masses))
#
#         Y = df["Y"].values
#         gmo = df["gmo_term"].values
#
#         X = np.column_stack([Y, gmo, np.ones(len(Y))])
#
#         params, *_ = np.linalg.lstsq(X, noisy_mass, rcond=None)
#
#         a_list.append(params[0])
#         b_list.append(params[1])
#         c_list.append(params[2])
#
#     return np.array(a_list), np.array(b_list), np.array(c_list)
#
# def plot_param_hist(params, label, save_name):
#
#     plt.figure(figsize=(6,4))
#
#     plt.hist(params, bins=30)
#
#     plt.xlabel(label)
#     plt.ylabel("Frequency")
#
#     plt.title(f"Parameter stability(σ = 5 MeV noise): {label}")
#
#     plt.grid(alpha=0.3)
#
#     plt.savefig(save_name, dpi=300, bbox_inches="tight")
#     plt.close()
#
#     print(f"Saved {save_name}")
#
# def main():
#     octet = pd.read_csv("octet_ls_results.csv")
#     decuplet = pd.read_csv("decuplet_ls_results.csv")
#
#     a, b, c = stability_test(octet)
#
#     plot_param_hist(a, "a", "octet_param_a.png")
#     plot_param_hist(b, "b", "octet_param_b.png")
#     plot_param_hist(c, "c", "octet_param_c.png")
# if __name__ == "__main__":
#     main()
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def stability_test(df, n_trials=500, noise_std=5):
    """
    注意：为了得到平滑的权重分布（钟形曲线），
    我将 n_trials 默认值从 10 提高到了 500。
    """
    masses = df["M"].values

    a_list = []
    b_list = []
    c_list = []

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


def plot_param_stability(params, label, true_val, save_name):
    plt.figure(figsize=(7, 4.5))

    # 计算均值和标准差，用于绘制理论高斯权重曲线
    mu = np.mean(params)
    sigma = np.std(params)

    # 1. 计算直方图，并将最大频数归一化为 1 (实现纵坐标 0-1 的权重感)
    counts, bins = np.histogram(params, bins=30)
    max_count = np.max(counts)
    weights = counts / max_count  # 归一化为 0~1 的权重

    # 绘制归一化后的柱状图
    plt.bar(bins[:-1], weights, width=np.diff(bins), align='edge',
            alpha=0.6, color='#1f77b4', edgecolor='white', label='Distribution')

    # 2. 绘制高斯包络线 (最高点强制为1)，完美契合"越靠近中心权重越高"
    x_axis = np.linspace(true_val - 4 * sigma, true_val + 4 * sigma, 200)
    # 标准高斯函数去掉前面的常数项，使其最高点刚好为 1
    y_axis = np.exp(-0.5 * ((x_axis - mu) / sigma) ** 2)
    plt.plot(x_axis, y_axis, 'k-', lw=2, alpha=0.8, label='Gaussian Fit')

    # 3. 绘制无噪声理论值 (True Value) 的红色基准线
    plt.axvline(true_val, color='red', linestyle='--', lw=2, label=f'Base ({true_val})')

    # 4. 强制横坐标以 True Value 为中心绝对对称
    # 找到所有参数中偏离理论值最大的距离
    max_dev = max(abs(np.min(params) - true_val), abs(np.max(params) - true_val))
    # 左右各留出 1.2 倍的余量，保证图像绝对居中且不拥挤
    plt.xlim(true_val - 1.2 * max_dev, true_val + 1.2 * max_dev)

    # 纵坐标限制在 0 - 1.1 之间，留出一点顶部空间
    plt.ylim(0, 1.1)

    # 设置图表标签
    plt.xlabel(f"Parameter {label}")
    plt.ylabel("Relative Weight (0 - 1)")
    plt.title(f"Parameter Stability (σ = 5 MeV noise): {label}")

    plt.grid(alpha=0.3)
    plt.legend(loc='upper right')

    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved {save_name} (Center: {true_val})")


def main():
    # 这里假设你已经有了 octet_ls_results.csv 数据
    # 如果代码运行报错找不到文件，请确保路径正确
    try:
        octet = pd.read_csv("octet_ls_results.csv")
    except FileNotFoundError:
        print("未找到文件，请确保 octet_ls_results.csv 在同级目录下。")
        return

    # 运行 500 次加噪测试以获得平滑的高斯分布
    a, b, c = stability_test(octet, n_trials=500, noise_std=5)

    # 传入你通过无噪声最小二乘法得到的理论基准值
    plot_param_stability(a, "a", -189.5001, "octet_param_a.png")
    plot_param_stability(b, "b", 40.0001, "octet_param_b.png")
    plot_param_stability(c, "c", 1111.4999, "octet_param_c.png")


if __name__ == "__main__":
    main()