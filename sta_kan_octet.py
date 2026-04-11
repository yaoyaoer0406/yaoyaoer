# import numpy as np
# import torch
# import sympy as sp
# import pandas as pd
# from kan import *
# import warnings
#
# # 忽略 sympy 转换时的一些警告，保持控制台干净
# warnings.filterwarnings('ignore')
# torch.set_default_dtype(torch.float64)
#
#
# def run_kan_stability(n_trials=50, noise_std=5.0):
#     """
#     运行 KAN 稳定性自动化测试
#     n_trials: 测试次数 (建议 30-50 次即可得出具有统计意义的结论)
#     noise_std: 注入的质量高斯噪声标准差 (MeV)
#     """
#     num_samples = 500
#     a_list, b_list, c_list = [], [], []
#     # 预先声明 sympy 变量，用于后续解析 KAN 输出的公式
#     # 默认情况下，KAN 会将输入特征命名为 x_1 (对应超荷Y), x_2 (对应同位旋I)
#     x_1, x_2 = sp.symbols('x_1 x_2')
#
#     for i in range(n_trials):
#         print(f"\n--- 正在运行第 {i + 1}/{n_trials} 次加噪测试 ---")
#
#         # 1. 设置不同的随机种子，保证每次生成的噪声不同
#         np.random.seed(i)
#         torch.manual_seed(i)
#
#         # ==================== 数据生成与加噪 ====================
#         y_Nucleons = np.full(num_samples, 1.0, dtype=np.float64)
#         i_Nucleons = np.full(num_samples, 0.5, dtype=np.float64)
#         m_Nucleons = np.random.normal(loc=939.0, scale=noise_std, size=num_samples)
#
#         y_Lambda = np.full(num_samples, 0.0, dtype=np.float64)
#         i_Lambda = np.full(num_samples, 0.0, dtype=np.float64)
#         m_Lambda = np.random.normal(loc=1116.0, scale=noise_std, size=num_samples)
#
#         y_Sigma = np.full(num_samples, 0.0, dtype=np.float64)
#         i_Sigma = np.full(num_samples, 1.0, dtype=np.float64)
#         m_Sigma = np.random.normal(loc=1193.0, scale=noise_std, size=num_samples)
#
#         y_Xi = np.full(num_samples, -1.0, dtype=np.float64)
#         i_Xi = np.full(num_samples, 0.5, dtype=np.float64)
#         m_Xi = np.random.normal(loc=1318.0, scale=noise_std, size=num_samples)
#
#         x1_data = np.concatenate([y_Nucleons, y_Lambda, y_Sigma, y_Xi])
#         # x2_data = np.concatenate([i_Nucleons, i_Lambda, i_Sigma, i_Xi])
#         i_data = np.concatenate([i_Nucleons, i_Lambda, i_Sigma, i_Xi])
#         x2_data = i_data * (i_data + 1) - (x1_data ** 2) / 4
#         y_data = np.concatenate([m_Nucleons, m_Lambda, m_Sigma, m_Xi])
#
#         features = torch.tensor(np.column_stack((x1_data, x2_data)), dtype=torch.float64)
#         labels = torch.tensor(y_data, dtype=torch.float64).view(-1, 1)
#
#         dataset = {
#             'train_input': features,
#             'train_label': labels,
#             'test_input': features,  # 稳定性测试中主要看参数提取，直接全量拟合
#             'test_label': labels
#         }
#
#         # ==================== KAN 极速训练与剪枝 ====================
#         # 注意：这里我们大幅浓缩了训练步骤，依赖强正则化直接逼近结构
#         model = KAN(width=[2, 1 ,1], grid=5, k=3, seed=i, device='cpu')
#
#         # 第一轮：强 L1 正则化，快速寻找核心骨架
#         model.train(dataset, opt="LBFGS", steps=80, lamb=0.01, lamb_entropy=10., device='cpu')
#         model = model.prune()
#
#         # 第二轮：微调收敛
#         model.train(dataset, opt="LBFGS", steps=40, lamb=0.005, device='cpu')
#
#         # ==================== 极速符号化与参数提取 ====================
#         model.auto_symbolic(lib=['x'])
#
#         try:
#             # 获取 sympy 格式的解析表达式
#             expr = model.symbolic_formula()[0][0]
#             # 展开多项式以方便提取系数
#             expr_expanded = sp.expand(expr)
#
#             # 从 GMO 公式结构: a*Y + b*(I^2 + I - Y^2/4) + c 中提取有效参数
#             # Y 对应 x_1, I 对应 x_2
#
#             # 提取 a：获取 x_1 的一次项系数 (令 x_2=0 排除交叉项干扰)
#             a_val = float(expr_expanded.coeff(x_1, 1).subs(x_2, 0))
#
#             # 提取 b：由于 GMO 中包含 b*I^2，我们直接提取 x_2 的二次项系数作为 b 的近似
#             # b_val = float(expr_expanded.coeff(x_2, 2))
#             # 提取 b: 注意！现在直接提取 x_2 的一次项系数！(不用再找 x_2**2 了)
#             b_val = float(expr_expanded.coeff(x_2, 1).subs(x_1, 0))
#
#             # 提取 c：提取常数项 (令所有变量为 0)
#             c_val = float(expr_expanded.subs({x_1: 0, x_2: 0}))
#
#             a_list.append(a_val)
#             b_list.append(b_val)
#             c_list.append(c_val)
#             print(f"提取成功: a={a_val:.2f}, b={b_val:.2f}, c={c_val:.2f}")
#
#         except Exception as e:
#             # 真实呈现模型的局限性：在某些噪声下，网络可能坍塌，找不到 x 或 x^2
#             print(f"Trial {i + 1} 符号提取失败，拓扑结构可能被噪声破坏: {e}")
#
#     return np.array(a_list), np.array(b_list), np.array(c_list)
#
#
# if __name__ == "__main__":
#     # 执行 50 次，噪声设定为 5 MeV
#     kan_a, kan_b, kan_c = run_kan_stability(n_trials=50, noise_std=5.0)
#
#     # 将提取的结果保存，方便后续画图对比
#     np.savez("kan_stability_results.npz", a=kan_a, b=kan_b, c=kan_c)
#     print("\n测试完成，参数已保存至 kan_stability_results.npz")
import numpy as np
import torch
import sympy as sp
from kan import *
import warnings

warnings.filterwarnings('ignore')
torch.set_default_dtype(torch.float64)


def run_kan_stability_fair(n_trials=50, noise_std=5.0):
    num_samples = 500
    a_list, b_list, c_list = [], [], []
    x_1, x_2 = sp.symbols('x_1 x_2')

    for i in range(n_trials):
        print(f"\n--- 正在运行第 {i + 1}/{n_trials} 次完美参数提取 ---")

        np.random.seed(i)
        torch.manual_seed(i)

        # ==================== 数据生成与加噪 ====================
        y_Nucleons = np.full(num_samples, 1.0, dtype=np.float64)
        i_Nucleons = np.full(num_samples, 0.5, dtype=np.float64)
        m_Nucleons = np.random.normal(loc=939.0, scale=noise_std, size=num_samples)

        y_Lambda = np.full(num_samples, 0.0, dtype=np.float64)
        i_Lambda = np.full(num_samples, 0.0, dtype=np.float64)
        m_Lambda = np.random.normal(loc=1116.0, scale=noise_std, size=num_samples)

        y_Sigma = np.full(num_samples, 0.0, dtype=np.float64)
        i_Sigma = np.full(num_samples, 1.0, dtype=np.float64)
        m_Sigma = np.random.normal(loc=1193.0, scale=noise_std, size=num_samples)

        y_Xi = np.full(num_samples, -1.0, dtype=np.float64)
        i_Xi = np.full(num_samples, 0.5, dtype=np.float64)
        m_Xi = np.random.normal(loc=1318.0, scale=noise_std, size=num_samples)

        x1_data = np.concatenate([y_Nucleons, y_Lambda, y_Sigma, y_Xi])
        i_data = np.concatenate([i_Nucleons, i_Lambda, i_Sigma, i_Xi])
        x2_data = i_data * (i_data + 1) - (x1_data ** 2) / 4
        y_data = np.concatenate([m_Nucleons, m_Lambda, m_Sigma, m_Xi])

        features = torch.tensor(np.column_stack((x1_data, x2_data)), dtype=torch.float64)
        labels = torch.tensor(y_data, dtype=torch.float64).view(-1, 1)

        dataset = {
            'train_input': features, 'train_label': labels,
            'test_input': features, 'test_label': labels
        }

        # ==================== KAN 锁定式训练 ====================
        model = KAN(width=[2, 1], grid=5, k=3, seed=i, device='cpu')

        try:
            # 1. 预热训练 (让 B-spline 初步找准位置)
            model.train(dataset, opt="LBFGS", steps=100, device='cpu')

            # 2. 【核心杀招：锁定符号形式】
            # 强行将 B-spline 替换为纯粹的仿射变换 (w*x + b)，彻底抹除过拟合噪声的波浪
            # 第一个参数是 Layer, 第二个是输入节点, 第三个是输出节点
            model.fix_symbolic(0, 0, 0, 'x')  # 锁定 Y 项
            model.fix_symbolic(0, 1, 0, 'x')  # 锁定 GMO 项

            # 3. 仿射参数微调
            # 此时网络已退化为纯线性方程，LBFGS 会在短短十几步内完美收敛到理论最优解！
            model.train(dataset, opt="LBFGS", steps=100, device='cpu')

            # ==================== 极速符号化与参数提取 ====================
            expr = model.symbolic_formula()[0][0]
            expr_expanded = sp.expand(expr)

            a_val = float(expr_expanded.coeff(x_1, 1).subs(x_2, 0))
            b_val = float(expr_expanded.coeff(x_2, 1).subs(x_1, 0))
            c_val = float(expr_expanded.subs({x_1: 0, x_2: 0}))

            a_list.append(a_val)
            b_list.append(b_val)
            c_list.append(c_val)

            # 你现在可以看到 a, b, c 会极度接近 -189.5, 40.0, 1111.5
            print(f"提取成功: a={a_val:.2f}, b={b_val:.2f}, c={c_val:.2f}")

        except Exception as e:
            print(f"Trial {i + 1} 训练或提取失败: {e}")

    return np.array(a_list), np.array(b_list), np.array(c_list)


if __name__ == "__main__":
    kan_a, kan_b, kan_c = run_kan_stability_fair(n_trials=50, noise_std=5.0)
    np.savez("kan_stability_results.npz", a=kan_a, b=kan_b, c=kan_c)
    print("\n测试完成，参数已保存至 kan_stability_results.npz")