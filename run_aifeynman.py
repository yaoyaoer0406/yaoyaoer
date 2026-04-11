import os
import numpy as np
import aifeynman


def generate_minimal_augmented_dataset(filename, data, multiply_factor=250):
    with open(filename, "w") as f:
        for _ in range(multiply_factor):
            for d in data:
                # 1. 给输入注入连续噪声，把台阶变成平缓的斜坡
                Y_noisy = d["Y"] + np.random.normal(0, 1e-4)
                I_noisy = d["I"] + np.random.normal(0, 1e-4)

                # 2. 计算 I(I+1)
                II1_noisy = I_noisy * (I_noisy + 1)

                # 3. 给输出质量加噪声
                M_noisy = d["M"] + np.random.normal(0, 1e-4)

                # 只保留两个输入特征：Y, I(I+1)
                f.write(f"{Y_noisy} {II1_noisy} {M_noisy}\n")


octet_data = [
    {"name": "N", "Y": 1.0, "I": 0.5, "M": 939.0},
    {"name": "Lambda", "Y": 0.0, "I": 0.0, "M": 1116.0},
    {"name": "Sigma", "Y": 0.0, "I": 1.0, "M": 1193.0},
    {"name": "Xi", "Y": -1.0, "I": 0.5, "M": 1318.0},
]

PATH = "./"
BF_TRY_TIME = 60
POLYFIT_DEG = 2
NN_EPOCHS = 100

OPS_FILE = "simple_ops.txt"  # 里面只有 + - *

if __name__ == "__main__":
    filename = "octet_augmented_baseline.txt"
    generate_minimal_augmented_dataset(filename, octet_data, multiply_factor=250)

    print(f"=== Running AI Feynman Baseline on {filename} ===")
    print(f"Data shape: 2 Inputs (Y, I(I+1)), 1 Output (M)")

    aifeynman.run_aifeynman(
        PATH,
        filename,
        BF_TRY_TIME,
        OPS_FILE,
        polyfit_deg=POLYFIT_DEG,
        NN_epochs=NN_EPOCHS
    )

    print("=== Finished ===")