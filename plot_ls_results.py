import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
octet = pd.read_csv("octet_ls_results.csv")
decuplet = pd.read_csv("decuplet_ls_results.csv")

def kan_octet_mass(Y, I):
    return -188.26 * Y + 39.14 * I * (I + 1) - 17.03 * Y**2 + 1115.50


def kan_decuplet_mass(Y, I):
    return -90.5 * Y**2 - 672.27 * Y + 689.73 + 348.03 * I * (I + 1)

octet["M_kan"] = octet.apply(lambda row: kan_octet_mass(row["Y"], row["I"]), axis=1)
decuplet["M_kan"] = decuplet.apply(lambda row: kan_decuplet_mass(row["Y"], row["I"]), axis=1)

def plot_true_vs_pred(df, title, save_name):

    names = df["name"].values
    true_m = df["M"].values
    ls_m = df["M_pred"].values
    kan_m = df["M_kan"].values

    x = range(len(names))

    plt.figure(figsize=(8,5))

    plt.scatter(x, true_m, label="True mass", s=80)
    plt.scatter(x, ls_m, label="Least-squares fit", s=80, marker="x")
    plt.scatter(x, kan_m, label="KAN fit", s=80, marker="^")

    for i,name in enumerate(names):
        plt.text(i, true_m[i] + 5, name, ha="center")

    plt.xticks(list(x), names)
    plt.ylabel("Mass (MeV/$c^2$)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_name}")


plot_true_vs_pred(
    octet,
    "Octet: true vs least-squares vs KAN",
    "octet_ls_kan_fit.png"
)

plot_true_vs_pred(
    decuplet,
    "Decuplet: true vs least-squares vs KAN",
    "decuplet_ls_kan_fit.png"
)

print("Plots saved.")

octet.to_csv("octet_ls_kan_results.csv", index=False)
decuplet.to_csv("decuplet_ls_kan_results.csv", index=False)