import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

octet = pd.read_csv("octet_ls_kan_results.csv")
decuplet = pd.read_csv("decuplet_ls_kan_results.csv")

octet["abs_err_ls"] = abs(octet["M"] - octet["M_pred"])
octet["abs_err_kan"] = abs(octet["M"] - octet["M_kan"])

decuplet["abs_err_ls"] = abs(decuplet["M"] - decuplet["M_pred"])
decuplet["abs_err_kan"] = abs(decuplet["M"] - decuplet["M_kan"])


def plot_abs_error_compare(df, title, save_name):
    names = df["name"].values
    x = np.arange(len(names))
    width = 0.35

    plt.figure(figsize=(8, 5))

    plt.bar(x - width/2, df["abs_err_ls"].values, width=width, label="Least-squares")
    plt.bar(x + width/2, df["abs_err_kan"].values, width=width, label="KAN")

    plt.xticks(x, names)
    plt.ylabel("Absolute error (MeV/$c^2$)")
    plt.title(title)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_name}")


plot_abs_error_compare(octet, "Octet absolute error comparison", "octet_abs_error_compare.png")
plot_abs_error_compare(decuplet, "Decuplet absolute error comparison", "decuplet_abs_error_compare.png")