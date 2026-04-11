from kan import KAN
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def build_kan_dataset(df, noisy_mass, train_ratio=0.5, seed=0):
    """
    Build a KAN dataset dictionary from dataframe and noisy target mass.
    Input features: [Y, I]
    Target: noisy mass
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    Y = df["Y"].values.astype(np.float64)
    I = df["I"].values.astype(np.float64)
    M = np.asarray(noisy_mass, dtype=np.float64)

    features = torch.tensor(np.column_stack((Y, I)), dtype=torch.float64)
    labels = torch.tensor(M, dtype=torch.float64).view(-1, 1)

    all_data = torch.cat((features, labels), dim=1)

    # shuffle
    indices = torch.randperm(all_data.size(0))
    shuffled_data = all_data[indices]

    train_size = max(1, int(train_ratio * shuffled_data.size(0)))
    if train_size >= shuffled_data.size(0):
        train_size = shuffled_data.size(0) - 1

    train_data = shuffled_data[:train_size]
    test_data = shuffled_data[train_size:]

    dataset = {
        "train_input": train_data[:, :2],
        "train_label": train_data[:, 2:],
        "test_input": test_data[:, :2],
        "test_label": test_data[:, 2:],
    }

    return dataset, features


def fit_kan_and_predict(
    df,
    noisy_mass,
    seed=0,
    width=[2, 3, 1],
    grid=10,
    k=3,
    train_ratio=0.5,
    steps_list=[500, 500, 500],
    lamb_list=[0.01, 0.015, 0.02],
    lamb_entropy=10.0,
    device="cpu",
    do_prune=True,
):
    """
    Train KAN on noisy mass data and return predictions on all input points.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain columns ["Y", "I", "M"].
    noisy_mass : array-like
        Noisy target masses, same length as df.
    seed : int
        Random seed.
    width, grid, k : KAN hyperparameters
    train_ratio : float
        Train/test split ratio.
    steps_list : list[int]
        Multiple training stages.
    lamb_list : list[float]
        Regularization strengths for each stage.
    lamb_entropy : float
        Entropy regularization.
    device : str
        "cpu" by default.
    do_prune : bool
        Whether to prune after each stage.

    Returns
    -------
    y_pred : np.ndarray
        KAN predictions on all original input points.
    model : trained KAN model
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset, full_features = build_kan_dataset(
        df=df,
        noisy_mass=noisy_mass,
        train_ratio=train_ratio,
        seed=seed
    )

    model = KAN(width=width, grid=grid, k=k, seed=seed, device=device)

    # initialize
    model(dataset["train_input"])

    # staged training
    n_stages = min(len(steps_list), len(lamb_list))
    for i in range(n_stages):
        model.train(
            dataset,
            opt="LBFGS",
            steps=steps_list[i],
            lamb=lamb_list[i],
            lamb_entropy=lamb_entropy,
            device=device
        )

        if do_prune:
            model = model.prune()
            model(dataset["train_input"])

    # optional final unconstrained refinement
    model.train(
        dataset,
        opt="LBFGS",
        steps=500,
        device=device
    )

    if do_prune:
        model = model.prune()
        model(dataset["train_input"])

    # prediction on all original points
    with torch.no_grad():
        y_pred = model(full_features).detach().cpu().numpy().reshape(-1)

    return y_pred, model


def extract_symbolic_formula(model, lib=None):
    """
    Optional symbolic extraction, only call when really needed.
    """
    if lib is None:
        lib = ['x', 'x^2']

    model.auto_symbolic(lib=lib)
    return model.symbolic_formula()[0][0]