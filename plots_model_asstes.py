from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

def plot_train_test_roc(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    title="ROC Curve (Train vs Test)",
    figsize=(6, 6),
    train_label="Train",
    test_label="Test"
):
    """
    Compute ROC curves on training and test sets using a fitted model,
    and plot them on the same figure.
    """
    # Predicted probabilities
    proba_train = model.predict_proba(X_train)[:, 1]
    proba_test  = model.predict_proba(X_test)[:, 1]

    # ROC + AUC
    fpr_train, tpr_train, _ = roc_curve(y_train, proba_train)
    auc_train = auc(fpr_train, tpr_train)

    fpr_test, tpr_test, _ = roc_curve(y_test, proba_test)
    auc_test = auc(fpr_test, tpr_test)

    # Plotting
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        fpr_train, tpr_train,
        color="steelblue",
        lw=2,
        label=f"{train_label} (AUC = {auc_train:.3f})"
    )
    ax.plot(
        fpr_test, tpr_test,
        color="darkorange",
        lw=2,
        label=f"{test_label} (AUC = {auc_test:.3f})"
    )

    # Diagonal reference line
    ax.plot([0, 1], [0, 1], "k--", lw=1)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")

    plt.tight_layout()
    return fig, ax



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils import resample
from scipy.interpolate import make_interp_spline
from statsmodels.nonparametric.smoothers_lowess import lowess

def plot_smooth_calibration(
    model,
    X,
    y,
    n_bootstraps=0,
    title="Smooth Calibration Curve",
    figsize=(6, 6),
    label="Apparent"
):
    """
    Plot a smooth calibration curve for a fitted model on (X, y).

    Parameters
    ----------
    model : fitted binary classifier
        Must have a predict_proba method.
    X : array-like
        Feature matrix.
    y : array-like
        True labels.
    n_bootstraps : int, default 0
        If > 0, also plot the bias-corrected bootstrap mean curve.
    title : str
        Figure title.
    figsize : tuple
        Figure size.
    label : str
        Legend label for the apparent curve.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    y_true = np.asarray(y)
    y_prob = model.predict_proba(X)[:, 1]

    def loess_fit(x, y, frac=0.2):
        df = pd.DataFrame({'x': x, 'y': y})
        df = df.groupby('x', as_index=False).mean()  # Deduplicate
        if len(df) < 4:
            return df['x'].values, df['y'].values
        smooth = lowess(df['y'], df['x'], frac=frac, return_sorted=True)
        return smooth[:, 0], smooth[:, 1]

    fig, ax = plt.subplots(figsize=figsize)

    # ---- Apparent curve (original) ----
    sort_idx = np.argsort(y_prob)
    x = y_prob[sort_idx]
    y_ = y_true[sort_idx]

    window = 50 if len(x) > 200 else max(10, len(x) // 10)
    avg_x = np.array([np.mean(x[i:i+window]) for i in range(len(x) - window)])
    avg_y = np.array([np.mean(y_[i:i+window]) for i in range(len(x) - window)])
    x_smooth, y_smooth = loess_fit(avg_x, avg_y)

    # Apparent curve: darkorange
    ax.plot(x_smooth, y_smooth, color="darkorange", label=label)

    # ---- Bias-corrected bootstrap mean curve (optional) ----
    if n_bootstraps > 0:
        preds_boot = []
        x_target = np.linspace(0, 1, 300)
        for _ in range(n_bootstraps):
            idx = resample(np.arange(len(y_true)), replace=True)
            yb = y_true[idx]
            pb = y_prob[idx]

            sort_idx = np.argsort(pb)
            xb = pb[sort_idx]
            yb_ = yb[sort_idx]

            xb_avg = np.array([np.mean(xb[i:i+window]) for i in range(len(xb) - window)])
            yb_avg = np.array([np.mean(yb_[i:i+window]) for i in range(len(xb) - window)])
            xs, ys = loess_fit(xb_avg, yb_avg)

            try:
                if np.all(np.diff(xs) > 0):
                    spline = make_interp_spline(xs, ys, k=2)
                    y_interp = spline(x_target)
                    preds_boot.append(y_interp)
            except Exception:
                continue

        if len(preds_boot) > 0:
            stacked_y = np.stack(preds_boot, axis=0)
            y_mean = np.mean(stacked_y, axis=0)
            # Bias-corrected curve: steelblue
            ax.plot(x_target, y_mean, color="steelblue", label="Bias-corrected")
        else:
            print("⚠️ Unable to plot bias-corrected curve; sample size may be too small or fitting failed.")

    # ---- Ideal reference line ----
    ax.plot([0, 1], [0, 1], linestyle="--", color="lightgray", label="Ideal")

    # ---- Figure formatting ----
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.grid(False)
    ax.legend(loc="upper left")
    plt.tight_layout()

    return fig, ax


import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix_single(
    model,
    X,
    y,
    threshold=0.5,  # ← Added threshold parameter
    class_names=None,
    title="Confusion Matrix",
    figsize=(5, 4)
):
    """
    Plot a 2×2 (or multi-class) confusion matrix.

    Features:
    - Blue color gradient
    - Values displayed as row-wise percentages (horizontal direction)
    - Includes a colorbar legend
    """
    # Labels and class ordering
    y = np.asarray(y)
    if class_names is None:
        classes = np.unique(y)
        class_names = [str(c) for c in classes]
    else:
        class_names = list(class_names)
        # Fix: keep classes as numeric 0, 1 rather than strings
        unique_labels = np.unique(y)  # should be [0, 1]
        classes = unique_labels  # use numeric labels directly

    # Prediction (using probabilities with a custom threshold)
    y_prob = model.predict_proba(X)[:, 1]  # obtain positive class probabilities
    y_pred = (y_prob >= threshold).astype(int)  # apply threshold

    # Confusion matrix (rows: true, columns: predicted)
    cm = confusion_matrix(y, y_pred, labels=classes)

    # Row-wise normalization → row percentages (horizontal direction)
    with np.errstate(all="ignore"):
        cm_row_sum = cm.sum(axis=1, keepdims=True)
        cm_norm = cm / cm_row_sum
        cm_norm = np.nan_to_num(cm_norm)  # handle rows summing to zero

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)

    # Axes
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Fill in percentages
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            perc = cm_norm[i, j]
            text = f"{perc:.1%}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="black" if perc < 0.5 else "white",
                fontsize=9
            )

    # Individual colorbar as legend for each figure
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-wise proportion")

    plt.tight_layout()
    return fig, ax

def plot_train_test_confusion_matrices_separate(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    class_names=None
):
    """
    Plot separate confusion matrices for the training and test sets.

    Returns (fig_train, fig_test).
    """
    fig_train, ax_train = plot_confusion_matrix_single(
        model=model,
        X=X_train,
        y=y_train,
        class_names=class_names,
        title="Confusion Matrix (Train)"
    )

    fig_test, ax_test = plot_confusion_matrix_single(
        model=model,
        X=X_test,
        y=y_test,
        class_names=class_names,
        title="Confusion Matrix (Test)"
    )

    return fig_train, fig_test

import numpy as np
import matplotlib.pyplot as plt

def plot_train_test_dca(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    thresholds=None,
    title="Decision Curve Analysis",
    figsize=(6, 5),
    train_label="Train",
    test_label="Test"
):
    """
    Plot Train / Test DCA curves together with Treat All / Treat None on the same figure.

    The y-axis starts at 0, and the upper limit is automatically set based on the maximum net benefit.
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 100)
    eps = 1e-6

    fig, ax = plt.subplots(figsize=figsize)

    # ---- Train / Test curves ----
    all_net_benefits = []

    for X, y, label, color in [
        (X_train, y_train, train_label, "steelblue"),
        (X_test,  y_test,  test_label,  "darkorange")
    ]:
        y = np.asarray(y)
        y_proba = model.predict_proba(X)[:, 1]

        net_benefit = []
        for thresh in thresholds:
            tp = np.sum((y_proba >= thresh) & (y == 1))
            fp = np.sum((y_proba >= thresh) & (y == 0))
            n = len(y)
            nb = tp / n - fp / n * (thresh / max(1 - thresh, eps))
            net_benefit.append(nb)

        net_benefit = np.array(net_benefit)
        all_net_benefits.append(net_benefit)

        ax.plot(thresholds, net_benefit, label=label, color=color, lw=2)

    # ---- Treat All & Treat None ----
    y_all = np.concatenate([y_train, y_test])
    prevalence = np.mean(y_all)

    treat_all = []
    for t in thresholds:
        nb_all = prevalence - (1 - prevalence) * (t / max(1 - t, eps))
        treat_all.append(nb_all)
    treat_all = np.array(treat_all)
    all_net_benefits.append(treat_all)

    ax.plot(thresholds, np.zeros_like(thresholds),
            linestyle="--", color="lightgrey", label="Treat None", lw=1.5)
    ax.plot(thresholds, treat_all,
            linestyle="--", color="red", label="Treat All", lw=1.5)

    # ---- Axis limits ----
    ax.set_xlim(0.0, 1.0)

    # y-axis starts at -0.1; upper limit set slightly above the maximum net benefit
    max_nb = max([nb.max() for nb in all_net_benefits])
    y_max = max(0.1, max_nb * 1.1)   # floor of 0.1
    ax.set_ylim(-0.1, y_max)

    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(title)
    ax.grid(False)
    ax.legend(loc="upper right")
    plt.tight_layout()

    return fig, ax

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, cohen_kappa_score
)

def calculate_classification_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sensitivity = recall_score(y_true, y_pred)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    auc = roc_auc_score(y_true, y_prob)
    acc = accuracy_score(y_true, y_pred)
    youden = sensitivity + specificity - 1
    ppv = precision_score(y_true, y_pred)
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1 = f1_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)

    return {
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "AUC": auc,
        "Accuracy": acc,
        "Youden index": youden,
        "PPV": ppv,
        "NPV": npv,
        "F1-score": f1,
        "Kappa-score": kappa
    }
import matplotlib.pyplot as plt
import numpy as np

def plot_train_test_radar(
    model,
    X_train, y_train,
    X_test, y_test,
    threshold=0.5,  
    title="Radar Plot (Train vs Test)",
    figsize=(6, 6),
    train_label="Train",
    test_label="Test",
    color_train="#6baed6",
    color_test="#fb6a6a",
    alpha_train=0.3,
    alpha_test=0.3,
    fill=False,   # New: whether to fill the area under the curves
):
    # Prediction
    proba_train = model.predict_proba(X_train)[:, 1]
    pred_train = (proba_train >= threshold).astype(int)  # ← Modified: apply threshold

    proba_test = model.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= threshold).astype(int)    # ← Modified: apply threshold

    # Metrics
    metrics_train = calculate_classification_metrics(y_train, pred_train, proba_train)
    metrics_test  = calculate_classification_metrics(y_test,  pred_test,  proba_test)

    labels = list(metrics_train.keys())
    vals_train = [metrics_train[k] for k in labels]
    vals_test  = [metrics_test[k]  for k in labels]
    n = len(labels)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles_closed = np.concatenate([angles, angles[:1]])
    vals_train_closed = vals_train + vals_train[:1]
    vals_test_closed  = vals_test + vals_test[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

    # Draw only the outline
    ax.plot(angles_closed, vals_train_closed, color=color_train, linewidth=2, label=train_label)
    ax.plot(angles_closed, vals_test_closed,  color=color_test,  linewidth=2, label=test_label)

    # Optional fill
    if fill:
        ax.fill(angles_closed, vals_train_closed, color=color_train, alpha=alpha_train)
        ax.fill(angles_closed, vals_test_closed,  color=color_test,  alpha=alpha_test)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles), labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_yticklabels([])

    for ang, v_tr, v_te in zip(angles, vals_train, vals_test):
        r_te = max(v_te - 0.05, 0.0)
        r_tr = min(v_tr + 0.05, 1.05)
        ax.text(ang, r_tr, f"{v_tr:.2f}", ha="center", va="center", fontsize=8, color=color_train)
        ax.text(ang, r_te, f"{v_te:.2f}", ha="center", va="center", fontsize=8, color=color_test)

    ax.grid(True)
    ax.set_title(title, fontsize=13)
    ax.legend(loc="upper right", bbox_to_anchor=(1.1, 1.1))
    plt.tight_layout()
    return fig, ax


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

def plot_feature_heatmap(
    X,
    y_true,
    model,
    dataset_label="Test",          # Used in the title, e.g., "Train+Eval" / "Test"
    feature_order=None,
    figsize=(16, 6),
    cmap="coolwarm"
):
    """
    Feature heatmap including RF_predicted and True label:

    - Columns sorted by true label (0 on the left, 1 on the right).
    - Rows include: all features + RF_predicted + True label.
    - Feature rows are MinMax-scaled; RF_predicted and True label retain their original values.
    - Returns fig, ax.
    """

    # === Step 1: Base table ===
    df_plot = X.copy().reset_index(drop=True)

    # Model predicted probabilities (positive class)
    y_prob = model.predict_proba(X)[:, 1]
    df_plot["RF_predicted"] = y_prob

    # True labels (assumed to be 0/1)
    if isinstance(y_true, pd.Series):
        outcome = y_true.reset_index(drop=True).astype(int)
    else:
        outcome = pd.Series(y_true).reset_index(drop=True).astype(int)
    df_plot["Outcome"] = outcome

    # Row ordering
    feature_rows = list(X.columns) if feature_order is None else feature_order
    full_rows = feature_rows + ["RF_predicted", "Outcome"]

    # === Step 2: Sort samples by true label (0 first, 1 second) ===
    y_array = df_plot["Outcome"].values  # use original 0/1 directly
    sort_idx = np.argsort(y_array)       # 0 → left, 1 → right
    df_sorted = df_plot.iloc[sort_idx].reset_index(drop=True)
    y_sorted = y_array[sort_idx]
    y_prob_sorted = y_prob[sort_idx]

    # === Step 3: Value normalization ===
    df_norm = df_sorted.copy()
    scaler = MinMaxScaler()

    # Apply MinMax scaling only to feature rows; RF_predicted and Outcome retain original values
    for col in feature_rows:
        if pd.api.types.is_numeric_dtype(df_norm[col]):
            df_norm[col] = scaler.fit_transform(df_norm[[col]])
        # Non-numeric columns are skipped

    # RF_predicted uses actual probabilities (0–1)
    df_norm["RF_predicted"] = y_prob_sorted

    # Outcome uses actual labels (0/1)
    df_norm["Outcome"] = y_sorted

    # Construct the heatmap matrix: (features + RF_predicted + Outcome, samples)
    Z = df_norm[full_rows].T  # rows: full_rows, columns: samples

    # Row labels: rename the last row from 'Outcome' to 'True label' for clarity
    row_labels = feature_rows + ["RF_predicted", "True label"]

    # === Step 4: Plotting ===
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        Z,
        cmap=cmap,
        cbar=True,
        ax=ax,
        xticklabels=False,
        yticklabels=row_labels,
        linewidths=0
    )

    ax.set_xlabel("Samples (sorted by true label)")
    ax.set_ylabel("Features")
    ax.set_title(f"Feature-wise Heatmap ({dataset_label} Set)")

    plt.tight_layout()
    return fig, ax




import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def plot_score_distribution_with_cuts(
    model,
    X,
    y,
    dataset_label="Test",
    sens_targets=(0.90, 0.95),       # Target sensitivity levels
    pos_label=1,
    neg_label=0,
    color_pos="#fb6a6a",           # Positive class color
    color_neg="#1f77b4",          # Negative class color
    label_pos="Positive (1)",
    label_neg="Negative (0)",
    figsize=(12, 6)
):
    """
    Bar chart of model predicted probabilities (sorted from low to high),
    with cut-points annotated at specified sensitivity thresholds.

    Returns fig, ax.
    """
    # Convert to Series for convenient indexing
    if isinstance(y, pd.Series):
        y_series = y.reset_index(drop=True)
    else:
        y_series = pd.Series(y).reset_index(drop=True)

    # Binary labels: 1 = positive, 0 = negative
    y_bin = (y_series == pos_label).astype(int).values

    # Predicted probabilities (positive class), converted to percentage
    y_prob = model.predict_proba(X)[:, 1] * 100.0

    df = pd.DataFrame({
        "ModelScore": y_prob,
        "Label": y_series,
        "Label_bin": y_bin
    })

    # ========= Automatic cut-point calculation =========
    def find_cutpoint(y_true_bin, y_prob_percent, target_sens):
        """Find the cut-point on the percentage scale that achieves the target sensitivity."""
        # Sorting in descending order on the percentage scale (order is identical to using 0–1 probabilities)
        sorted_idx = np.argsort(-y_prob_percent)  # descending
        y_true_sorted = y_true_bin[sorted_idx]
        y_prob_sorted = y_prob_percent[sorted_idx]

        total_pos = y_true_bin.sum()
        if total_pos == 0:
            return np.nan

        cum_TP = np.cumsum(y_true_sorted)
        sensitivity = cum_TP / total_pos

        idx = np.argmax(sensitivity >= target_sens)
        return y_prob_sorted[idx]

    cut_points = []
    for sens in sens_targets:
        cp = find_cutpoint(y_bin, y_prob, sens)
        cut_points.append((cp, sens))

    # ========= Sort and plot =========
    df_sorted = df.sort_values("ModelScore").reset_index(drop=True)
    n = len(df_sorted)

    fig, ax = plt.subplots(figsize=figsize)

    # Color mapping by label
    colors = df_sorted["Label_bin"].map({pos_label: color_pos, neg_label: color_neg})

    ax.bar(
        range(n),
        df_sorted["ModelScore"],
        color=colors,
        width=1.0,
        align='edge',
        edgecolor='none',
        linewidth=0        # zero border width
    )

    # Cut-point lines and annotations
    for cp, sens in cut_points:
        if np.isnan(cp):
            continue
        ax.axhline(y=cp, color="lightgray", linestyle="--", linewidth=1.2)
        # Place annotation near the 70% x-position
        x_text = int(n * 0.7)
        ax.text(
            x_text,
            cp + 1,
            f"cut-point: {cp:.1f} (Sens {sens*100:.0f}%)",
            color="lightgray",
            fontsize=9,
            ha="left",
            va="bottom"
        )

    # Legend
    pos_patch = mpatches.Patch(color=color_pos, label=label_pos)
    neg_patch = mpatches.Patch(color=color_neg, label=label_neg)
    ax.legend(handles=[pos_patch, neg_patch], loc="upper left")

    ax.set_xlabel("Patients (sorted by model score)")
    ax.set_ylabel("Model score (%)")
    ax.set_title(f"Predicted Probability on {dataset_label} Set")

    ax.set_ylim(0, 100)
    plt.tight_layout()

    return fig, ax


import os

def generate_rf_diagnostic_plots(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    out_dir,
    best_threshold=0.759, # ← Added best_threshold parameter
    train_label="Train+Eval",
    test_label="Test",
    sens_targets=(0.90, 0.95),
    pos_label=1,
    neg_label=0,
    class_names=["Benign", "Malignant"]
):
    """
    Generate and save a suite of RF diagnostic plots:

      1) ROC (Train vs Test)
      2) Calibration (Test, with bootstrap)
      3) Confusion matrices (Train, Test)
      4) DCA (Train vs Test)
      5) Radar (Train vs Test)
      6) Feature heatmap (Train, Test)
      7) Score distribution with cut-points (Test)
      8) Score distribution with cut-points (Train)

    Parameters
    ----------
    model : fitted classifier
        A trained RandomForestClassifier (or any model with predict_proba).
    X_train, y_train : array-like
        Training (or Train+Eval) set.
    X_test, y_test : array-like
        Test set.
    out_dir : str
        Output directory for saving figures.
    train_label, test_label : str
        Labels used in figure titles and legends.
    sens_targets : tuple
        Target sensitivity levels for cut-point calculation, e.g., (0.90, 0.95).
    pos_label, neg_label : int
        Positive and negative class labels.
    """
    os.makedirs(out_dir, exist_ok=True)

    # -------- 1. ROC curve: Train vs Test --------
    fig_roc, ax_roc = plot_train_test_roc(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        title=f"ROC ({train_label} vs {test_label})",
        train_label=train_label,
        test_label=test_label
    )
    fig_roc.savefig(os.path.join(out_dir, "roc_train_vs_test.pdf"),
                    format='pdf', bbox_inches="tight")

    # -------- 2. Calibration curve: Test --------
    fig_cal, ax_cal = plot_smooth_calibration(
        model=model,
        X=X_test,
        y=y_test,
        n_bootstraps=200,
        title=f"Calibration Curve ({test_label})",
        label=f"{test_label} apparent"
    )
    fig_cal.savefig(os.path.join(out_dir, "calibration_test.pdf"),
                    format='pdf', bbox_inches="tight")

    # -------- 3. Confusion matrices: Train / Test --------
    fig_cm_train, ax_cm_train = plot_confusion_matrix_single(
        model=model,
        X=X_train,
        y=y_train,
        threshold=best_threshold,  # ← Added threshold argument
        class_names=class_names,
        title=f"Confusion Matrix ({train_label})"
    )
    fig_cm_train.savefig(os.path.join(out_dir, "confusion_train.pdf"),
                         format='pdf', bbox_inches="tight")

    fig_cm_test, ax_cm_test = plot_confusion_matrix_single(
        model=model,
        X=X_test,
        y=y_test,
        threshold=best_threshold,  # ← Added threshold argument
        class_names=class_names,
        title=f"Confusion Matrix ({test_label})"
    )
    fig_cm_test.savefig(os.path.join(out_dir, "confusion_test.pdf"),
                        format='pdf', bbox_inches="tight")

    # -------- 4. DCA: Train vs Test --------
    fig_dca, ax_dca = plot_train_test_dca(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        title=f"DCA ({train_label} vs {test_label})",
        train_label=train_label,
        test_label=test_label
    )
    fig_dca.savefig(os.path.join(out_dir, "dca_train_vs_test.pdf"),
                    format='pdf', bbox_inches="tight")

    # -------- 5. Radar: Train vs Test --------
    fig_radar, ax_radar = plot_train_test_radar(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        threshold=best_threshold,  # ← Added threshold argument
        title=f"Radar ({train_label} vs {test_label})",
        train_label=train_label,
        test_label=test_label
    )
    fig_radar.savefig(os.path.join(out_dir, "radar_train_vs_test.pdf"),
                      format='pdf', bbox_inches="tight")

    # -------- 6. Feature heatmap: Train / Test --------
    fig_hm_train, ax_hm_train = plot_feature_heatmap(
        X=X_train,
        y_true=y_train,
        model=model,
        dataset_label=train_label
    )
    fig_hm_train.savefig(os.path.join(out_dir, "heatmap_train.pdf"),
                         format='pdf', bbox_inches="tight")

    fig_hm_test, ax_hm_test = plot_feature_heatmap(
        X=X_test,
        y_true=y_test,
        model=model,
        dataset_label=test_label
    )
    fig_hm_test.savefig(os.path.join(out_dir, "heatmap_test.pdf"),
                        format='pdf', bbox_inches="tight")

    # ===== Automatically map legend labels based on pos_label / neg_label (used in Steps 7 & 8) =====
    # Convention: class_names[0] corresponds to neg_label, class_names[1] to pos_label
    label_neg_name = class_names[0]
    label_pos_name = class_names[1]
    
    # -------- 7. Score distribution: Test --------
    fig_score_test, ax_score_test = plot_score_distribution_with_cuts(
        model=model,
        X=X_test, y=y_test,
        dataset_label=test_label,
        sens_targets=sens_targets,
        pos_label=pos_label,
        neg_label=neg_label,
        color_pos="#fb6a6a",
        color_neg="#6baed6",
        label_pos=label_pos_name,
        label_neg=label_neg_name
    )
    fig_score_test.savefig(os.path.join(out_dir, "score_distribution_test.pdf"), format='pdf', bbox_inches="tight")

    # -------- 8. Score distribution: Train --------
    fig_score_train, ax_score_train = plot_score_distribution_with_cuts(
        model=model,
        X=X_train, y=y_train,
        dataset_label=train_label,
        sens_targets=sens_targets,
        pos_label=pos_label,
        neg_label=neg_label,
        color_pos="#fb6a6a",
        color_neg="#6baed6",
        label_pos=label_pos_name,
        label_neg=label_neg_name
    )
    fig_score_train.savefig(os.path.join(out_dir, "score_distribution_train.pdf"), format='pdf', bbox_inches="tight")

    figs = {
        "roc": fig_roc,
        "calibration_test": fig_cal,
        "cm_train": fig_cm_train,
        "cm_test": fig_cm_test,
        "dca": fig_dca,
        "radar": fig_radar,
        "heatmap_train": fig_hm_train,
        "heatmap_test": fig_hm_test,
        "score_test": fig_score_test,
        "score_train": fig_score_train,
    }
    return figs

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_shap_violin_by_subgroup(
    df,
    shap_total,
    subgroup_col,
    label_col="label",
    positive_class=1,
    figsize=(10, 6),
    title=None,
    xlabel=None,
    ylabel="Total SHAP value (for positive class)",
    print_counts=True
):
    """
    Plot violin + strip plot of total SHAP values stratified by subgroup.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing subgroup_col and label_col.
    shap_total : pd.Series or np.ndarray
        Total SHAP value per sample, aligned with df index or of equal length.
    subgroup_col : str
        Column name to group by (e.g., "Subgroup1").
    label_col : str, default "label"
        Column name for true labels.
    positive_class : int or str, default 1
        Value of the positive class, used for count reporting.
    figsize : tuple
    title : str or None
    xlabel : str or None
    ylabel : str
    print_counts : bool
        Whether to print count information to stdout.
    """
    # --- Align shap_total to df ---
    if isinstance(shap_total, (pd.Series, pd.DataFrame)):
        shap_aligned = pd.Series(shap_total).reindex(df.index).values
    else:
        shap_aligned = np.asarray(shap_total)
        if len(shap_aligned) != len(df):
            raise ValueError("shap_total length must match df length or be index-alignable.")

    # Retain only samples with non-missing subgroup values
    m = df[subgroup_col].notna()

    df_plot = pd.DataFrame({
        "group": df.loc[m, subgroup_col].astype(str).to_numpy(),
        "shap_total": shap_aligned[m],
        "label": df.loc[m, label_col].astype(int).to_numpy()
    })

    # Convert group to numeric then back to string to avoid labels like "7.0"
    # If conversion to float fails, treat directly as string
    try:
        df_plot["group_numeric"] = df_plot["group"].astype(float)
        numeric_group = True
    except ValueError:
        numeric_group = False

    if numeric_group:
        order = sorted(
            df_plot["group"].unique(),
            key=lambda x: float(x)
        )
    else:
        order = sorted(df_plot["group"].unique(), key=str)

    # Sample size per group for x-axis labels (n=xxx)
    counts = df_plot["group"].value_counts().to_dict()
    xticklabels = [f"{g}\n(n={counts[g]})" for g in order]

    # Color: uniform light blue palette
    color = sns.color_palette("Blues", n_colors=5)[2]

    fig, ax = plt.subplots(figsize=figsize)

    # Uniform skyblue fill for all violins, no outer black outline
    sns.violinplot(
        data=df_plot,
        x="group",
        y="shap_total",          # Use shap_total if that matches your version
        order=order,
        inner=None,
        cut=2,
        color="skyblue",   # directly specify fill color
        linewidth=0,       # remove black outline
        ax=ax
    )

    sns.stripplot(
        data=df_plot,
        x="group",
        y="shap_total",
        order=order,
        alpha=0.4,
        jitter=True,
        size=2,
        color="steelblue",
        ax=ax
    )

    ax.axhline(0, color="firebrick", linestyle="--", alpha=0.7)

    if title is None:
        title = f"Total SHAP distribution by {subgroup_col}"
    if xlabel is None:
        xlabel = subgroup_col

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(xticklabels)

    plt.tight_layout()

    if print_counts:
        total_samples = len(df)
        subgroup_samples = int(m.sum())
        pos_count = int((df_plot["label"] == positive_class).sum())
        neg_count = int((df_plot["label"] != positive_class).sum())

        print("—— Count information ——")
        print("Total samples:", total_samples)
        print(f"Samples with non-missing '{subgroup_col}':", subgroup_samples)
        print(f"Negative ({1 - positive_class}):", neg_count,
              f"Positive ({positive_class}):", pos_count)

    return fig, ax

import os
import matplotlib.pyplot as plt

def batch_plot_shap_violin_by_subgroups(
    df,
    shap_total,
    subgroup_cols,
    out_dir,                 # ← Output directory for saving figures
    label_col="label",
    positive_class=1,
    file_prefix="shap_violin_total"
):
    """
    Batch-plot total SHAP violin plots for multiple subgroup columns and save to out_dir.

    Parameters
    ----------
    df : pd.DataFrame
    shap_total : 1D array-like or Series
        Total SHAP value per sample, one-to-one with df.
    subgroup_cols : str or list of str
        Subgroup column name(s), single or multiple, e.g., "Subgroup1" or ["Subgroup1", "Subgroup2"].
    out_dir : str
        Output directory path for saving figures (created automatically).
    label_col : str, default "label"
    positive_class : int, default 1
    file_prefix : str, default "shap_violin_total"

    Returns
    -------
    figs : dict
        {subgroup_col: fig}
    """
    os.makedirs(out_dir, exist_ok=True)

    # Normalize to list
    if isinstance(subgroup_cols, str):
        subgroup_cols = [subgroup_cols]

    figs = {}

    for sg_col in subgroup_cols:
        print(f"\n=== Subgroup: {sg_col} ===")

        fig, ax = plot_shap_violin_by_subgroup(
            df=df,
            shap_total=shap_total,
            subgroup_col=sg_col,
            label_col=label_col,
            positive_class=positive_class,
            title=f"Total SHAP distribution in {sg_col}",
            xlabel=sg_col
        )

        # Sanitize unsafe characters in filenames
        safe_name = sg_col.replace(" ", "_").replace("/", "_")
        fname = f"{file_prefix}_{safe_name}.pdf"
        out_path = os.path.join(out_dir, fname)

        fig.savefig(out_path, format='pdf', bbox_inches="tight")
        figs[sg_col] = fig
        plt.close(fig)  # Optional: prevent excessive memory usage from open figures

    return figs

import os

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

def plot_roc_single(
    model,
    X,
    y,
    title="ROC Curve",
    figsize=(6, 6),
    label="External",
    color="#fb6a6a",
):
    """ROC curve with AUC for a single dataset."""
    proba = model.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y, proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig, ax

import numpy as np
import matplotlib.pyplot as plt

def plot_dca_single(
    model,
    X,
    y,
    thresholds=None,
    title="Decision Curve Analysis",
    figsize=(6, 5),
    label="External",
    color="#6baed6",
    pos_label=1,
):
    """
    Single-dataset DCA: one model curve plus Treat All / Treat None.
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 100)
    eps = 1e-6

    y = np.asarray(y)
    y_bin = (y == pos_label).astype(int)
    y_proba = model.predict_proba(X)[:, 1]

    net_benefit = []
    for thresh in thresholds:
        tp = np.sum((y_proba >= thresh) & (y_bin == 1))
        fp = np.sum((y_proba >= thresh) & (y_bin == 0))
        n = len(y_bin)
        nb = tp / n - fp / n * (thresh / max(1 - thresh, eps))
        net_benefit.append(nb)
    net_benefit = np.array(net_benefit)

    # Treat all / none based on the prevalence in this dataset
    prevalence = np.mean(y_bin)
    treat_all = np.array([prevalence - (1 - prevalence) * (t / max(1 - t, eps)) for t in thresholds])

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(thresholds, net_benefit, label=label, color=color, lw=2)
    ax.plot(thresholds, np.zeros_like(thresholds), linestyle="--", color="lightgrey", label="Treat None", lw=1.5)
    ax.plot(thresholds, treat_all, linestyle="--", color="red", label="Treat All", lw=1.5)

    ax.set_xlim(0.0, 1.0)
    max_nb = max(net_benefit.max(), treat_all.max())
    y_max = max(0.1, max_nb * 1.1)
    ax.set_ylim(-0.1, y_max)

    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(title)
    ax.grid(False)
    ax.legend(loc="upper right")
    plt.tight_layout()
    return fig, ax

import numpy as np
import matplotlib.pyplot as plt

def plot_radar_single(
    model,
    X, y,
    title="Radar Plot",
    figsize=(6, 6),
    dataset_label="External",
    color="#6baed6",
    fill=False,
    alpha=0.3,
):
    """
    Single-dataset radar plot: draws a single polygon (intended for external validation).

    Relies on an external calculate_classification_metrics(y_true, y_pred, y_score) function.
    """
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = calculate_classification_metrics(y, pred, proba)
    labels = list(metrics.keys())
    vals = [metrics[k] for k in labels]
    n = len(labels)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles_closed = np.concatenate([angles, angles[:1]])
    vals_closed = vals + vals[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

    ax.plot(angles_closed, vals_closed, color=color, linewidth=2, label=dataset_label)
    if fill:
        ax.fill(angles_closed, vals_closed, color=color, alpha=alpha)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles), labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_yticklabels([])

    for ang, v in zip(angles, vals):
        r = min(v + 0.05, 1.05)
        ax.text(ang, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color=color)

    ax.grid(True)
    ax.set_title(title, fontsize=13)
    ax.legend(loc="upper right", bbox_to_anchor=(1.1, 1.1))
    plt.tight_layout()
    return fig, ax



def generate_rf_diagnostic_plots_external(
    model,
    X_ext,
    y_ext,
    out_dir,
    dataset_label="External",
    sens_targets=(0.90, 0.95),
    pos_label=1,
    neg_label=0,
):
    """
    External validation version: generate and save a suite of diagnostic plots
    for a single external dataset (no train/test split).

    Currently includes:
      1) ROC (External)
      2) Calibration (External, bootstrap)
      3) Confusion matrix (External)
      4) DCA (External)
      5) Radar (single dataset)
      6) Feature heatmap (External)
      7) Score distribution + cut-points (External)

    Returns
    -------
    figs : dict  {name: fig}
    """
    os.makedirs(out_dir, exist_ok=True)
    figs = {}

    fig_roc, ax_roc = plot_roc_single(
        model=model,
        X=X_ext,
        y=y_ext,
        title=f"ROC ({dataset_label})",
        label=dataset_label,
        color="#6baed6"
    )
    fig_roc.savefig(os.path.join(out_dir, "roc_external.pdf"), format='pdf', bbox_inches="tight")
    figs["roc_external"] = fig_roc


    # -------- 2. Calibration (External) --------
    fig_cal, ax_cal = plot_smooth_calibration(
        model=model,
        X=X_ext,
        y=y_ext,
        n_bootstraps=200,
        title=f"Calibration Curve ({dataset_label})",
        label=f"{dataset_label} apparent",
    )
    fig_cal.savefig(os.path.join(out_dir, "calibration_external.pdf"), format='pdf', bbox_inches="tight")
    figs["calibration_external"] = fig_cal

    # -------- 3. Confusion matrix (External) --------
    fig_cm, ax_cm = plot_confusion_matrix_single(
        model=model,
        X=X_ext,
        y=y_ext,
        class_names=["BOM", "OC"],
        title=f"Confusion Matrix ({dataset_label})",
    )
    fig_cm.savefig(os.path.join(out_dir, "confusion_external.pdf"), format='pdf', bbox_inches="tight")
    figs["cm_external"] = fig_cm
    # -------- 4. DCA (External) --------    
    fig_dca, ax_dca = plot_dca_single(
        model=model,
        X=X_ext,
        y=y_ext,
        title=f"DCA ({dataset_label})",
        label=dataset_label,
        color="#6baed6",
        pos_label=pos_label
    )
    fig_dca.savefig(os.path.join(out_dir, "dca_external.pdf"), format='pdf', bbox_inches="tight")
    figs["dca_external"] = fig_dca


    # -------- 5. Radar (External) --------
    fig_radar, ax_radar = plot_radar_single(
        model=model,
        X=X_ext,
        y=y_ext,
        title=f"Radar ({dataset_label})",
        dataset_label=dataset_label,
        color="#6baed6",
        fill=False
    )
    fig_radar.savefig(os.path.join(out_dir, "radar_external.pdf"), format='pdf', bbox_inches="tight")
    figs["radar_external"] = fig_radar


    # -------- 6. Feature heatmap (External) --------
    fig_hm, ax_hm = plot_feature_heatmap(
        X=X_ext,
        y_true=y_ext,
        model=model,
        dataset_label=dataset_label,
    )
    fig_hm.savefig(os.path.join(out_dir, "heatmap_external.pdf"), format='pdf', bbox_inches="tight")
    figs["heatmap_external"] = fig_hm

    # -------- 7. Score distribution + cut-points (External) --------
    fig_score, ax_score = plot_score_distribution_with_cuts(
        model=model,
        X=X_ext,
        y=y_ext,
        dataset_label=dataset_label,
        sens_targets=sens_targets,
        pos_label=pos_label,
        neg_label=neg_label,
        color_pos="#fb6a6a",
        color_neg="#6baed6",
        label_pos="OC",
        label_neg="BOM",
    )
    fig_score.savefig(os.path.join(out_dir, "score_distribution_external.pdf") , format='pdf', bbox_inches="tight")
    figs["score_external"] = fig_score

    return figs
