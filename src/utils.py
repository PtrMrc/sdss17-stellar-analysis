"""Reusable plotting and statistical summary helpers for the SDSS17 analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.preprocessing import label_binarize

CLASS_ORDER = ["STAR", "GALAXY", "QSO"]
CLASS_LABELS_HU = {
    "STAR": "Csillag (STAR)",
    "GALAXY": "Galaxis (GALAXY)",
    "QSO": "Kvazár (QSO)",
}
CLASS_COLORS = {
    "STAR": "#2563eb",
    "GALAXY": "#16a34a",
    "QSO": "#ea580c",
}


def configure_plots() -> None:
    """Configure consistent Matplotlib visual defaults for the notebook."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def _save_figure(fig: plt.Figure, save_path: Path | None) -> None:
    """Save a Matplotlib figure to disk if a target path is provided."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")


def descriptive_stats_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute descriptive statistics using ddof=1 and Weibull quantiles."""
    rows = []
    for col in columns:
        values = df[col].dropna().to_numpy()
        # Use method="weibull" to match the quantile convention taught in class.
        q1, q3 = np.quantile(values, [0.25, 0.75], method="weibull")
        rows.append(
            {
                "Változó": col,
                "n": int(len(values)),
                "Átlag": float(np.mean(values)),
                "Szórás": float(np.std(values, ddof=1)),
                "Min": float(np.min(values)),
                "Q1": float(q1),
                "Medián": float(np.median(values)),
                "Q3": float(q3),
                "IQR": float(q3 - q1),
                "Max": float(np.max(values)),
            }
        )
    return pd.DataFrame(rows).set_index("Változó")


def plot_class_distribution(
    y_train: pd.Series,
    y_test: pd.Series,
    save_path: Path | None = None,
) -> None:
    """Plot stratified train vs. test class counts with percentage annotations."""
    train_counts = y_train.value_counts().reindex(CLASS_ORDER, fill_value=0)
    test_counts = y_test.value_counts().reindex(CLASS_ORDER, fill_value=0)

    x = np.arange(len(CLASS_ORDER))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars_train = ax.bar(
        x - width / 2,
        train_counts.values,
        width=width,
        label=f"Tanító (n = {len(y_train):,})".replace(",", " "),
        color="#1d4ed8",
        alpha=0.88,
    )
    bars_test = ax.bar(
        x + width / 2,
        test_counts.values,
        width=width,
        label=f"Teszt (n = {len(y_test):,})".replace(",", " "),
        color="#0ea5e9",
        alpha=0.88,
    )

    for bars, total in [(bars_train, len(y_train)), (bars_test, len(y_test))]:
        for bar in bars:
            h = bar.get_height()
            pct = 100.0 * h / total
            ax.annotate(
                f"{int(h)}\n({pct:.1f}%)",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_LABELS_HU[c] for c in CLASS_ORDER])
    ax.set_ylabel("Megfigyelések száma (db)")
    ax.set_title("Osztályeloszlás a közös tanító- és tesztmintában")
    ax.set_ylim(0, max(train_counts.max(), test_counts.max()) * 1.18)
    ax.legend(frameon=False)

    fig.tight_layout()
    _save_figure(fig, save_path)
    plt.show()


def _plot_2d_class_scatter(
    ax: plt.Axes,
    df_train: pd.DataFrame,
    x_col: str,
    y_col: str,
    class_col: str,
    xlabel: str,
    ylabel: str,
    title: str,
) -> None:
    """Plot a 2D class scatter zoomed to the 1st-99th percentiles on an axis."""
    for cls in CLASS_ORDER:
        subset = df_train[df_train[class_col] == cls]
        ax.scatter(
            subset[x_col],
            subset[y_col],
            s=10,
            alpha=0.35,
            edgecolors="none",
            color=CLASS_COLORS[cls],
            label=CLASS_LABELS_HU[cls],
        )

    # Zoom to the 1st-99th percentiles so rare photometric outliers do not squash the core.
    x_low, x_high = np.quantile(df_train[x_col], [0.01, 0.99], method="weibull")
    y_low, y_high = np.quantile(df_train[y_col], [0.01, 0.99], method="weibull")
    x_pad = 0.08 * (x_high - x_low)
    y_pad = 0.08 * (y_high - y_low)

    ax.set_xlim(x_low - x_pad, x_high + x_pad)
    ax.set_ylim(y_low - y_pad, y_high + y_pad)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def plot_color_color_diagram(
    df_train: pd.DataFrame,
    class_col: str = "class",
    save_path: Path | None = None,
) -> None:
    """Compare raw filter magnitudes (g vs u) against derived color indices (g-r vs u-g)."""
    fig, (ax_raw, ax_color) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    _plot_2d_class_scatter(
        ax_raw,
        df_train,
        x_col="g",
        y_col="u",
        class_col=class_col,
        xlabel="Nyers szűrő: g (magnitúdó)",
        ylabel="Nyers szűrő: u (magnitúdó)",
        title="Nyers szűrők (g vs. u)",
    )
    _plot_2d_class_scatter(
        ax_color,
        df_train,
        x_col="g_r",
        y_col="u_g",
        class_col=class_col,
        xlabel="Színindex: g − r (magnitúdó)",
        ylabel="Színindex: u − g (magnitúdó)",
        title="Származtatott színindexek (g − r vs. u − g)",
    )

    legend = ax_color.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        markerscale=2.5,
    )
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)

    fig.suptitle(
        "Nyers fotometria vs. színindexek – tanítóminta (1–99. percentilis)",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, save_path)
    plt.show()


def plot_redshift_by_class(
    df_train: pd.DataFrame,
    class_col: str = "class",
    redshift_col: str = "redshift",
    save_path: Path | None = None,
) -> None:
    """Plot horizontal boxplots of redshift grouped by object class on the training set."""
    fig, ax = plt.subplots(figsize=(7.8, 4.0))

    groups = [
        df_train.loc[df_train[class_col] == cls, redshift_col].to_numpy()
        for cls in CLASS_ORDER
    ]
    bp = ax.boxplot(
        groups,
        vert=False,
        tick_labels=[CLASS_LABELS_HU[c] for c in CLASS_ORDER],
        patch_artist=True,
        flierprops={
            "marker": "o",
            "markersize": 2.5,
            "alpha": 0.25,
            "markeredgewidth": 0,
        },
        medianprops={"color": "#111827", "linewidth": 1.6},
    )

    for patch, cls in zip(bp["boxes"], CLASS_ORDER):
        patch.set_facecolor(CLASS_COLORS[cls])
        patch.set_alpha(0.75)

    ax.set_xlabel("Vöröseltolódás (redshift, z)")
    ax.set_title("Vöröseltolódás (redshift) eloszlása osztályonként – tanítóminta")

    fig.tight_layout()
    _save_figure(fig, save_path)
    plt.show()


def plot_hypothesis_redshift_comparison(
    galaxy_z: pd.Series,
    qso_z: pd.Series,
    save_path: Path | None = None,
) -> None:
    """Plot density histograms with medians and horizontal boxplots for GALAXY vs. QSO."""
    fig, (ax_hist, ax_box) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    gal_vals = galaxy_z.to_numpy()
    qso_vals = qso_z.to_numpy()
    gal_med = float(np.median(gal_vals))
    qso_med = float(np.median(qso_vals))

    bins = np.linspace(min(gal_vals.min(), qso_vals.min()), max(gal_vals.max(), qso_vals.max()), 46)
    ax_hist.hist(
        gal_vals,
        bins=bins,
        density=True,
        alpha=0.55,
        color=CLASS_COLORS["GALAXY"],
        edgecolor="white",
        linewidth=0.5,
        label=CLASS_LABELS_HU["GALAXY"],
    )
    ax_hist.hist(
        qso_vals,
        bins=bins,
        density=True,
        alpha=0.55,
        color=CLASS_COLORS["QSO"],
        edgecolor="white",
        linewidth=0.5,
        label=CLASS_LABELS_HU["QSO"],
    )
    ax_hist.axvline(
        gal_med,
        color="#14532d",
        linestyle="--",
        linewidth=1.6,
        label=f"Galaxis medián (Me = {gal_med:.3f})",
    )
    ax_hist.axvline(
        qso_med,
        color="#9a3412",
        linestyle="--",
        linewidth=1.6,
        label=f"Kvazár medián (Me = {qso_med:.3f})",
    )
    ax_hist.set_xlabel("Vöröseltolódás (redshift, z)")
    ax_hist.set_ylabel("Sűrűség")
    ax_hist.set_title("Sűrűség-normalizált eloszlás és mediánok")
    ax_hist.legend(frameon=True, facecolor="white", framealpha=0.9)

    bp = ax_box.boxplot(
        [gal_vals, qso_vals],
        vert=False,
        tick_labels=[CLASS_LABELS_HU["GALAXY"], CLASS_LABELS_HU["QSO"]],
        patch_artist=True,
        flierprops={
            "marker": "o",
            "markersize": 2.5,
            "alpha": 0.25,
            "markerfacecolor": "#6b7280",
            "markeredgewidth": 0,
        },
        medianprops={"color": "#111827", "linewidth": 1.6},
    )
    for patch, cls in zip(bp["boxes"], ["GALAXY", "QSO"]):
        patch.set_facecolor(CLASS_COLORS[cls])
        patch.set_alpha(0.75)

    ax_box.set_xlabel("Vöröseltolódás (redshift, z)")
    ax_box.set_title("Dobozábra (kvartilisek és teljes tartomány)")

    fig.suptitle(
        "Hipotézisvizsgálat: Galaxisok és kvazárok vöröseltolódása (tanítóminta)",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, save_path)
    plt.show()


def evaluate_regressors(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evaluate fitted regression models on the shared test set."""
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        rows.append(
            {
                "Modell": name,
                "RMSE ↓": float(root_mean_squared_error(y_test, y_pred)),
                "MAE ↓": float(mean_absolute_error(y_test, y_pred)),
                "R² ↑": float(r2_score(y_test, y_pred)),
            }
        )
    return pd.DataFrame(rows).set_index("Modell")


def plot_regression_predictions(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    y_cls_test: pd.Series,
    save_path: Path | None = None,
) -> None:
    """Plot actual vs. predicted redshift side-by-side colored by true object class."""
    model_names = list(predictions.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(12.2, 4.9), sharex=True, sharey=True)
    if len(model_names) == 1:
        axes = [axes]

    y_true_arr = y_test.to_numpy()
    cls_arr = y_cls_test.to_numpy()

    all_vals = [y_true_arr] + [np.asarray(pred) for pred in predictions.values()]
    low = min(float(np.min(arr)) for arr in all_vals)
    high = max(float(np.max(arr)) for arr in all_vals)
    pad = 0.04 * (high - low)

    for ax, name in zip(axes, model_names):
        y_pred = np.asarray(predictions[name])
        for cls in CLASS_ORDER:
            mask = cls_arr == cls
            ax.scatter(
                y_true_arr[mask],
                y_pred[mask],
                s=12,
                alpha=0.45,
                edgecolors="none",
                color=CLASS_COLORS[cls],
                label=CLASS_LABELS_HU[cls],
            )

        ax.plot(
            [low - pad, high + pad],
            [low - pad, high + pad],
            color="#111827",
            linestyle="--",
            linewidth=1.2,
            label="Ideális (y = x)",
        )

        rmse = root_mean_squared_error(y_true_arr, y_pred)
        mae = mean_absolute_error(y_true_arr, y_pred)
        r2 = r2_score(y_true_arr, y_pred)
        ax.text(
            0.04,
            0.95,
            f"RMSE = {rmse:.4f}\nMAE  = {mae:.4f}\nR²   = {r2:.4f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#d1d5db"},
        )

        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlabel("Valódi vöröseltolódás (redshift, z)")
        ax.set_title(name)

    axes[0].set_ylabel("Becsült vöröseltolódás (redshift, z)")
    legend = axes[-1].legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        markerscale=2.2,
    )
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)

    fig.suptitle(
        "Vöröseltolódás (redshift) becslése a tesztmintán – osztályonkénti színezéssel",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, save_path)
    plt.show()


def ordered_predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Return predicted class probabilities ordered strictly by CLASS_ORDER."""
    proba = model.predict_proba(X)
    col_indices = [list(model.classes_).index(cls) for cls in CLASS_ORDER]
    return proba[:, col_indices]


def evaluate_classifiers(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evaluate multiclass classification models on the shared test set."""
    y_bin = label_binarize(y_test, classes=CLASS_ORDER)
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        proba_ord = ordered_predict_proba(model, X_test)
        brier_multi = float(np.mean(np.sum((proba_ord - y_bin) ** 2, axis=1)))
        ovr_auc = float(roc_auc_score(y_bin, proba_ord, average="macro", multi_class="ovr"))
        rows.append(
            {
                "Modell": name,
                "Pontosság ↑": float(accuracy_score(y_test, y_pred)),
                "Kiegyensúlyozott pontosság ↑": float(balanced_accuracy_score(y_test, y_pred)),
                "Makro-F1 ↑": float(f1_score(y_test, y_pred, average="macro")),
                "OvR ROC-AUC ↑": ovr_auc,
                "Többosztályú Brier ↓": brier_multi,
            }
        )
    return pd.DataFrame(rows).set_index("Modell")


def plot_confusion_matrices(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    save_path: Path | None = None,
) -> None:
    """Plot side-by-side confusion matrices annotated with counts and row recall."""
    model_names = list(predictions.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(11.6, 4.6))
    if len(model_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        cm = confusion_matrix(y_test, predictions[name], labels=CLASS_ORDER)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.grid(False)

        for i in range(len(CLASS_ORDER)):
            for j in range(len(CLASS_ORDER)):
                text_color = "white" if cm_norm[i, j] > 0.55 else "#111827"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({100.0 * cm_norm[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9.5,
                    fontweight="medium",
                )

        ax.set_xticks(np.arange(len(CLASS_ORDER)))
        ax.set_yticks(np.arange(len(CLASS_ORDER)))
        ax.set_xticklabels(CLASS_ORDER)
        ax.set_yticklabels(CLASS_ORDER)
        ax.set_xlabel("Becsült osztály")
        ax.set_ylabel("Valódi osztály")
        ax.set_title(name)

    fig.suptitle(
        "Konfúziós mátrixok a tesztmintán (darabszám és soronkénti arány / recall)",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, save_path)
    plt.show()


def plot_multiclass_roc_curves(
    y_test: pd.Series,
    probabilities: dict[str, np.ndarray],
    save_path: Path | None = None,
) -> None:
    """Plot One-vs-Rest ROC curves per class for each classifier."""
    model_names = list(probabilities.keys())
    y_bin = label_binarize(y_test, classes=CLASS_ORDER)
    fig, axes = plt.subplots(1, len(model_names), figsize=(11.8, 4.7), sharex=True, sharey=True)
    if len(model_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        proba = probabilities[name]
        macro_auc = float(roc_auc_score(y_bin, proba, average="macro", multi_class="ovr"))
        for idx, cls in enumerate(CLASS_ORDER):
            fpr, tpr, _ = roc_curve(y_bin[:, idx], proba[:, idx])
            cls_auc = float(roc_auc_score(y_bin[:, idx], proba[:, idx]))
            ax.plot(
                fpr,
                tpr,
                color=CLASS_COLORS[cls],
                linewidth=1.8,
                label=f"{CLASS_LABELS_HU[cls]} (AUC = {cls_auc:.3f})",
            )

        ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            color="#6b7280",
            linestyle="--",
            linewidth=1.1,
            label="Véletlen (AUC = 0.500)",
        )
        ax.set_xlabel("FPR (1 − specificitás)")
        ax.set_title(f"{name} (Makro OvR AUC = {macro_auc:.4f})")
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

    axes[0].set_ylabel("TPR (recall / szenzitivitás)")
    fig.suptitle(
        "Osztályonkénti (One-vs-Rest) ROC-görbék a tesztmintán",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, save_path)
    plt.show()
