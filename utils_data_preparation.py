import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator

import re
import numpy as np
import pandas as pd

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def parse_threshold(val):
    """Extract >x or <x threshold rules from a string."""
    if isinstance(val, str):
        m = re.match(r"([<>])\s*(\d+\.?\d*)", val.strip())
        if m:
            return m.group(1), float(m.group(2))
    return None


def _is_number_like(x):
    try:
        float(str(x))
        return True
    except Exception:
        return False


def preprocess_and_impute(
    df_raw: pd.DataFrame,
    discrete_cols=("Menopausal status (Postmenopausal vs Premenopausal)", "Parity (Parous vs Nulliparous)"),   # rounded to integer after imputation
    no_log_cols=(),                         # columns excluded from log transformation
    exclude_cols=None,                      # columns fully excluded from the pipeline (e.g., label, subgroup analysis)
    identity_cols=(),                       # ★★ columns preserved as-is with no processing (e.g., name, patient ID)
):
    """
    identity_cols: Columns retained in the output entirely as-is, without filtered/log transformation
                   and excluded from the imputer.

    Other logic remains consistent with the previous version.
    """
    df = df_raw.copy()
    # ===== Default exclusion: label and subgroup analysis columns are excluded from the pipeline =====
    if exclude_cols is None:
        exclude_cols = ["label"] + [f"subgroup_analysis_{i}" for i in range(1, 12)]

    # ★★ identity_cols have the highest priority: they are retained entirely as-is
    identity_cols = [c for c in identity_cols if c in df.columns]

    # exclude_cols are also retained as-is (e.g., label)
    exclude_cols = [c for c in exclude_cols if c in df.columns]

    exclude_set = set(exclude_cols)
    identity_set = set(identity_cols)

    # ===== Manage threshold-type variable records =====
    threshold_map = {}
    filtered_cols, log_cols = [], []

    # ===== Iterate over columns =====
    for col in df.columns:

        # ★★ 1) identity_cols are completely untouched
        if col in identity_set:
            continue

        # ★★ 2) exclude_cols are excluded from imputation, but the original columns are retained in the final output
        if col in exclude_set:
            continue

        # ========== Columns undergoing standard processing ==========
        filtered_col = f"{col}_filtered"
        log_col = f"{col}_filtered_log"

        # Identify threshold-type variables
        unique_vals = df[col].dropna().unique()
        thr = [parse_threshold(str(v)) for v in unique_vals]
        thr = [t for t in thr if t]
        if thr:
            threshold_map[col] = thr

        # ***** Construct filtered column *****
        df[filtered_col] = df[col].apply(lambda x: float(x) if _is_number_like(x) else np.nan)
        filtered_cols.append(filtered_col)

        # ***** Construct log-transformed column *****
        if col not in no_log_cols:
            df[log_col] = np.log1p(df[filtered_col])
            log_cols.append(log_col)

    # ===== Columns requiring imputation =====
    impute_cols = filtered_cols + log_cols

    if len(impute_cols) == 0:
        # No columns to impute; return only the essential columns as-is
        keep_cols = identity_cols + exclude_cols
        return df[keep_cols].copy()

    df_impute_input = df[impute_cols].copy()

    # ===== Imputer =====
    imputer = IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=10, random_state=0),
        random_state=0,
        max_iter=10,
        sample_posterior=False
    )
    imputed = imputer.fit_transform(df_impute_input)
    df_imputed = pd.DataFrame(imputed, columns=impute_cols, index=df.index)

    # ===== Round discrete variables to integer after imputation =====
    for col in discrete_cols:
        col_f = f"{col}_filtered"
        if col_f in df_imputed.columns:
            df_imputed[col_f] = np.rint(df_imputed[col_f]).astype("Int64")

    # ===== Threshold backfilling =====
    for col, rules in threshold_map.items():
        col_f = f"{col}_filtered"
        if col_f not in df_imputed.columns:
            continue

        raw_col = df_raw[col].astype(str)
        for direction, threshold in rules:
            mask = raw_col.str.contains(rf"{re.escape(direction)}\s*{threshold}\b", regex=True)
            if direction == ">":
                df_imputed.loc[mask & (df_imputed[col_f] < threshold), col_f] = threshold
            else:  # "<"
                df_imputed.loc[mask & (df_imputed[col_f] > threshold), col_f] = threshold

    # ===== Assemble final output =====

    # 1) New columns generated by imputation: filtered / log
    out = df_imputed.copy()

    # 2) Append identity_cols as-is
    out = pd.concat([df[identity_cols], out], axis=1)

    # 3) Append exclude_cols as-is
    out = pd.concat([out, df[exclude_cols]], axis=1)

    return out


def finalize_imputed_columns(df_imputed):
    df_final = df_imputed.copy()

    # Extract all *_filtered and *_filtered_log columns
    filtered_cols = [col for col in df_final.columns if col.endswith("_filtered")]
    log_cols = [col for col in df_final.columns if col.endswith("_filtered_log")]

    # Map original variable names: retain only filtered columns without a corresponding log column
    rename_map = {
        col: col.replace("_filtered", "") for col in filtered_cols
        if col.replace("_filtered", "_filtered_log") not in log_cols
    }

    # Rename columns that were not log-transformed
    df_final.rename(columns=rename_map, inplace=True)

    # List of subgroup columns
    subgroup_cols = [col for col in df_final.columns if col.startswith("subgroup_analysis")]

    # Columns to retain
    keep_cols = list(rename_map.values()) + log_cols
    if "label" in df_final.columns:
        keep_cols.append("label")
    keep_cols += subgroup_cols  # Append subgroup columns

    return df_final[keep_cols]



def summary_mannwhitney_table(df, cols, label_col="label", log_suffix="_filtered_log"):
    summary_records = []

    for col in cols:
        # 1. Process the original series
        s = df[col]

        # 1.1 If the column is a log-transformed variable, back-transform and update the display name
        if log_suffix and isinstance(col, str) and col.endswith(log_suffix):
            # Remove suffix for display name
            display_name = col[:-len(log_suffix)]
            # Convert to numeric and apply exponential back-transformation
            values = pd.to_numeric(s, errors='coerce')
            values = np.exp(values)
        else:
            display_name = col
            values = pd.to_numeric(s, errors='coerce')

        # 2. Assemble a temporary DataFrame
        df_clean = pd.DataFrame({
            label_col: df[label_col],
            col: values
        })

        # 3. Grouping (dropna is sufficient here; no additional cleaning required)
        group_0 = df_clean.loc[df_clean[label_col] == 0, col].dropna()
        group_1 = df_clean.loc[df_clean[label_col] == 1, col].dropna()

        # 4. Skip if sample size is too small
        if len(group_0) < 5 or len(group_1) < 5:
            continue

        # 5. Descriptive statistics
        def get_stats(group):
            median = np.median(group)
            q1 = np.percentile(group, 25)
            q3 = np.percentile(group, 75)
            return f"{median:.2f} ({q1:.2f} - {q3:.2f})"

        benign_str = get_stats(group_0)
        malignant_str = get_stats(group_1)

        # 6. Mann-Whitney U test
        stat, p = mannwhitneyu(group_0, group_1, alternative='two-sided')

        # 7. Format P-value string
        p_str = "<0.001" if p < 0.001 else f"{p:.3f}"

        # 8. Format for reporting
        varname = f"{display_name} (benign={len(group_0)}, malignant={len(group_1)})"
        summary_records.append({
            "Variable": varname,
            "Benign": benign_str,
            "Malignant": malignant_str,
            "P": p_str
        })

    result_df = pd.DataFrame(summary_records)
    return result_df


import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

def summary_chi2_table(
    df,
    cols,
    label_col="label",
    benign_label=0,
    malignant_label=1
):
    """
    Generate a summary table with contingency tables and chi-squared tests for discrete variables.

    Parameters
    ----------
    df : DataFrame
        Original dataset.
    cols : list
        List of discrete variable names to be analyzed.
    label_col : str, default "label"
        Name of the grouping variable column (e.g., 0 = benign, 1 = malignant).
    benign_label : int, default 0
        Value indicating the benign group.
    malignant_label : int, default 1
        Value indicating the malignant group.

    Returns
    -------
    result_df : DataFrame
        Summary table containing columns: Variable, Benign, Malignant, and P.
    """
    rows = []

    for var in cols:
        # Contingency table: rows are levels of the discrete variable, columns are label groups
        table = pd.crosstab(df[var], df[label_col])

        # Skip if both groups are not present or if the table has no rows
        if table.shape[0] == 0:
            continue
        if benign_label not in table.columns or malignant_label not in table.columns:
            # Chi-squared test cannot be computed when only one group is present; skip or proceed as needed
            continue

        # Chi-squared test
        chi2, p, _, _ = chi2_contingency(table)
        p_str = "<0.001" if p < 0.001 else f"{p:.3f}"

        benign_total = table[benign_label].sum()
        malignant_total = table[malignant_label].sum()

        # Header row: variable name and sample size per group
        rows.append({
            "Variable": f"{var} (benign={benign_total}, malignant={malignant_total}) n (%)",
            "Benign": "",
            "Malignant": "",
            "P": p_str
        })

        # Sub-rows: frequency and percentage for each level
        for level in sorted(table.index, key=lambda x: str(x)):
            benign_count = table.loc[level, benign_label]
            malignant_count = table.loc[level, malignant_label]

            benign_prop = benign_count / benign_total if benign_total > 0 else 0
            malignant_prop = malignant_count / malignant_total if malignant_total > 0 else 0

            rows.append({
                "Variable": f"  {level}",
                "Benign": f"{benign_count} ({benign_prop:.2%})",
                "Malignant": f"{malignant_count} ({malignant_prop:.2%})",
                "P": ""
            })

    result_df = pd.DataFrame(rows)
    return result_df


def plot_stacked_category_by_group(
    df,
    cat_col,
    group_col="label",
    group_name_map=None,
    figsize=(10, 4),
    title=None,
    cat_level_map=None
):
    # 1. Data preparation
    df_stack = df[[cat_col, group_col]].dropna().copy()

    raw_groups = df_stack[group_col].unique().tolist()
    if group_name_map is None:
        if group_col == "label" and set(raw_groups) == {0, 1}:
            group_name_map = {0: "Benign", 1: "Malignant"}
        else:
            group_name_map = {g: str(g) for g in raw_groups}

    df_stack["group_name"] = df_stack[group_col].map(group_name_map)

    # Group ordering
    group_order = sorted(df_stack["group_name"].unique(), key=lambda x: str(x))

    # 2. Compute counts and proportions: proportion of each cat_col level within each group
    count = (
        df_stack
        .groupby("group_name")[cat_col]
        .value_counts()
        .rename("count")
    )
    prop = (
        df_stack
        .groupby("group_name")[cat_col]
        .value_counts(normalize=True)
        .rename("proportion")
    )
    prop = (
        pd.concat([count, prop], axis=1)
        .reset_index()
    )


        # Category order
    cat_levels = sorted(prop[cat_col].unique(), key=lambda x: str(x))

    # 3. Assign color palettes by group: Benign -> Blues, Malignant -> Reds, Others -> Greys
    cmap_dict = {}
    for g in group_order:
        gl = str(g).lower()
        if "benign" in gl:
            cmap_dict[g] = plt.cm.Blues
        elif "malignant" in gl:
            cmap_dict[g] = plt.cm.Reds
        else:
            cmap_dict[g] = plt.cm.Greys

    # Assign distinct shades within each color palette to individual categories
    n_cat = len(cat_levels)
    if n_cat > 1:
        shade_vals = np.linspace(0.3, 0.8, n_cat)
    else:
        shade_vals = [0.6]

    # (group_name, cat_level) -> color
    color_dict = {}
    for i, level in enumerate(cat_levels):
        shade = shade_vals[i]
        for g in group_order:
            color_dict[(g, level)] = cmap_dict[g](shade)

    # 4. Plotting
    fig, ax = plt.subplots(figsize=figsize)
    bottom_dict = {g: 0.0 for g in group_order}

    # Automatic legend: each cat_level is labeled only once on the first group
    for level in cat_levels:
        for gi, g in enumerate(group_order):
            mask = (prop["group_name"] == g) & (prop[cat_col] == level)
            if not mask.any():
                proportion = 0.0
                count_val = 0
            else:
                row = prop.loc[mask].iloc[0]
                proportion = row["proportion"]
                count_val = row["count"]
    
            if proportion <= 0:
                continue
    
            ax.bar(
                g,
                proportion,
                bottom=bottom_dict[g],
                color=color_dict[(g, level)],
                edgecolor="black"
            )
    
            # Obtain label text from cat_level_map if provided
            if cat_level_map is not None and level in cat_level_map:
                level_label = cat_level_map[level]
            else:
                level_label = str(level)
    
            # In-bar annotation: 20% (n=..., label)
            ax.text(
                x=g,
                y=bottom_dict[g] + proportion / 2,
                s=f"{proportion:.0%} (n={count_val}, {level_label})",
                ha="center",
                va="center",
                color="black",
                fontsize=9
            )
    
            bottom_dict[g] += proportion

    # Axes, title, and formatting
    ax.set_ylim(0, 1)
    ax.set_xlabel(group_col if group_col else "Group")


    if title is None:
        ax.set_title(f"{cat_col} distribution by {group_col}")
    else:
        ax.set_title(title)


    plt.tight_layout()

    return fig, ax

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_continuous_variable(
    df,
    col,
    label_col="label",
    log_suffix="_filtered_log",
    group_name_map=None,     # e.g., {0: "Benign", 1: "Borderline"} or {0: "Borderline", 1: "Malignant"}
    palette=None,            # e.g., {"Benign": "#6baed6", "Borderline": "#9370DB"}
    font_prop=None,
    bins_raw=50,
    bins_group=40,
    show_log_panel=True,     # whether to include the log-scale panel (recommended True when the column itself carries a log suffix)
):
    figs = {}

    # --- Binary 0/1 check + group name mapping ---
    y = df[label_col]
    present = set(pd.unique(y.dropna()))
    if present - {0, 1}:
        raise ValueError(f"This function only supports binary labels 0/1, but detected: {sorted(present)}")
    if len(present) < 2:
        raise ValueError(f"This function requires both group 0 and group 1, but detected: {sorted(present)}")

    if group_name_map is None:
        group_name_map = {0: "Group 0", 1: "Group 1"}
    group_series = y.map(group_name_map)

    g0_name = group_name_map.get(0, "Group 0")
    g1_name = group_name_map.get(1, "Group 1")

    # --- Colors: group 0 blue, group 1 red (keyed by group name) ---
    if palette is None:
        palette = {g0_name: "#6baed6", g1_name: "#fb6a6a"}

    sns.set(style="white")

    # --- Determine whether the variable is log-transformed (column name ends with _filtered_log) ---
    is_log_var = isinstance(col, str) and col.endswith(log_suffix)

    if is_log_var:
        log_series = pd.to_numeric(df[col], errors="coerce")
        raw_series = np.exp(log_series)
        raw_name = col[:-len(log_suffix)]
        log_name = f"log({raw_name})"
        raw_suffix = " (Back-transformed)"
    else:
        raw_series = pd.to_numeric(df[col], errors="coerce")
        # When plotting the log panel, use log1p to avoid errors on zero/negative values (negatives become NaN)
        log_series = np.log1p(raw_series.where(raw_series >= 0))
        raw_name = col
        log_name = f"log1p({raw_name})"
        raw_suffix = ""

        # -------- 1) Overall histogram (raw scale) --------
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.histplot(raw_series.dropna(), bins=bins_raw, kde=True, color="#6baed6", ax=ax1)
    ax1.set_title(f"{raw_name} Distribution{raw_suffix}", fontproperties=font_prop)
    ax1.set_xlabel(raw_name, fontproperties=font_prop)
    fig1.tight_layout()
    figs["1"] = fig1

    # -------- 2) Grouped boxplot (raw scale) --------
    df_box_raw = pd.DataFrame({raw_name: raw_series, "Group": group_series}).dropna()

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    sns.boxplot(x="Group", y=raw_name, data=df_box_raw, palette=palette, ax=ax2)
    ax2.set_title(f"Distribution of {raw_name} by Group{raw_suffix}", fontproperties=font_prop)
    ax2.set_xlabel("Group", fontproperties=font_prop)
    ax2.set_ylabel(raw_name, fontproperties=font_prop)
    fig2.tight_layout()
    figs["2"] = fig2

    # -------- 3) Grouped histogram (raw scale) --------
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sns.histplot(
        data=df_box_raw, x=raw_name, hue="Group",
        bins=bins_group, kde=True,
        palette=palette, multiple="dodge",
        ax=ax3
    )
    ax3.set_title(f"{raw_name} Distribution by Group{raw_suffix}", fontproperties=font_prop)
    ax3.set_xlabel(raw_name, fontproperties=font_prop)
    ax3.set_ylabel("Count", fontproperties=font_prop)
    fig3.tight_layout()
    figs["3"] = fig3

    # -------- Log-scale panels (optional) --------
    if show_log_panel:
        # 4) Overall histogram (log scale)
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.histplot(log_series.dropna(), bins=bins_raw, kde=True, color="#6baed6", ax=ax4)
        ax4.set_title(f"{log_name} Distribution", fontproperties=font_prop)
        ax4.set_xlabel(log_name, fontproperties=font_prop)
        fig4.tight_layout()
        figs["4"] = fig4

        # 5) Grouped boxplot (log scale)
        df_box_log = pd.DataFrame({log_name: log_series, "Group": group_series}).dropna()
        fig5, ax5 = plt.subplots(figsize=(6, 5))
        sns.boxplot(x="Group", y=log_name, data=df_box_log, palette=palette, ax=ax5)
        ax5.set_title(f"Distribution of {log_name} by Group", fontproperties=font_prop)
        ax5.set_xlabel("Group", fontproperties=font_prop)
        ax5.set_ylabel(log_name, fontproperties=font_prop)
        fig5.tight_layout()
        figs["5"] = fig5

        # 6) Grouped histogram (log scale)
        fig6, ax6 = plt.subplots(figsize=(8, 5))
        sns.histplot(
            data=df_box_log, x=log_name, hue="Group",
            bins=bins_group, kde=True,
            palette=palette, multiple="dodge",
            ax=ax6
        )
        ax6.set_title(f"{log_name} Distribution by Group", fontproperties=font_prop)
        ax6.set_xlabel(log_name, fontproperties=font_prop)
        ax6.set_ylabel("Count", fontproperties=font_prop)
        fig6.tight_layout()
        figs["6"] = fig6

    return figs




import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_stacked_category_by_group_BOT(
    df,
    cat_col,
    group_col="label",
    figsize=(10, 4),
    title=None,
    cat_level_map=None,
    group_name_map=None,   # e.g., {0: "Benign", 1: "Malignant"}
):
    # 1) Data preparation
    df_stack = df[[cat_col, group_col]].dropna().copy()

    # Only supports binary 0/1 labels
    labels_present = sorted(pd.unique(df_stack[group_col]))
    if set(labels_present) - {0, 1}:
        raise ValueError(f"This function only supports binary labels 0/1, but detected: {labels_present}")
    if len(set(labels_present)) < 2:
        raise ValueError(f"This function requires both group 0 and group 1, but detected: {labels_present}")

    if group_name_map is None:
        group_name_map = {0: "Group 0", 1: "Group 1"}

    df_stack["group_name"] = df_stack[group_col].map(group_name_map)
    group_order = [group_name_map[0], group_name_map[1]]

    # 2) Counts and proportions
    count = (
        df_stack.groupby("group_name")[cat_col]
        .value_counts()
        .rename("count")
    )
    prop = (
        df_stack.groupby("group_name")[cat_col]
        .value_counts(normalize=True)
        .rename("proportion")
    )
    prop = pd.concat([count, prop], axis=1).reset_index()

    cat_levels = sorted(prop[cat_col].unique(), key=lambda x: str(x))

    # 3) Color palettes: group 0 -> Blues, group 1 -> Reds
    cmap_dict = {
        group_name_map[0]: plt.cm.Blues,
        group_name_map[1]: plt.cm.Reds,
    }

    n_cat = len(cat_levels)
    shade_vals = np.linspace(0.3, 0.8, n_cat) if n_cat > 1 else [0.6]

    color_dict = {}
    for i, level in enumerate(cat_levels):
        shade = shade_vals[i]
        for g in group_order:
            color_dict[(g, level)] = cmap_dict[g](shade)

    # 4) Plotting
    fig, ax = plt.subplots(figsize=figsize)
    bottom_dict = {g: 0.0 for g in group_order}

    for level in cat_levels:
        for g in group_order:
            mask = (prop["group_name"] == g) & (prop[cat_col] == level)
            if not mask.any():
                continue
            row = prop.loc[mask].iloc[0]
            proportion = float(row["proportion"])
            count_val = int(row["count"])
            if proportion <= 0:
                continue

            ax.bar(
                g, proportion,
                bottom=bottom_dict[g],
                color=color_dict[(g, level)],
                edgecolor="black"
            )

            level_label = cat_level_map.get(level, str(level)) if cat_level_map is not None else str(level)

            ax.text(
                x=g,
                y=bottom_dict[g] + proportion / 2,
                s=f"{proportion:.0%} (n={count_val}, {level_label})",
                ha="center",
                va="center",
                color="black",
                fontsize=9
            )
            bottom_dict[g] += proportion

    ax.set_ylim(0, 1)
    ax.set_xlabel(group_col if group_col else "Group")
    ax.set_title(title if title is not None else f"{cat_col} distribution by {group_col}")
    plt.tight_layout()
    return fig, ax
