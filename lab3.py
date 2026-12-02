from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from scipy.io import arff
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    pair_confusion_matrix,
    rand_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
K_VALUES = range(2, 11)
METHODS = ("K-means", "Уорд")
COLORS = ("#006d77", "#bd4f22", "#7252a3")

sns.set_theme(style="whitegrid", font="DejaVu Sans", rc={"figure.dpi": 105})
pd.set_option("display.max_rows", 40)
pd.set_option("display.max_columns", 12)


DATA_PATH = Path("data") / "Date_Fruit_Datasets.arff"
DATA_URL = (
    "https://raw.githubusercontent.com/AsmaSyedTajuddin/Date_fruit_Classification/"
    "a251eaaf12440ab23eb72b1d83549cf9cbcf04e5/Date_Fruit_Datasets/Date_Fruit_Datasets.arff"
)
DATA_SHA256 = "98d70c442ae18f437b5b1851175a749a0abf3ff3ced57f5098abaf6cd30ee419"


def load_dataset():
    exists = DATA_PATH.is_file()
    if exists:
        content = DATA_PATH.read_bytes()
    else:
        with urlopen(DATA_URL, timeout=30) as response:
            content = response.read()

    if sha256(content).hexdigest() != DATA_SHA256:
        raise ValueError(f"Контрольная сумма набора не совпала: {DATA_PATH}")

    if not exists:
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=DATA_PATH.parent) as temp_dir:
            temporary = Path(temp_dir) / DATA_PATH.name
            temporary.write_bytes(content)
            temporary.replace(DATA_PATH)

    records, _ = arff.loadarff(DATA_PATH)
    table = pd.DataFrame(records)
    table.index = pd.RangeIndex(1, len(table) + 1, name="Наблюдение")
    table["Class"] = table["Class"].str.decode("ascii")
    return table


dataset = load_dataset()
sorts = dataset["Class"]
raw = dataset.drop(columns="Class")

print(f"Размер таблицы: {dataset.shape[0]} × {dataset.shape[1]}")
print(f"Числовых признаков: {raw.shape[1]}, сортов: {sorts.nunique()}")
print(f"Полных дубликатов: {dataset.duplicated().sum()}")
print(f"Дубликатов по 34 признакам: {raw.duplicated().sum()}")
print(f"Константных признаков: {raw.nunique().eq(1).sum()}")
display(dataset.dtypes.astype(str).value_counts().rename("Число столбцов").to_frame())

description = raw.describe().T[["min", "50%", "max", "mean", "std"]]
description.columns = ["Мин.", "Медиана", "Макс.", "Среднее", "Стандартное отклонение"]
description["Асимметрия"] = raw.skew()
description["Пропуски"] = raw.isna().sum()
print(f"Пропусков во всей таблице: {dataset.isna().sum().sum()}")
display(description.round(4))


q1 = raw.quantile(0.25)
q3 = raw.quantile(0.75)
iqr = q3 - q1
flagged = raw.lt(q1 - 1.5 * iqr) | raw.gt(q3 + 1.5 * iqr)
outer_limit = q3["ASPECT_RATIO"] + 3 * iqr["ASPECT_RATIO"]
extreme = raw["ASPECT_RATIO"].gt(outer_limit)
clean = raw.loc[~extreme].copy()

flagged_fruits = flagged.any(axis=1)
print(f"За внутренними границами хотя бы по одному признаку: "
      f"{flagged_fruits.sum()} из {len(raw)} ({flagged_fruits.mean():.1%})")
print(f"Внешняя верхняя граница ASPECT_RATIO: {outer_limit:.4f}")
print(f"Наблюдений выше внешней границы: {extreme.sum()}")
display(flagged.sum().nlargest(8).rename("Выходов за внутренние границы").to_frame())
display(raw.nlargest(3, "ASPECT_RATIO")[["AREA", "MAJOR_AXIS", "MINOR_AXIS", "ASPECT_RATIO", "ROUNDNESS"]])

fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), layout="constrained")
for ax, values, title in zip(axes, (raw, clean), ("Все плоды", "После исключения выброса")):
    sns.boxplot(data=values, x="ASPECT_RATIO", ax=ax, color=COLORS[0])
    ax.set_title(title)
plt.show()


def plot_distributions(frame, columns, title):
    rows = (len(columns) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(12, 2.1 * rows), layout="constrained")
    for ax, column in zip(axes.flat, columns):
        values = frame[column]
        sns.histplot(values, bins=24, stat="density", ax=ax, color=COLORS[0], edgecolor="white")
        grid = np.linspace(values.min(), values.max(), 160)
        ax.plot(grid, norm.pdf(grid, values.mean(), values.std()), color=COLORS[1], lw=1.4)
        ax.set_title(column, fontsize=10)
        ax.set(xlabel="", ylabel="")
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=13)
    plt.show()


plot_distributions(clean, clean.columns[:16], "Распределения признаков размера и формы")
plot_distributions(clean, clean.columns[16:], "Распределения характеристик цвета")


correlation = clean.corr()
pairs = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), k=1)).stack()
pairs.index.names = ["Признак 1", "Признак 2"]
pairs = pairs.rename("r").to_frame()
pairs["|r|"] = pairs["r"].abs()
strong = pairs.loc[pairs["|r|"].ge(0.95)].sort_values("|r|", ascending=False)
print(f"Пар с |r| ≥ 0,95: {len(strong)} из {len(pairs)} ({len(strong) / len(pairs):.1%})")
display(strong.head(10).round(4))

fig, ax = plt.subplots(figsize=(10.5, 9.2), layout="constrained")
sns.heatmap(correlation, cmap="vlag", center=0, vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("Корреляции Пирсона между числовыми признаками")
ax.tick_params(labelsize=8)
plt.show()


scaler = StandardScaler()
X = scaler.fit_transform(clean)
scaled = pd.DataFrame(X, index=clean.index, columns=clean.columns)
print(f"Размер матрицы для кластеризации: {X.shape}")
print(f"Наибольший модуль среднего: {scaled.mean().abs().max():.2e}")
print(f"Стандартные отклонения: от {scaled.std(ddof=0).min():.4f} до {scaled.std(ddof=0).max():.4f}")

profile_columns = ["AREA", "ASPECT_RATIO", "ROUNDNESS", "MeanRR", "StdDevRB"]
scatter_matrix = sns.pairplot(
    scaled[profile_columns], corner=True, height=2.15, diag_kind="hist",
    plot_kws={"s": 14, "alpha": 0.5, "linewidth": 0, "color": COLORS[0]},
    diag_kws={"bins": 20, "color": COLORS[0]},
)
scatter_matrix.figure.suptitle("Матрица рассеивания стандартизированных признаков", y=1.02)
plt.show()


def fit_kmeans(matrix, k):
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(matrix)


def fit_ward(matrix, k):
    tree = linkage(matrix, method="ward")
    return cut_tree(tree, n_clusters=k).ravel()


kmeans_grid = {k: fit_kmeans(X, k) for k in range(1, 11)}
ward_tree = linkage(X, method="ward")
ward_grid = dict(zip(K_VALUES, cut_tree(ward_tree, n_clusters=list(K_VALUES)).T))
inertia = pd.Series({k: model.inertia_ for k, model in kmeans_grid.items()}, name="Инерция")
scaled_inertia = (inertia - inertia.iloc[-1]) / (inertia.iloc[0] - inertia.iloc[-1])
normalized_k = (inertia.index - inertia.index.min()) / (inertia.index.max() - inertia.index.min())
chord_distance = (1 - normalized_k - scaled_inertia) / np.sqrt(2)
elbow_k = int(chord_distance.idxmax())
lower_height = pd.Series({k: ward_tree[-k, 2] for k in K_VALUES})
upper_height = pd.Series({k: ward_tree[-(k - 1), 2] for k in K_VALUES})
ward_gaps = upper_height - lower_height
ward_gap_k = int(ward_gaps.idxmax())

label_grids = {
    METHODS[0]: {k: kmeans_grid[k].labels_ for k in K_VALUES},
    METHODS[1]: ward_grid,
}
with threadpool_limits(limits=1):
    silhouettes = pd.DataFrame({
        method: {k: silhouette_score(X, labels) for k, labels in grid.items()}
        for method, grid in label_grids.items()
    }).rename_axis("k")

best_silhouette_k = silhouettes.idxmax().astype(int)
print(f"Локоть K-means: k = {elbow_k}")
print(f"Самый широкий интервал высоты у Уорда: k = {ward_gap_k}, "
      f"от {lower_height[ward_gap_k]:.2f} до {upper_height[ward_gap_k]:.2f}")
print("Максимум силуэта по методам:", best_silhouette_k.to_dict())

selection = silhouettes.add_prefix("Силуэт · ")
selection["До хорды · K-means"] = chord_distance
selection["Мин. группа · K-means"] = [np.bincount(kmeans_grid[k].labels_).min() for k in K_VALUES]
selection["Интервал высоты · Уорд"] = ward_gaps
display(selection.round(3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
axes[0].plot(inertia.index, inertia, marker="o", color=COLORS[0])
axes[0].plot(inertia.index[[0, -1]], inertia.iloc[[0, -1]], ":", color="0.5", label="Хорда")
axes[0].axvline(elbow_k, ls="--", color="0.35", label=f"Локоть, k={elbow_k}")
axes[0].set(title="Метод локтя для K-means", xlabel="Число кластеров k", ylabel="Инерция")
axes[0].set_xticks(inertia.index)
axes[0].legend()
for method, color in zip(METHODS, COLORS):
    axes[1].plot(silhouettes.index, silhouettes[method], marker="o", color=color, label=method)
    k_max = best_silhouette_k[method]
    axes[1].scatter(k_max, silhouettes.loc[k_max, method], s=95, facecolors="none", edgecolors=color)
axes[1].set(title="Влияние k на силуэт", xlabel="Число кластеров k", ylabel="Средний силуэт")
axes[1].set_xticks(silhouettes.index)
axes[1].legend()
plt.show()


selected_k = elbow_k
cut_height = (lower_height[selected_k] + upper_height[selected_k]) / 2
fig, ax = plt.subplots(figsize=(11, 4.7), layout="constrained")
dendrogram(
    ward_tree, truncate_mode="lastp", p=24, color_threshold=cut_height,
    labels=clean.index.astype(str).tolist(), above_threshold_color="0.4", leaf_font_size=9, ax=ax,
)
ax.axhline(cut_height, color=COLORS[1], ls="--", label=f"Срез на {selected_k} группы")
ax.set(title="Дендрограмма метода Уорда (24 конечные ветви)",
       xlabel="Номер наблюдения или число объектов в ветви (в скобках)", ylabel="Высота слияния")
ax.legend()
plt.show()


def quality(matrix, labels, reference):
    (_, false_positive), (false_negative, true_positive) = pair_confusion_matrix(reference, labels)
    with threadpool_limits(limits=1):
        return {
            "Silhouette ↑": silhouette_score(matrix, labels),
            "CH ↑": calinski_harabasz_score(matrix, labels),
            "DB ↓": davies_bouldin_score(matrix, labels),
            "Rand ↑": rand_score(reference, labels),
            "ARI ↑": adjusted_rand_score(reference, labels),
            "Парный Jaccard ↑": true_positive / (true_positive + false_positive + false_negative),
        }


def order_by_color(labels):
    means = clean["MeanRR"].groupby(labels).mean().sort_values()
    mapping = {original: number for number, original in enumerate(means.index, start=1)}
    return np.array([mapping[label] for label in labels])


reference = sorts.loc[clean.index]
partitions = {
    method: order_by_color(grid[selected_k]) for method, grid in label_grids.items()
}
metrics = pd.DataFrame.from_dict(
    {method: quality(X, labels, reference) for method, labels in partitions.items()}, orient="index",
)
display(metrics.rename_axis("Метод").round(3))
print(f"ARI между двумя разбиениями: {adjusted_rand_score(*partitions.values()):.3f}")
print("Одни и те же плоды в разбиениях двух методов")
display(pd.crosstab(
    pd.Series(partitions[METHODS[0]], name=METHODS[0]),
    pd.Series(partitions[METHODS[1]], name=METHODS[1]),
))


sort_sizes = reference.value_counts().rename("Плодов")
sort_pairs = (sort_sizes * (sort_sizes - 1) // 2).rename("Пар одного сорта")
display(pd.concat([sort_sizes, sort_pairs], axis=1))

n_permutations = 1000
permutation_rng = np.random.default_rng(SEED)
null_scores = {method: [] for method in METHODS}
for _ in range(n_permutations):
    shuffled = permutation_rng.permutation(len(reference))
    for method, labels in partitions.items():
        null_scores[method].append(adjusted_rand_score(reference, labels[shuffled]))

null_ari = pd.DataFrame(null_scores)
baseline = pd.DataFrame({
    "Наблюдаемый ARI": metrics["ARI ↑"],
    "Средний случайный ARI": null_ari.mean(),
    "Квантиль 2,5%": null_ari.quantile(0.025),
    "Квантиль 97,5%": null_ari.quantile(0.975),
}).rename_axis("Метод")
display(baseline.round(5))


cluster_centers = {}
for method, labels in partitions.items():
    cluster_ids = np.unique(labels)
    centers = np.vstack([X[labels == cluster].mean(axis=0) for cluster in cluster_ids])
    cluster_centers[method] = centers
    between = cdist(centers, centers)
    with threadpool_limits(limits=1):
        individual_silhouettes = silhouette_samples(X, labels)
    rows = []
    for position, cluster in enumerate(cluster_ids):
        mask = labels == cluster
        members = X[mask]
        distances = np.linalg.norm(members - centers[position], axis=1)
        rows.append({
            "Кластер": cluster,
            "Плодов": mask.sum(),
            "Среднее до центра": distances.mean(),
            "RMS до центра": np.sqrt(np.mean(distances**2)),
            "Среднее между парами": pdist(members).mean() if len(members) > 1 else np.nan,
            "До ближайшего центра": np.delete(between[position], position).min(),
            "Средний силуэт": individual_silhouettes[mask].mean(),
        })

    print(f"{method} — компактность кластеров")
    display(pd.DataFrame(rows).set_index("Кластер").round(3))
    print("Межкластерные расстояния между центрами")
    display(pd.DataFrame(between, index=cluster_ids, columns=cluster_ids).round(3))
    print("Центры кластеров в исходных единицах")
    original_centers = pd.DataFrame(
        scaler.inverse_transform(centers), index=cluster_ids, columns=clean.columns,
    ).rename_axis("Кластер")
    display(original_centers.loc[:, profile_columns].round(2))
    print("Состав кластеров по сортам (число плодов и процент внутри кластера)")
    composition = pd.crosstab(pd.Series(labels, index=clean.index, name="Кластер"), reference)
    fractions = composition.div(composition.sum(axis=1), axis="index")
    display(composition.astype(str) + " (" + fractions.map("{:.1%}".format) + ")")


# Доля разброса признака, объясняемая различиями между центрами кластеров.
feature_separation = {}
for method, labels in partitions.items():
    counts = np.unique(labels, return_counts=True)[1]
    offsets = cluster_centers[method] - X.mean(axis=0)
    between_ss = (counts[:, None] * offsets**2).sum(axis=0)
    total_ss = ((X - X.mean(axis=0))**2).sum(axis=0)
    feature_separation[method] = pd.Series(between_ss / total_ss, index=clean.columns)

display(pd.DataFrame(feature_separation).sort_values(METHODS[0], ascending=False).head(10).round(3))


k_sensitivity = pd.DataFrame({
    k: {
        "Инерция": inertia.loc[k],
        "Силуэт": silhouettes.loc[k, METHODS[0]],
        "CH": calinski_harabasz_score(X, kmeans_grid[k].labels_),
        "ARI с сортами": adjusted_rand_score(reference, kmeans_grid[k].labels_),
        "Минимум объектов в кластере": np.bincount(kmeans_grid[k].labels_).min(),
    }
    for k in K_VALUES
}).T.rename_axis("k")
k_sensitivity["Минимум объектов в кластере"] = k_sensitivity["Минимум объектов в кластере"].astype(int)
display(k_sensitivity.round(3))

external_k = int(k_sensitivity["ARI с сортами"].idxmax())
external_labels = pd.Series(order_by_color(kmeans_grid[external_k].labels_), index=clean.index, name="Кластер")
print(f"Состав групп при максимальном ARI с сортами, k={external_k}")
display(pd.crosstab(external_labels, reference))


def matched_counts(base_labels, new_labels, base_ids):
    """Таблица переходов после сопоставления кластеров по максимуму совпадений."""
    counts = pd.crosstab(np.asarray(base_labels), np.asarray(new_labels))
    counts = counts.reindex(index=base_ids, fill_value=0)
    rows, cols = linear_sum_assignment(counts.to_numpy(), maximize=True)
    names = dict(zip(counts.columns[cols], counts.index[rows]))
    return counts.rename(columns=names).reindex(columns=base_ids, fill_value=0).to_numpy()


candidate_labels = {
    (method, k): grid[k]
    for method, grid in label_grids.items()
    for k in sorted({selected_k, int(best_silhouette_k[method])})
}
cluster_ids = np.arange(1, selected_k + 1)
pooled_counts = {method: np.zeros((selected_k, selected_k), dtype=int) for method in METHODS}
stability_rows = []
rng = np.random.default_rng(SEED)
for repeat in range(1, 21):
    subset = np.sort(rng.choice(len(clean), size=int(0.8 * len(clean)), replace=False))
    sample = StandardScaler().fit_transform(clean.iloc[subset])
    sample_tree = linkage(sample, method="ward")
    for (method, k), full_labels in candidate_labels.items():
        if method == METHODS[0]:
            labels = fit_kmeans(sample, k).labels_
        else:
            labels = cut_tree(sample_tree, n_clusters=k).ravel()
        with threadpool_limits(limits=1):
            sample_silhouette = silhouette_score(sample, labels)
        stability_rows.append({
            "Повтор": repeat, "Метод": method, "k": k, "Силуэт": sample_silhouette,
            "ARI": adjusted_rand_score(full_labels[subset], labels),
        })
        if k == selected_k:
            pooled_counts[method] += matched_counts(partitions[method][subset], labels, cluster_ids)

stability = pd.DataFrame(stability_rows)
print("ARI с полным разбиением на тех же плодах за 20 повторов")
display(stability.groupby(["Метод", "k"])["ARI"].agg(["mean", "std", "min", "max"]).rename(columns={
    "mean": "Среднее", "std": "Ст. отклонение", "min": "Мин.", "max": "Макс.",
}).round(3))

km_samples = stability.loc[stability["Метод"].eq(METHODS[0])]
sample_scores = km_samples.pivot(index="Повтор", columns="k", values="Силуэт")
peak_k = int(best_silhouette_k[METHODS[0]])
gain = sample_scores[peak_k] - sample_scores[selected_k]
print(f"Силуэт K-means, разность S({peak_k}) − S({selected_k}) на одних и тех же подвыборках")
print(f"Среднее {gain.mean():.4f}, диапазон от {gain.min():.4f} до {gain.max():.4f}. "
      f"Положительная разность в {gain.gt(0).sum()} из {len(gain)} повторов.")

for method, counts in pooled_counts.items():
    transitions = pd.DataFrame(counts, index=cluster_ids, columns=cluster_ids)
    transitions.index.name = "Кластер полного разбиения"
    print(f"{method}, k={selected_k}. Назначения на подвыборках, % внутри исходной группы")
    display(transitions.div(transitions.sum(axis=1), axis="index").mul(100).round(1))


def partition(matrix, method, k):
    if method == METHODS[0]:
        return fit_kmeans(matrix, k).labels_
    return fit_ward(matrix, k)


reduced_columns = []
for column in clean.columns:
    if correlation.loc[column, reduced_columns].abs().lt(0.95).all():
        reduced_columns.append(column)
print(f"Признаков после уменьшения избыточности: {len(reduced_columns)}")
print(", ".join(reduced_columns))

X_raw = StandardScaler().fit_transform(raw)
X_reduced = StandardScaler().fit_transform(clean[reduced_columns])

outlier_effects = []
feature_effects = []
for method, labels in partitions.items():
    raw_labels = partition(X_raw, method, selected_k)[(~extreme).to_numpy()]
    overlap = matched_counts(labels, raw_labels, cluster_ids)
    changed = overlap.sum() - overlap.trace()
    outlier_effects.append({
        "Метод": method,
        "ARI без/с выбросом": adjusted_rand_score(labels, raw_labels),
        "Сменили кластер": changed,
        "Доля, %": 100 * changed / len(labels),
    })
    reduced_labels = partition(X_reduced, method, selected_k)
    feature_effects.append({
        "Метод": method,
        "ARI между 34 и 21 признаком": adjusted_rand_score(labels, reduced_labels),
        "ARI с сортами · 34 признака": metrics.loc[method, "ARI ↑"],
        "ARI с сортами · 21 признак": adjusted_rand_score(reference, reduced_labels),
    })
print(f"Влияние наблюдения № {raw.index[extreme].item()} на {len(clean)} общих плодах")
display(pd.DataFrame(outlier_effects).set_index("Метод").round(3))
print("Чувствительность к набору признаков")
display(pd.DataFrame(feature_effects).set_index("Метод").round(3))


pca = PCA(n_components=2, svd_solver="full")
projection = pca.fit_transform(X)
explained = pca.explained_variance_ratio_
print(f"Суммарная объяснённая дисперсия PC1 и PC2: {explained.sum():.1%}")

cluster_colors = sns.color_palette("colorblind", n_colors=selected_k)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True, layout="constrained")
for ax, (method, labels) in zip(axes, partitions.items()):
    projected_centers = pca.transform(cluster_centers[method])
    for index, (cluster, color) in enumerate(zip(np.unique(labels), cluster_colors)):
        points = projection[labels == cluster]
        ax.scatter(points[:, 0], points[:, 1], s=18, color=color, alpha=0.58, linewidth=0,
                   label=f"Кластер {cluster} ({len(points)})")
        ax.scatter(*projected_centers[index], marker="X", s=135, color=color,
                   edgecolors="white", linewidths=1.3, zorder=5)
    ax.set(title=method, xlabel=f"PC1 ({explained[0]:.1%})")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", fontsize=9)
axes[0].set_ylabel(f"PC2 ({explained[1]:.1%})")
plt.show()

pca_correlations = pd.DataFrame(
    np.corrcoef(X.T, projection.T)[:-2, -2:], index=clean.columns, columns=["PC1", "PC2"],
)
pca_correlations["Объяснённая доля дисперсии признака"] = pca_correlations.pow(2).sum(axis=1)
display(pca_correlations.sort_values("Объяснённая доля дисперсии признака", ascending=False).head(8).round(3))
