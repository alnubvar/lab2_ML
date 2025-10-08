# lab1_eda_fixed.py
"""
Полный исправленный скрипт для лабораторной работы 1 (EDA) по датасету Pumpkin_Seeds_Dataset.xlsx.

Функции:
- Загрузка данных и создание целевой переменной
- Задача 1: нормированные гистограммы по всем числовым признакам
- Задача 2: детекция многомодальности + гистограммы + violin-plot
- Задача 3: проверка дискретной компоненты (узкие гистограммы)
- Задача 4: расширенные графики + несколько видов матриц корреляций
- Дополнительно: point-biserial корреляция (если scipy), взаимная информация (если sklearn)
- Генерация краткого отчета EDA_report.md

Сохранение графиков в папки: EDA_graphs/Задача1 ... Задача4
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textwrap import dedent

sns.set(style="whitegrid")
plt.rcParams['figure.dpi'] = 150

DATA_FILE = "Pumpkin_Seeds_Dataset.xlsx"
OUT_DIR = "EDA_graphs"

# -----------------------
# Вспомогательные функции
# -----------------------
def ensure_dirs():
    """Создает необходимые директории для сохранения графиков."""
    for i in range(1, 5):
        os.makedirs(os.path.join(OUT_DIR, f"Task{i}"), exist_ok=True)

def save_and_close(figpath):
    """Сохраняет график и закрывает figure."""
    plt.tight_layout()
    plt.savefig(figpath)
    plt.close()

def simple_hist_peaks(values, bins=80, rel_factor=1.5):
    """Надёжная простая детекция пиков по гистограмме (без scipy)."""
    vals = np.asarray(values)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return []
    counts, edges = np.histogram(vals, bins=bins)
    if len(counts) < 3:
        return []
    mean_count = counts.mean()
    peaks_idx = []
    for i in range(1, len(counts) - 1):
        if counts[i] > counts[i-1] and counts[i] > counts[i+1] and counts[i] > mean_count * rel_factor:
            peaks_idx.append(i)
    centers = [ (edges[i] + edges[i+1]) / 2.0 for i in peaks_idx ]
    return centers

def scipy_hist_peaks(values, bins=80, height_factor=1.2, distance=2):
    """Попытка более надежного поиска пиков через scipy.signal.find_peaks.
       Возвращает центры бинов, где найдены пики."""
    try:
        from scipy.signal import find_peaks
    except Exception:
        return None
    vals = np.asarray(values)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return []
    counts, edges = np.histogram(vals, bins=bins)
    if len(counts) < 3:
        return []
    height = counts.mean() * height_factor
    peaks, props = find_peaks(counts, height=height, distance=distance)
    centers = [ (edges[i] + edges[i+1]) / 2.0 for i in peaks ]
    return centers

# -----------------------
# Основная программа
# -----------------------
def main():
    ensure_dirs()
    # Чтение датасета
    if not os.path.exists(DATA_FILE):
        print(f"Файл {DATA_FILE} не найден в текущей директории ({os.getcwd()}). Поместите файл и запустите снова.")
        sys.exit(1)

    try:
        df = pd.read_excel(DATA_FILE)
    except Exception as e:
        print("Ошибка чтения Excel:", e)
        print("Установите openpyxl, если требуется: pip install openpyxl")
        sys.exit(1)

    # --- Обнаружение дат: пробуем только если имя колонки предполагает дату, чтобы избежать предупреждений
    date_cols = []
    for col in df.columns:
        name = str(col).lower()
        if "date" in name or "time" in name:
            parsed = pd.to_datetime(df[col], errors='coerce')
            if parsed.notna().sum() / max(1, len(df)) > 0.8:
                df[col] = parsed
                date_cols.append(col)
    if date_cols:
        print("Распознаны и преобразованы в даты столбцы:", date_cols)
    else:
        print("Дат в датасете не обнаружено или их нет по именам колонок — пропускаю парсинг.")

    # Создание бинарной целевой переменной
    if "Solidity" not in df.columns:
        print("Ошибка: колонка 'Solidity' не найдена в датасете. Проверьте файл.")
        sys.exit(1)
    df["Target"] = (df["Solidity"] <= 0.9903).astype(int)

    # Вывод распределения целевой переменной один раз (без дублирования)
    print("\nРаспределение целевой переменной (одиночный вывод):")
    print(df["Target"].value_counts())

    # Список числовых признаков
    feat = [c for c in df.columns if c not in ("Class","Target")]
    numeric_feats = [c for c in feat if pd.api.types.is_numeric_dtype(df[c])]
    print("\nВыбранные числовые признаки:", numeric_feats)

    # ЗАДАЧА 1: Гистограммы для всех числовых признаков
    print("\n=== Задача 1: гистограммы ===")
    for col in numeric_feats:
        plt.figure(figsize=(6,4))
        sns.histplot(data=df, x=col, hue="Target", stat="probability", common_norm=False,
                     bins=30, alpha=0.6, element='step')
        plt.title(f"Гистограмма: {col} по целевой переменной")
        p = os.path.join(OUT_DIR, "Task1", f"hist_{col}.png")
        save_and_close(p)
        print("Сохранено", p)

    # ЗАДАЧА 2: Детекция многомодальности (пробуем scipy метод сначала, затем простой)
    print("\n=== Задача 2: детекция многомодальности ===")
    multimodal = {}
    for col in numeric_feats:
        # пробуем scipy вариант
        centers = scipy_hist_peaks(df[col].values, bins=80, height_factor=1.3, distance=2)
        if centers is None:
            centers = simple_hist_peaks(df[col].values, bins=80, rel_factor=1.4)
        if len(centers) > 1:
            multimodal[col] = centers

    if multimodal:
        print("Обнаружены многомодальные признаки и приблизительные центры пиков:")
        for k,v in multimodal.items():
            print(f" - {k}: пики ~ {np.round(v, 3)}")
    else:
        print("Не обнаружено сильно многомодальных признаков по выбранным критериям.")

    for col, centers in multimodal.items():
        plt.figure(figsize=(6,4))
        sns.histplot(data=df, x=col, hue="Target", stat="probability", common_norm=False, bins=40, alpha=0.6)
        plt.title(f"Многомодальная гистограмма: {col}")
        save_and_close(os.path.join(OUT_DIR, "Task2", f"hist_multimodal_{col}.png"))

        plt.figure(figsize=(6,4))
        sns.violinplot(x="Target", y=col, data=df, inner="quartile")
        plt.title(f"Violin-plot: {col} по целевой переменной")
        save_and_close(os.path.join(OUT_DIR, "Task2", f"violin_{col}.png"))
        print("Сохранены графики многомодальности для", col)

    # ЗАДАЧА 3: Проверка дискретной компоненты
    print("\n=== Задача 3: проверка дискретной компоненты ===")
    discrete_info = {}
    n = len(df)
    for col in numeric_feats:
        n_unique = df[col].nunique()
        ratio = n_unique / n
        flagged = (n_unique < 50) or (ratio < 0.05)
        discrete_info[col] = {"unique": n_unique, "ratio": ratio, "flagged": flagged}
        print(f"{col}: уникальных={n_unique}, отношение={ratio:.3f}, помечен_как_дискретный={flagged}")

        # гистограмма высокого разрешения для визуализации дискретных пиков
        plt.figure(figsize=(6,4))
        sns.histplot(df[col].dropna(), bins=80, kde=False, color="skyblue")
        plt.title(f"Проверка дискретности: {col} (уникальных={n_unique})")
        save_and_close(os.path.join(OUT_DIR, "Task3", f"discrete_{col}.png"))

    discretely_flagged = [k for k,v in discrete_info.items() if v["flagged"]]
    print("Признаки, помеченные как дискретные по правилу:", discretely_flagged)

    # ЗАДАЧА 4: Другие графики + улучшенные корреляции
    print("\n=== Задача 4: расширенные визуализации и корреляции ===")
    # круговая диаграмма (используем pandas plot чтобы избежать предупреждения палитры seaborn)
    p = os.path.join(OUT_DIR, "Task4", "pie_target.png")
    df["Target"].value_counts().plot.pie(autopct='%1.1f%%', figsize=(4,4), title="Распределение целевой переменной")
    plt.ylabel("")
    save_and_close(p)
    print("Сохранено", p)

    # столбчатая диаграмма через pandas чтобы избежать предупреждения палитры seaborn
    p = os.path.join(OUT_DIR, "Task4", "bar_target.png")
    df["Target"].value_counts().sort_index().plot(kind="bar")
    plt.title("Количество целевой переменной")
    save_and_close(p)
    print("Сохранено", p)

    # boxplots
    for col in ["Area","Perimeter"]:
        if col in df.columns:
            plt.figure(figsize=(5,4))
            sns.boxplot(x="Target", y=col, data=df)
            plt.title(f"Boxplot {col} по целевой переменной")
            p = os.path.join(OUT_DIR, "Task4", f"box_{col}.png")
            save_and_close(p)
            print("Сохранено", p)

    # примеры scatter-plot
    if {"Area","Perimeter"}.issubset(df.columns):
        plt.figure(figsize=(6,4))
        sns.scatterplot(x="Area", y="Perimeter", hue="Target", data=df, alpha=0.6)
        p = os.path.join(OUT_DIR, "Task4", "scatter_area_perimeter.png")
        save_and_close(p)
        print("Сохранено", p)

    if {"Compactness","Solidity"}.issubset(df.columns):
        plt.figure(figsize=(6,4))
        sns.scatterplot(x="Compactness", y="Solidity", hue="Target", data=df, alpha=0.6)
        p = os.path.join(OUT_DIR, "Task4", "scatter_compactness_solidity.png")
        save_and_close(p)
        print("Сохранено", p)

    # аннотированная матрица корреляций
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(12,10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    p = os.path.join(OUT_DIR, "Task4", "heatmap_annotated.png")
    save_and_close(p)
    print("Сохранено", p)

    # маскированная heatmap (нижний треугольник) - аккуратный вид
    mask = np.triu(np.ones_like(corr, dtype=bool))
    plt.figure(figsize=(12,10))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="vlag", center=0)
    p = os.path.join(OUT_DIR, "Task4", "heatmap_masked.png")
    save_and_close(p)
    print("Сохранено", p)

    # clustermap (опционально; требует scipy)
    try:
        import scipy  # просто для проверки
        cg = sns.clustermap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
        cg.fig.suptitle("Clustermap корреляций", y=1.02)
        p = os.path.join(OUT_DIR, "Task4", "clustermap.png")
        cg.savefig(p)
        plt.close()
        print("Сохранено", p)
    except Exception as e:
        print("Clustermap пропущен (scipy может отсутствовать):", e)

    # столбчатая диаграмма корреляции с целевой переменной
    if "Target" in corr.columns:
        corr_target = corr["Target"].drop("Target").sort_values(ascending=False)
        plt.figure(figsize=(6,4))
        sns.barplot(x=corr_target.values, y=corr_target.index)
        plt.title("Корреляция с целевой переменной (Пирсон)")
        p = os.path.join(OUT_DIR, "Task4", "corr_with_target.png")
        save_and_close(p)
        print("Сохранено", p)
        print("\nТоп корреляций с целевой переменной (по Пирсону):")
        print(corr_target.round(3))

    # pairplot для выбранных признаков (try/except для сохранения)
    sel = [c for c in ["Area","Perimeter","Solidity","Equiv_Diameter"] if c in df.columns]
    if len(sel) >= 2:
        try:
            g = sns.pairplot(df[sel + ["Target"]], hue="Target", corner=True)
            p = os.path.join(OUT_DIR, "Task4", "pairplot_selected.png")
            g.savefig(p)
            plt.close()
            print("Сохранено", p)
        except Exception as e:
            print("Pairplot пропущен/сохранение не удалось:", e)

    # KDE: используем fill вместо shade
    if "Aspect_Ration" in df.columns:
        plt.figure(figsize=(6,4))
        sns.kdeplot(df[df["Target"]==0]["Aspect_Ration"], fill=True, label="Target=0")
        sns.kdeplot(df[df["Target"]==1]["Aspect_Ration"], fill=True, label="Target=1")
        plt.title("KDE Aspect_Ration по целевой переменной")
        plt.legend()
        p = os.path.join(OUT_DIR, "Task4", "kde_aspect_ratio.png")
        save_and_close(p)
        print("Сохранено", p)

    # violin для Solidity
    if "Solidity" in df.columns:
        plt.figure(figsize=(6,4))
        sns.violinplot(x="Target", y="Solidity", data=df, inner="quartile")
        plt.title("Violin Solidity по целевой переменной")
        p = os.path.join(OUT_DIR, "Task4", "violin_solidity.png")
        save_and_close(p)
        print("Сохранено", p)

    # Дополнительная статистика: point-biserial и взаимная информация если библиотеки доступны
    pb_results = None
    mi_results = None
    try:
        from scipy.stats import pointbiserialr
        pb_results = {}
        for col in numeric_feats:
            try:
                r, pval = pointbiserialr(df["Target"], df[col])
                pb_results[col] = (r, pval)
            except Exception:
                pb_results[col] = (np.nan, np.nan)
        print("\nPoint-biserial корреляции (признак: r, p):")
        for k,v in sorted(pb_results.items(), key=lambda x: abs(x[1][0]) if not np.isnan(x[1][0]) else 0, reverse=True)[:10]:
            print(f" - {k}: r={v[0]:.3f}, p={v[1]:.3g}")
    except Exception as e:
        print("\nPoint-biserial пропущен (scipy не доступен):", e)

    try:
        from sklearn.feature_selection import mutual_info_classif
        X = df[numeric_feats].fillna(0)
        y = df["Target"]
        mi = mutual_info_classif(X, y, discrete_features=False, random_state=0)
        mi_results = pd.Series(mi, index=numeric_feats).sort_values(ascending=False)
        print("\nТоп признаки по взаимной информации:")
        print(mi_results.head(10).round(4))
    except Exception as e:
        print("\nВзаимная информация пропущена (scikit-learn может отсутствовать):", e)

    # Генерация краткого Markdown отчета
    report = []
    report.append("# EDA Report (автоматически сгенерирован)\n\n")
    report.append(f"**Датасет**: {DATA_FILE}\n\n")
    report.append("## Основная информация\n\n")
    report.append(f"- Образцы: {len(df)}\n")
    report.append(f"- Числовые признаки: {', '.join(numeric_feats)}\n\n")
    report.append("## Распределение целевой переменной\n\n")
    vc = df["Target"].value_counts().to_dict()
    report.append(f"- Target=0: {vc.get(0,0)}\n")
    report.append(f"- Target=1: {vc.get(1,0)}\n\n")

    report.append("## Топ корреляций Пирсона с целевой переменной (отсортировано)\n\n")
    if "Target" in corr.columns:
        for feat_name, val in corr_target.abs().sort_values(ascending=False).items():
            report.append(f"- {feat_name}: corr={corr_target[feat_name]:.3f}\n")
    report.append("\n## Многомодальные признаки (приблизительные пики)\n\n")
    if multimodal:
        for k,v in multimodal.items():
            report.append(f"- {k}: пики ~ {np.round(v,3)}\n")
    else:
        report.append("- не обнаружено\n")

    report.append("\n## Дискретные признаки (помеченные)\n\n")
    for k,v in discrete_info.items():
        if v["flagged"]:
            report.append(f"- {k}: уникальных={v['unique']}, отношение={v['ratio']:.3f}\n")

    report.append("\n## Дополнительные замечания\n\n")
    report.append(dedent("""\
        - Используйте коэффициенты Пирсона-Биссериала и взаимную информацию (если рассчитаны выше), чтобы получить альтернативную оценку значимости признаков для бинарной цели.
        - Низкие значения корреляций для некоторых признаков объясняются тем, что коэффициент Пирсона отражает только линейную зависимость, а Target — бинарный. Поэтому визуальные методы (boxplot, гистограммы) остаются важными.
        - Рассмотрите возможность удаления или объединения сильно коррелированных признаков (Area, Perimeter, Convex_Area), чтобы избежать мультиколлинеарности в модели.
    """))

    out_report = os.path.join(OUT_DIR, "EDA_report.md")
    with open(out_report, "w", encoding="utf-8") as f:
        f.writelines(report)
    print("\nОтчет сохранен в", out_report)
    print("\n=== Все готово. Проверьте изображения в", OUT_DIR)

if __name__ == "__main__":
    main()
