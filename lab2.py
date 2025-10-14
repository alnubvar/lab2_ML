import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

# =========================
# Общие настройки
# =========================
os.makedirs("lab2_plots", exist_ok=True)
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["figure.dpi"] = 300
sns.set_style("whitegrid")

print("=== ЛАБОРАТОРНАЯ РАБОТА 2. ОСНОВНЫЕ ПОНЯТИЯ ML ===\n")

# =============================================================================
# ЗАДАНИЕ 1. ПОДГОТОВКА ДАТАСЕТА
# =============================================================================
print("ЗАДАНИЕ 1. ПОДГОТОВКА ДАТАСЕТА")
print("=" * 50)

def load_and_prepare_data():
    df = pd.read_excel("Pumpkin_Seeds_Dataset.xlsx")

    # 1) Проверка дат (в этом датасете дат нет, но выполним проверку)
    date_cols = []
    for c in df.columns:
        try:
            parsed = pd.to_datetime(df[c], errors="raise", infer_datetime_format=True)
            # если парсится без ошибок и тип не числовой — считаем датой
            if not np.issubdtype(df[c].dtype, np.number):
                date_cols.append(c)
        except Exception:
            pass
    print(f"Датовые столбцы обнаружены: {date_cols if date_cols else 'нет'}")

    # 2) Пропуски → средними по столбцу
    na_before = df.isna().sum().sum()
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mean())
    na_after = df.isna().sum().sum()
    print(f"Пропусков до/после: {na_before} → {na_after}")

    # 3) Кодирование категориальных признаков
    #    - Порядковые (если появятся) → LabelEncoder (здесь таких нет)
    #    - Номинальные (object) → get_dummies (в нашем датасете это 'Class')
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if cat_cols:
        print(f"Категориальные (номинальные) признаки: {cat_cols}")
        df = pd.get_dummies(df, columns=cat_cols, drop_first=False)  # строго по заданию
    else:
        print("Категориальных признаков нет.")

    print(f"Размерность после подготовки: {df.shape}")
    return df

df = load_and_prepare_data()

# =============================================================================
# ЗАДАНИЕ 2. РЕГРЕССИЯ
# =============================================================================
print("\n\nЗАДАНИЕ 2. РЕГРЕССИЯ")
print("=" * 50)

def regression_analysis(df):
    target = "Solidity"
    if target not in df.columns:
        raise ValueError("В данных нет столбца 'Solidity'")

    X = df.drop(columns=[target])
    Y = df[target].astype(float)

    # Обучение линейной регрессии на всём датасете (строго по заданию)
    lr = LinearRegression()
    lr.fit(X, Y)
    pred = lr.predict(X)

    errors = np.abs(pred - Y)
    mean_err = float(np.mean(errors))
    median_err = float(np.median(errors))

    print(f"Средняя арифметическая ошибка: {mean_err:.6f}")
    print(f"Медианная ошибка:            {median_err:.6f}")
    diff_ratio = abs(mean_err - median_err) / max(1e-12, mean_err)
    print(f"Относительное отличие (|mean - median| / mean): {diff_ratio:.2%}")

    # Гистограмма ошибок (с отметками среднего и медианы), + лог-масштаб при необходимости
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(errors, bins=30, edgecolor="black", alpha=0.8)
    axes[0].axvline(mean_err, color="red", linestyle="--", label=f"mean={mean_err:.6f}")
    axes[0].axvline(median_err, color="green", linestyle="--", label=f"median={median_err:.6f}")
    axes[0].set_title("Распределение ошибок |pred - Y|")
    axes[0].set_xlabel("Абсолютная ошибка")
    axes[0].set_ylabel("Частота")
    axes[0].legend()

    axes[1].hist(errors, bins=30, edgecolor="black", alpha=0.8, log=True)
    axes[1].axvline(mean_err, color="red", linestyle="--")
    axes[1].axvline(median_err, color="green", linestyle="--")
    axes[1].set_title("Распределение ошибок (лог. шкала)")
    axes[1].set_xlabel("Абсолютная ошибка")

    plt.tight_layout()
    plt.savefig("lab2_plots/regression_errors.png", bbox_inches="tight")
    plt.close()

    # Как изменится средняя ошибка, если удалить верхние 5–10% по Y (Solidity)
    p95 = np.percentile(Y, 95)
    p90 = np.percentile(Y, 90)

    mask_95 = Y <= p95
    mask_90 = Y <= p90

    lr_95 = LinearRegression().fit(X[mask_95], Y[mask_95])
    err_95 = np.abs(lr_95.predict(X[mask_95]) - Y[mask_95]).mean()

    lr_90 = LinearRegression().fit(X[mask_90], Y[mask_90])
    err_90 = np.abs(lr_90.predict(X[mask_90]) - Y[mask_90]).mean()

    print("\nВлияние удаления больших значений Y (Solidity):")
    print(f"   Базовая средняя ошибка:         {mean_err:.6f}")
    print(f"   После удаления top 5% по Y:     {err_95:.6f}  (изменение {(err_95-mean_err)/mean_err*100:.2f}%)")
    print(f"   После удаления top 10% по Y:    {err_90:.6f}  (изменение {(err_90-mean_err)/mean_err*100:.2f}%)")
    print("Комментарий: удалять крайние по Y уместно, если это артефакты/аномалии;\n"
          "неуместно — если они отражают реальные, пусть и редкие, случаи.")

    return X, Y

X_reg, Y_reg = regression_analysis(df)

# =============================================================================
# ЗАДАНИЕ 2. КЛАССИФИКАЦИЯ
# =============================================================================
print("\n\nЗАДАНИЕ 2. КЛАССИФИКАЦИЯ")
print("=" * 50)

def classification_analysis(df):
    threshold = 0.9903
    Yc = (df["Solidity"] <= threshold).astype(int)
    # Исключаем столбец, по которому строили Yc (Solidity)
    Xc = df.drop(columns=["Solidity"])

    # Логистическая регрессия (по заданию без разделения на train/test)
    scaler = StandardScaler()
    Xc_scaled = scaler.fit_transform(Xc)

    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(Xc_scaled, Yc)
    y_pred = log_reg.predict(Xc_scaled)

    cm = confusion_matrix(Yc, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("Матрица ошибок (confusion_matrix):")
    print(cm)
    print("\nПояснения:")
    print("  TN — истинный 0, предсказан 0")
    print("  FP — истинный 0, предсказан 1 (ошибка 1-го рода)")
    print("  FN — истинный 1, предсказан 0 (ошибка 2-го рода)")
    print("  TP — истинный 1, предсказан 1")

    # Сохраним картинку
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Предсказан 0","Предсказан 1"],
                yticklabels=["Истинный 0","Истинный 1"])
    plt.title("Матрица ошибок — LogisticRegression")
    plt.tight_layout()
    plt.savefig("lab2_plots/confusion_matrix.png", bbox_inches="tight")
    plt.close()

    return Xc_scaled, Yc, log_reg

Xc_scaled, Yc, log_reg = classification_analysis(df)

# =============================================================================
# ЗАДАНИЕ 3. DECISION FUNCTION
# =============================================================================
print("\n\nЗАДАНИЕ 3. DECISION FUNCTION")
print("=" * 50)

def decision_function_analysis(log_reg, Xc_scaled, Yc):
    y_proba = log_reg.predict_proba(Xc_scaled)  # (N, 2): [P(class 0), P(class 1)]
    print("Первые 2 строки predict_proba (P0, P1):")
    print(y_proba[:2], "\n(Сумма в строке = 1.0)")

    # Задаём цены ошибок (пример, как в твоём коде)
    cost_fp = 10  # ошибка 1-го рода
    cost_fn = 15  # ошибка 2-го рода

    # Базовый порог 0.5
    y_pred_base = (y_proba[:,1] > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(Yc, y_pred_base).ravel()
    total_cost_base = fp * cost_fp + fn * cost_fn
    print(f"\nБазовый порог 0.5: убытки = {total_cost_base}")

    # Поиск оптимального порога перебором
    thresholds = np.linspace(0.1, 0.9, 100)
    costs = []
    for thr in thresholds:
        y_tmp = (y_proba[:,1] > thr).astype(int)
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(Yc, y_tmp).ravel()
        costs.append(fp_t * cost_fp + fn_t * cost_fn)
    costs = np.array(costs)
    best_idx = int(np.argmin(costs))
    thr_grid = float(thresholds[best_idx])
    min_cost = int(costs[best_idx])

    # Порог по формуле
    thr_formula = cost_fp / (cost_fp + cost_fn)

    print(f"Оптимальный порог (перебор): {thr_grid:.4f}, убытки: {min_cost}")
    print(f"Порог по формуле:           {thr_formula:.4f}")

    # График убытков от порога
    plt.figure(figsize=(8,5))
    plt.plot(thresholds, costs, label="Суммарные убытки")
    plt.axvline(0.5, color="green", linestyle="--", label="Базовый порог 0.5")
    plt.axvline(thr_grid, color="red", linestyle="--", label=f"Оптимум (перебор) {thr_grid:.3f}")
    plt.axvline(thr_formula, color="orange", linestyle="--", label=f"Формула {thr_formula:.3f}")
    plt.xlabel("Порог вероятности класса 1")
    plt.ylabel("Убытки")
    plt.title("Decision function — убытки vs порог")
    plt.legend()
    plt.tight_layout()
    plt.savefig("lab2_plots/decision_function.png", bbox_inches="tight")
    plt.close()

    return thr_grid, min_cost, thr_formula

thr_grid, min_cost, thr_formula = decision_function_analysis(log_reg, Xc_scaled, Yc)

# =============================================================================
# ЗАДАНИЕ 4. ПЕРЕОБУЧЕНИЕ И КРОСС-ВАЛИДАЦИЯ
# =============================================================================
print("\n\nЗАДАНИЕ 4. ПЕРЕОБУЧЕНИЕ И КРОСС-ВАЛИДАЦИЯ")
print("=" * 50)

def overfitting_and_cv(Xc_scaled, Yc):
    X_train, X_test, y_train, y_test = train_test_split(
        Xc_scaled, Yc, test_size=0.3, random_state=42, stratify=Yc
    )

    # 1) DecisionTreeClassifier
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    dt_train_acc = accuracy_score(y_train, dt.predict(X_train))
    dt_test_acc  = accuracy_score(y_test,  dt.predict(X_test))

    print("DecisionTreeClassifier:")
    print(f"  Train accuracy: {dt_train_acc:.4f}")
    print(f"  Test  accuracy: {dt_test_acc:.4f}")

    # 2) LogisticRegression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_train_acc = accuracy_score(y_train, lr.predict(X_train))
    lr_test_acc  = accuracy_score(y_test,  lr.predict(X_test))

    print("\nLogisticRegression:")
    print(f"  Train accuracy: {lr_train_acc:.4f}")
    print(f"  Test  accuracy: {lr_test_acc:.4f}")

    # 3) Кривые пере/недообучения:
    #    дерево: меняем min_samples_leaf
    #    логистическая: меняем C (свяжем со шкалой листьев для единого графика)
    leaf_sizes = np.arange(1, 51)
    dt_train_scores, dt_test_scores = [], []
    lr_train_scores, lr_test_scores = [], []

    for leaf in leaf_sizes:
        dt_temp = DecisionTreeClassifier(min_samples_leaf=leaf, random_state=42)
        dt_temp.fit(X_train, y_train)
        dt_train_scores.append(accuracy_score(y_train, dt_temp.predict(X_train)))
        dt_test_scores.append(accuracy_score(y_test,  dt_temp.predict(X_test)))

        # Для логистической регрессии привязываем силу регуляризации к оси leaf
        C_val = 1.0 / (0.1 * leaf)   # чем больше leaf, тем сильнее регуляризация (меньше C)
        lr_temp = LogisticRegression(C=C_val, max_iter=1000, random_state=42)
        lr_temp.fit(X_train, y_train)
        lr_train_scores.append(accuracy_score(y_train, lr_temp.predict(X_train)))
        lr_test_scores.append(accuracy_score(y_test,  lr_temp.predict(X_test)))

    # Лучший leaf по тестовой точности
    best_idx = int(np.argmax(dt_test_scores))
    best_leaf = int(leaf_sizes[best_idx])

    plt.figure(figsize=(10,6))
    plt.plot(leaf_sizes, dt_train_scores, label="DT Train", linewidth=2)
    plt.plot(leaf_sizes, dt_test_scores,  label="DT Test", linewidth=2)
    plt.plot(leaf_sizes, lr_train_scores, label="LR Train", linestyle="--")
    plt.plot(leaf_sizes, lr_test_scores,  label="LR Test",  linestyle="--")
    plt.axvline(best_leaf, color="green", linestyle=":", label=f"Лучший leaf={best_leaf}")
    plt.xlabel("min_samples_leaf (DT) /  ~ 1/(0.1*C) (LR)")
    plt.ylabel("Accuracy")
    plt.title("Пере/недообучение: DT vs LR")
    plt.legend()
    plt.tight_layout()
    plt.savefig("lab2_plots/overfitting_curves.png", bbox_inches="tight")
    plt.close()

    print(f"\nЛучший min_samples_leaf для дерева по Test accuracy: {best_leaf}")

overfitting_and_cv(Xc_scaled, Yc)

print("\nВсе графики сохранены в папку: lab2_plots/")
print("Готово ✅")
