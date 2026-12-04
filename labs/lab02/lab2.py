import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier

# Wczytanie zbioru danych
X, y = load_breast_cancer(return_X_y=True)

# Podzial na zbior treningowy (80%) i testowy (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model bazowy z domyslnymi hiperparametrami
baseline = RandomForestClassifier(random_state=42)

# Pieciokrotna walidacja krzyzowa
baseline_cv = cross_val_score(
    baseline, X_train, y_train, cv=5, scoring="accuracy"
)

print(
    f"Baseline, dokladnosc CV: {baseline_cv.mean():.4f} "
    f"(odch. std. {baseline_cv.std():.4f})"
)

# Trening na calym zbiorze treningowym i ocena na zbiorze testowym
baseline.fit(X_train, y_train)
baseline_test_acc = baseline.score(X_test, y_test)

print(f"Baseline, dokladnosc na zbiorze testowym: {baseline_test_acc:.4f}")

# ==========================================
# OPTUNA - FUNKCJA CELU I OPTYMALIZACJA
# ==========================================

import optuna

# Funkcja celu: Optuna będzie maksymalizować dokładność CV
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "max_depth": trial.suggest_int("max_depth", 2, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20)
    }

    model = RandomForestClassifier(
        **params,
        random_state=42,
        n_jobs=-1
    )

    score = cross_val_score(
        model, X_train, y_train, cv=5, scoring="accuracy"
    ).mean()

    return score


# Utworzenie badania i uruchomienie 50 prób
study = optuna.create_study(
    direction="maximize",
    study_name="rf_tuning"
)

study.optimize(objective, n_trials=50)

print("\nNajlepsza dokładność CV:", study.best_value)
print("Najlepsze hiperparametry:", study.best_params)


# ==========================================
# PORÓWNANIE MODELU BAZOWEGO I STROJONEGO
# ==========================================

best_model = RandomForestClassifier(
    **study.best_params,
    random_state=42,
    n_jobs=-1
)

best_model.fit(X_train, y_train)
tuned_test_acc = best_model.score(X_test, y_test)

print("\nWYNIKI PORÓWNANIA")
print(f"Model bazowy - test: {baseline_test_acc:.4f}")
print(f"Model strojony - test: {tuned_test_acc:.4f}")
print(f"Najlepszy wynik CV: {study.best_value:.4f}")


# ==========================================
# WIZUALIZACJE
# ==========================================

from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances
)

fig1 = plot_optimization_history(study)
fig1.write_html("optimization_history.html")

fig2 = plot_param_importances(study)
fig2.write_html("param_importances.html")

print("\nZapisano wykresy:")
print("- optimization_history.html")
print("- param_importances.html")

