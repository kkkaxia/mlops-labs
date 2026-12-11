import optuna
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier

from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances
)

# 1. Dane
X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 2. Model bazowy
baseline = RandomForestClassifier(random_state=42)

baseline_cv = cross_val_score(
    baseline, X_train, y_train,
    cv=5, scoring="accuracy"
)

baseline.fit(X_train, y_train)
baseline_test = baseline.score(X_test, y_test)

# 3. Rozszerzona funkcja celu
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 400
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 2, 20
        ),
        "min_samples_split": trial.suggest_int(
            "min_samples_split", 2, 20
        ),
        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", 1, 10
        ),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None]
        ),
        "criterion": trial.suggest_categorical(
            "criterion", ["gini", "entropy"]
        )
    }

    model = RandomForestClassifier(
        **params,
        random_state=42,
        n_jobs=-1
    )

    scores = cross_val_score(
        model, X_train, y_train,
        cv=5, scoring="accuracy"
    )

    return scores.mean()


# 4. Optymalizacja - minimum 50 prób
study = optuna.create_study(
    direction="maximize",
    study_name="rf_extended"
)

study.optimize(objective, n_trials=50)

# 5. Ocena najlepszego modelu
best_model = RandomForestClassifier(
    **study.best_params,
    random_state=42,
    n_jobs=-1
)

best_model.fit(X_train, y_train)
tuned_test = best_model.score(X_test, y_test)

# 6. Tabela porównawcza
results = pd.DataFrame({
    "Model": ["Bazowy", "Strojony Optuną"],
    "Dokładność CV": [
        baseline_cv.mean(),
        study.best_value
    ],
    "Odchylenie standardowe CV": [
        baseline_cv.std(),
        cross_val_score(
            best_model, X_train, y_train,
            cv=5, scoring="accuracy"
        ).std()
    ],
    "Dokładność testowa": [
        baseline_test,
        tuned_test
    ]
})

print("\nPORÓWNANIE MODELI")
print(results.to_string(index=False))

print("\nNAJLEPSZE HIPERPARAMETRY")
print(study.best_params)

# 7. Zapis wyników
results.to_csv("porownanie_modeli.csv", index=False)
study.trials_dataframe().to_csv(
    "wyniki_optuny.csv", index=False
)

# 8. Wykresy
plot_optimization_history(study).write_html(
    "historia_optymalizacji.html"
)

plot_param_importances(study).write_html(
    "waznosc_hiperparametrow.html"
)

print("\nZapisano:")
print("- porownanie_modeli.csv")
print("- wyniki_optuny.csv")
print("- historia_optymalizacji.html")
print("- waznosc_hiperparametrow.html")
