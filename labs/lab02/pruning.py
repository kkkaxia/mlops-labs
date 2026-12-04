import optuna
from optuna.trial import TrialState

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

# Wczytanie danych
X, y = load_breast_cancer(return_X_y=True)

# Podział danych
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Dodatkowy zbiór walidacyjny
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.25,
    random_state=42, stratify=y_train
)

# Funkcja celu z mechanizmem przycinania
def objective_pruning(trial):
    params = {
        "n_estimators": 300,
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-3, 0.3, log=True
        ),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
    }

    model = GradientBoostingClassifier(
        **params, random_state=42
    )
    model.fit(X_tr, y_tr)

    for step, y_pred in enumerate(model.staged_predict(X_val)):
        acc = accuracy_score(y_val, y_pred)

        trial.report(acc, step)

        if trial.should_prune():
            raise optuna.TrialPruned()

    return acc


# Badanie z MedianPruner
study_pruned = optuna.create_study(
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=20
    )
)

# 40 prób
study_pruned.optimize(objective_pruning, n_trials=40)

# Podsumowanie
pruned = [
    t for t in study_pruned.trials
    if t.state == TrialState.PRUNED
]

complete = [
    t for t in study_pruned.trials
    if t.state == TrialState.COMPLETE
]

print("\nWYNIKI MEDIAN PRUNER")
print("Próby ukończone:", len(complete))
print("Próby przycięte:", len(pruned))
print("Najlepsza dokładność:", study_pruned.best_value)
print("Najlepsze parametry:", study_pruned.best_params)
from optuna.visualization import plot_optimization_history,
plot_param_importances
2
3 # Historia optymalizacji
4 fig1 = plot_optimization_history(study)
5 fig1.show()
6
7 # Waznosc hiperparametrow
8 fig2 = plot_param_importances(study)
9 fig2.show()

from optuna.visualization import plot_optimization_history,
plot_param_importances
2
3 # Historia optymalizacji
4 fig1 = plot_optimization_history(study)
5 fig1.show()
6
7 # Waznosc hiperparametrow
8 fig2 = plot_param_importances(study)
9 fig2.show()

