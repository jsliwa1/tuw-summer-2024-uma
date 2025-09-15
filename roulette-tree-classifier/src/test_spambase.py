import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import fetch_openml
from roulette_classifier import RouletteDecisionTreeClassifier
import matplotlib.pyplot as plt
import sys
import os

# Załadowanie danych
data = fetch_openml(name='spambase', version=1)
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target).astype(int)  # Konwersja etykiet do liczb całkowitych

# Funkcja do oceny modelu
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='macro', zero_division=1),
        'Recall': recall_score(y_test, y_pred, average='macro'),
        'F1 Score': f1_score(y_test, y_pred, average='macro')
    }

# Walidacja krzyżowa
def cross_validate_model(clf_class, X, y, max_depths, n_splits=5, **kwargs):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'Build Time']
    results = {metric: {depth: [] for depth in max_depths} for metric in metrics}

    for max_depth in max_depths:
        print(f"Testing max depth: {max_depth}")
        for fold, (train_index, test_index) in enumerate(kf.split(X)):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            # Resetowanie indeksów
            X_train = X_train.reset_index(drop=True)
            y_train = y_train.reset_index(drop=True)
            X_test = X_test.reset_index(drop=True)
            y_test = y_test.reset_index(drop=True)

            clf = clf_class(max_depth=max_depth, **kwargs)
            start_time = time.time()
            clf.fit(X_train, y_train)
            build_time = time.time() - start_time
            evaluation = evaluate_model(clf, X_test, y_test)
            evaluation['Build Time'] = build_time

            for metric in metrics:
                results[metric][max_depth].append(evaluation[metric])
            print(f"Completed fold {fold + 1} for max depth {max_depth}")

    return results

# Testowanie różnych głębokości drzew (zawężony zakres dla przyspieszenia)
max_depths = range(1, 9)

# Walidacja krzyżowa dla tradycyjnego drzewa decyzyjnego
tree_results = cross_validate_model(DecisionTreeClassifier, X, y, max_depths, random_state=42)

# Walidacja krzyżowa dla drzewa decyzyjnego z ruletkowym wyborem
roulette_results = cross_validate_model(RouletteDecisionTreeClassifier, X, y, max_depths, random_state=42)

# Funkcja do obliczenia przedziału ufności
def confidence_interval(data, confidence=0.95):
    data = np.array(data)
    mean = np.mean(data)
    sem = np.std(data) / np.sqrt(len(data))
    h = sem * 1.96  # dla 95% przedziału ufności
    return mean, mean-h, mean+h

# Wyświetlanie wyników na wykresach
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'Build Time']

fig, axs = plt.subplots(3, 2, figsize=(14, 15))
axs = axs.flatten()  # Flatten the axs array for easy indexing

for i, metric in enumerate(metrics):
    tree_metric = [np.mean(tree_results[metric][depth]) for depth in max_depths]
    tree_lower = [np.min(tree_results[metric][depth]) for depth in max_depths]
    tree_upper = [np.max(tree_results[metric][depth]) for depth in max_depths]

    roulette_metric = [np.mean(roulette_results[metric][depth]) for depth in max_depths]
    roulette_lower = [np.min(roulette_results[metric][depth]) for depth in max_depths]
    roulette_upper = [np.max(roulette_results[metric][depth]) for depth in max_depths]

    ax = axs[i]
    ax.plot(max_depths, tree_metric, label='DecisionTree', marker='o')
    ax.fill_between(max_depths, tree_lower, tree_upper, alpha=0.2)
    ax.plot(max_depths, roulette_metric, label='RouletteTree', marker='x')
    ax.fill_between(max_depths, roulette_lower, roulette_upper, alpha=0.2)

    ax.set_title(metric)
    ax.set_xlabel('Max Depth')
    ax.set_ylabel(metric + (' (s)' if metric == 'Build Time' else ''))
    ax.legend()

# Remove the last empty subplot
fig.delaxes(axs[-1])

plt.tight_layout()
plt.show()

# Tworzenie tabeli statystyk
summary_stats = []

for metric in metrics:
    for depth in max_depths:
        tree_values = tree_results[metric][depth]
        roulette_values = roulette_results[metric][depth]
        summary_stats.append({
            'Model': 'DecisionTree',
            'Metric': metric,
            'Max Depth': depth,
            'Average': np.mean(tree_values),
            'Min': np.min(tree_values),
            'Max': np.max(tree_values),
            'Confidence Interval Lower': confidence_interval(tree_values)[1],
            'Confidence Interval Upper': confidence_interval(tree_values)[2]
        })
        summary_stats.append({
            'Model': 'RouletteTree',
            'Metric': metric,
            'Max Depth': depth,
            'Average': np.mean(roulette_values),
            'Min': np.min(roulette_values),
            'Max': np.max(roulette_values),
            'Confidence Interval Lower': confidence_interval(roulette_values)[1],
            'Confidence Interval Upper': confidence_interval(roulette_values)[2]
        })

# Zapisywanie tabeli statystyk do pliku CSV
summary_df = pd.DataFrame(summary_stats)
output_path = os.path.join(os.path.dirname(sys.modules['roulette_classifier'].__file__), 'spambase_results.csv')
summary_df.to_csv(output_path, index=False)

print(f"Results saved to {output_path}")
