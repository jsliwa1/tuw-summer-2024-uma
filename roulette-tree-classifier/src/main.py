import pandas as pd
import numpy as np
import warnings
from roulette_classifier import RouletteDecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

# odfiltrowujemy ostrzeżenia (głównie o reindexowaniu mask boolowskich)
warnings.filterwarnings("ignore", category=UserWarning)

# plik ten ma na celu zobrazowanie przykładowego użytkowania naszego klasyfikatora 

# wczytanie danych oraz oznaczenie, które ze zmiennych są nominalne (1), a które numeryczne (0)
df = pd.read_csv("data/german.csv", sep=";")
df["class"] = df["class"].map({1: 0, 2: 1}) # # WAŻNE!!! - etykiety klas muszą zaczynać się od 0: {0, 1, 2, ...}
categorical_vars = [1,0,1,1,0,1,1,0,1,1,0,1,0,1,1,0,1,0]

# rozbicie danych na atrybuty oraz etykiety
# podział na zbiór train - test
X = df[[col for col in df.columns if col != "class"]]
y = np.array(df["class"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# zainicjalizowanie obiektu klasyfikatora, dopasowanie modelu do danych
rdtc = RouletteDecisionTreeClassifier(max_depth = 5, min_samples_split = 20, min_samples_leaf = 10, min_domination_req_leaf = 0.9,)
rdtc.fit(X_train, y_train, categorical_vars)

# wyświetlenie struktury zbudowanego drzewa
print("\n\n\n", rdtc.visualize_tree(), "\n\n\n")

# predykcja klas na zbiorze testowym
predicted_classes_train = rdtc.predict(X_train)
predicted_classes_test = rdtc.predict(X_test)

# ewaluacja jakości klasyfikacji
acc_score_train = accuracy_score(y_train, predicted_classes_train)
acc_score_test = accuracy_score(y_test, predicted_classes_test)
prec_score_train = precision_score(y_train, predicted_classes_train) 
prec_score_test = precision_score(y_test, predicted_classes_test)
recall_score_train = recall_score(y_train, predicted_classes_train)
recall_score_test = recall_score(y_test, predicted_classes_test)

# wyświetlenie wyników
print(f"TRAIN:\n  Accuracy: {round(acc_score_train, 4)}\n  Precision: {round(prec_score_train, 4)}\n  Recall: {round(recall_score_train)}\n")
print(f"TEST:\n  Accuracy: {round(acc_score_test, 4)}\n  Precision: {round(prec_score_test, 4)}\n  Recall: {round(recall_score_test)}\n")


# wyświetl prawdopodobieństwo przynależności do każdej z klas
predicted_proba_test = rdtc.predict_proba(X_test)
print("Predict_probas:")
for i in range(5):
    print(f"ID: {i}, Class: {y_test[i]}, Predicted probas: {predicted_proba_test[i]}")
print("...")
# wyniki bardzo słabe ze względu na class imbalance (70%-30%)
# praktycznie każdy przykład klasyfikowany jako 0