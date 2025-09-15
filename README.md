# Roulette Decision Tree Classifier

## Autorzy
- **Radosław Makowski**  
- **Jakub Śliwa** 

## Opis projektu
Projekt został zrealizowany w ramach kursu **Uczenie Maszynowe** w semestrze letnim roku 2024.  
Celem było stworzenie własnej implementacji **drzewa decyzyjnego** z mechanizmem **ruletkowego wyboru testów podziału**.  

W klasycznym algorytmie decyzja o podziale węzła opiera się na wyborze najlepszego testu (np. wg entropii lub Gini).  
W naszym podejściu każdy dopuszczalny test ma szansę być wybrany, a jego prawdopodobieństwo zależy od jakości podziału.  

Projekt obejmuje:
- Implementację klasyfikatora **RouletteDecisionTreeClassifier** ze standardowym interfejsem (`fit`, `predict`, `predict_proba`),  
- Eksperymenty na zbiorach **Wine Recognition**, **Breast Cancer Wisconsin** i **Spambase**,  
- Analizę jakości predykcji (Accuracy, Precision, Recall, F1) oraz czasu budowy modelu,  
- Porównanie z klasycznym `DecisionTreeClassifier` z biblioteki **scikit-learn**,  
- Zestaw testów jednostkowych weryfikujących poprawność implementacji.

W tym projekcie odpowiedzialny byłem za implementację klasyfikatora oraz przetestowanie jego funkcjonalności.

## Wykorzystywane biblioteki
- **NumPy** – obliczenia numeryczne,  
- **Pandas** – praca z danymi tabelarycznymi,  
- **scikit-learn** – porównanie z klasycznym drzewem decyzyjnym i obsługa zbiorów danych,  
- **Matplotlib** – wizualizacja wyników,  
- **unittest** – testy jednostkowe.  

## Wyniki i wnioski
- RouletteDecisionTree działa poprawnie, ale ma **dłuższy czas budowy** w porównaniu do standardowego drzewa,  
- Jakość predykcji bywa **bardziej niestabilna** dla małych głębokości,  
- Wraz ze wzrostem maksymalnej głębokości, jakość predykcji **zbliża się do klasycznego drzewa**,  
- Mechanizm ruletki może zwiększać różnorodność podziałów, co potencjalnie przydaje się w **modelach zespołowych** (np. lasach losowych).   

Politechnika Warszawska, 2024