import pandas as pd
import numpy as np



# klasa ta ma na celu obrazowanie węzła lub liścia w drzewie decyzyjnym
# trzyma ona dane sama o sobie, tzn. wie:
# a) czy jest liściem, czy węzłem
# b) jeśli węzeł: na jakim atrybucie następuje podział, czy atrybut jest nominalny, 
#       jaka jest wartość progowa podziału, jakie jest jego lewe i prawe dziecko
# c) jeśli liść: jaka jest dominująca klasa w liściu, jakie są liczności klas przykładów


class Node:
    
    def __init__(self):
        
        self.is_terminal_node = None
        
        self.feature_name = None
        self.is_nominal_feature = None
        self.threshold = None
        
        self.left_child = None
        self.right_child = None
        
        self.pred_class = None
        self.class_counts = None
        
        
    # metoda mająca na celu wizualizację węzła
    # parametr indetation oznacza wcięcie z lewej strony w celu lepszego zobrazowania drzewiastej struktury
    def visualize_node(self, indentation: int, prefix: str = "") -> str:
        indentation_spaces = ' ' * indentation
        if self.is_terminal_node:
            return indentation_spaces + prefix + f'Leaf - predicted class: {self.pred_class}, class counts: {[val for val in self.class_counts.values()]}\n'
        else:
            str_repr = f'Node - feature: {self.feature_name}, is_nominal: {self.is_nominal_feature}, threshold: {self.threshold}\n'
            left_child_repr = self.left_child.visualize_node(indentation + 4, 'L: ')
            right_child_repr = self.right_child.visualize_node(indentation + 4, 'R: ')
            return indentation_spaces + prefix + str_repr + left_child_repr + right_child_repr
    
    
    # metoda umożliwiająca przetworzenie węzła w liść
    # po przekazaniu informacji węzłowi, że staje się on liściem, ustawia on sobie sam wszystkie istotne parametry
    def make_leaf(self, y: np.ndarray, instances: np.ndarray):
        
        # zaznacz, że węzeł jest liściem
        self.is_terminal_node = True
        
        # oblicz liczbę wystąpień przykładów o danej klasie w tym liściu 
        clazz, clazz_count = np.unique(y[instances], return_counts=True)
        clazz_count_dict = dict(zip(clazz, clazz_count))
        
        # wylicz liczbę wystąpień dla wszystkich możliwych klas (w tym tych niereprezentowanych w tym liściu)
        self.class_counts = {value: clazz_count_dict.get(value, 0) for value in np.unique(y)}
        
        # wybierz klasę, którą przewidywał będzie liść (obciążenie preferencji - klasa o niższej wartości kodu)
        self.pred_class = max(self.class_counts, key=self.class_counts.get)
        
    
    # metoda umożliwiająca zapisanie w węźle wybranego testu
    # po przekazaniu informacji węzłowi, uaktualnia on sobie wszystkie swoje istotne parametry    
    def make_split(self, feature_name: str, is_nominal_feature: bool, threshold: float, left_child, right_child):
        
        # potwierdź, że węzeł nie jest terminalny
        self.is_terminal_node = False
        
        # zapisz info o wybranym podziale
        self.feature_name = feature_name
        self.is_nominal_feature = is_nominal_feature
        self.threshold = int(threshold) if is_nominal_feature else threshold
        
        # zapisz info o węzłach potomnych
        self.left_child = left_child
        self.right_child = right_child
        
    
    # metoda umożliwiająca predykcję klas dla danych przykładów
    # aby uniknąć wykonywania predykcji dla każdego z przykładów osobno,
    # jako parametr podany zostaje array, który na podstawie indeksów rzędów jest uzupełniany o etykiety klas
    # jeżeli węzeł jest liściem, to dla wszystkich instancji dokonuje predykcji najliczniejszej klasy
    # jeżeli w węźle jest podział, to dzieli on instancje i wywołuje predykcje w węzłach potomnych
    def predict(self, X: pd.DataFrame, instances: np.ndarray, predictions: np.ndarray):
        
        if self.is_terminal_node:
            predictions[instances] = self.pred_class
        else:
            left_subtree_instances = np.array(X.iloc[instances][X[self.feature_name] == self.threshold].index) if self.is_nominal_feature else np.array(X.iloc[instances][X[self.feature_name] <= self.threshold].index)
            right_subtree_instances = np.setdiff1d(instances, left_subtree_instances)
            self.left_child.predict(X, left_subtree_instances, predictions)
            self.right_child.predict(X, right_subtree_instances, predictions)
        
    
    # metoda działająca na analogicznej zasadzie co predict()
    # z tą różnicą, że zamiast pojedynczej klasy zwracane jest prawd. przynależności przykładu do każdej z klas
    def predict_proba(self, X: pd.DataFrame, instances: np.ndarray, predicted_probas: np.ndarray):
        
        if self.is_terminal_node:
            
            total_count = sum(self.class_counts.values())
            probas = np.zeros(len(self.class_counts))
            for key, value in self.class_counts.items():
                probas[key] = round(value / total_count, 4)
            predicted_probas[instances] = probas
            
        else:
           
            left_subtree_instances = np.array(X.iloc[instances][X[self.feature_name] == self.threshold].index) if self.is_nominal_feature else np.array(X.iloc[instances][X[self.feature_name] <= self.threshold].index)
            right_subtree_instances = np.setdiff1d(instances, left_subtree_instances)
            self.left_child.predict_proba(X, left_subtree_instances, predicted_probas)
            self.right_child.predict_proba(X, right_subtree_instances, predicted_probas)
    
    
    
# klasa mająca na celu obrazowanie drzewa decyzyjnego składającego się z węzłów (również terminalnych, czyli liści)
# jest to struktura danych wykorzystywana przez RouletteDecisionTreeClassifier
# chowa w sobie wszystkie szczegóły implementacyjne
# udostępnia na zewnątrz metody umożliwiające budowę drzewa, predykcję oraz wizualizację

# parametry:
# criterion - {'gini', 'entropy'} - miara nieczystości zbiorów po podziale
# max_depth - maksymalna głębokość budowanego drzewa
# min_samples_split - minimalna liczba przykładów w węźle konieczna do dokonania podziału
# min_samples_leaf - minimalna liczba przykładów koniecznych do utworzenia liścia
# min_domination_req_leaf - minimalny udział przykładów jednej klasy w węźle, by automatycznie utoworzyć liść
# random_state - parametr mający na celu zapewnienie powtarzalności dla testów


class RouletteTree:
    
    def __init__(self, criterion: str, max_depth: int, min_samples_split: int,
                 min_samples_leaf: int, min_domination_req_leaf: float, random_state: int):
        
        self._root = Node()
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_domination_req_leaf = min_domination_req_leaf
        self.is_structured = False
        np.random.seed(random_state)
    
    # metoda mająca na celu umożliwienie wizualizacji struktury drzewa
    def visualize_tree(self) -> str:
        return self._root.visualize_node(0)
    
    
    # metoda umożliwiająca predykcję etykiet klas na podstawie wartości atrybutów nowych przykładów
    # na wejściu otrzymuje macierz atrybutów, a zwraca wektor przewidywanych klas
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        
        # zainicjalizuj wektor przewidywanych klas wartościami -1
        predicted_classes = np.full(X.shape[0], -1)
       
        # zainicjalizuj wektor indeksów wszystkich przykładów
        instances = np.arange(X.shape[0])
        
        # wywołaj rekurencyjną metodę wypełniającą wektor przewidywanych klas
        self._root.predict(X, instances, predicted_classes)
        
        # sprawdź, że dla każdego przykładu uzyskano predykcję
        if predicted_classes[predicted_classes == -1].shape[0] != 0:
            raise RuntimeError("Niepoprawna predykcja - dla niektórych przykładów nie uzupełniono etykiety przewidywanej klasy.")
            
        return predicted_classes
    
    
    # analogiczna do predict() metoda umożliwiająca dla każdego przykładu predykcję prawdopodobieństwa
    # jego przynależności do każdej z możliwych klas
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        
        # zainicjalizuj wektor przewidywanych prawdopodobieństw
        predicted_probas = np.full((X.shape[0], 2), -1.0)
        
        # zainicjalizuj wektor indeksów wszystkich przykładów
        instances = np.arange(X.shape[0])
        
        # wywołaj rekurencyjną metodę wypełniającą wektor przewidywanych prawdopodobieństw
        self._root.predict_proba(X, instances, predicted_probas)
    
        return predicted_probas    
    
    
    # metoda mająca na celu zbudowanie drzewa decyzyjnego na podstawie podanego zbioru trenującego
    # parametry:
    # X - macierz atrybutów przykładów ze zbioru trenującego
    # y - wektor etykiet klas przykładów ze zbioru trenującego
    # contains_categorical_vars - flaga określająca, czy zbiór trenujący zawiera atrybuty nominalne
    # categorical_vars - lista flag, określających czy dany atrybut jest nominalny (True), czy numeryczny (False)
    def build_tree(self, X: pd.DataFrame, y: np.ndarray, contains_categorical_vars: bool = False, categorical_vars: list = None):
        
        if contains_categorical_vars:
            
            if categorical_vars == None:
                raise ValueError("Przy fladze contains_categorical_vars ustawionej na True należy podać, które atrybuty są nominalne.")     
            if len(X.columns) != len(categorical_vars):
                raise ValueError("Nieprawidłowa długość listy categorical_vars - dla każdego atrybutu należy określić, czy jest nominalny czy numeryczny.")
        
        else:
            
            categorical_vars = [False for i in range(len(X.columns))]

        categorical_vars_dict = dict(zip(X.columns, categorical_vars))
        instances = np.arange(X.shape[0])
        attributes = X.columns.tolist()
        
        self._build_subtree(X, y, self._root, instances, attributes, categorical_vars_dict, 0)
        self.is_structured = True
        
    
    
    # metoda rekurencyjna mająca na celu zbudowanie poddrzewa rozpoczynając w danym węźle
    # wpierw określa ona, czy kryteria stopu zostały spełnione
    # jeżeli TAK, to tworzy liść (węzeł terminalny) i wybiera dla niego klasę
    # jeżeli NIE, to tworzy węzeł i ruletkowo wybiera podział
    # istotne parametry:
    # node - rozpatrywany węzeł
    # instances - indeksy przykładów z X, które dotarły do tego węzła
    # attributes - dostępne w węźle atrybuty, na których może nastąpić podział
    # current_depth - poziom obecnego węzła w drzewie
    def _build_subtree(self, X: pd.DataFrame, y: np.ndarray, node: Node, instances: np.ndarray,
                       attributes: list, categorical_vars_dict: dict, current_depth: int):
        
        # jeżeli kryteria stopu spełnione, to tworzymy liść i kończymy rozbudowę poddrzewa
        if self._are_stop_criteria_met(X, y, instances, attributes, current_depth):
            node.make_leaf(y, instances)
            return
        
        # wyznacz wszystkie dopuszczalne do wykonania w węźle podziały
        possible_splits = self._get_all_possible_splits(X, instances, attributes, categorical_vars_dict)
        
        # jeżeli żaden podział nie jest dopuszczalny, stwórz liść i zakończ budowę poddrzewa
        if len(possible_splits) == 0:
            node.make_leaf(y, instances)
            return
        
        # wyznacz jakość każdego dopuszczalnego w węźle podziału
        splits_eval = self._evaluate_splits(X, y, instances, categorical_vars_dict, possible_splits)
    
        # wyznacz prawdopodobieństwo wyboru każdego z podziałów na podstawie jego jakości
        splits_probas = self._map_eval_to_probas(splits_eval)
        
        # wybierz ruletkowo jeden z podziałów zgodnie z wyznaczonym prawd. bycia wylosowanym
        split_idx = np.random.choice(splits_probas.shape[0], p=splits_probas)
        chosen_split = possible_splits[split_idx]
        
        # dokonaj wybranego podziału
        instances_left_split = np.array(X.iloc[instances][X[chosen_split[0]] == chosen_split[1]].index) if categorical_vars_dict[chosen_split[0]] else np.array(X.iloc[instances][X[chosen_split[0]] <= chosen_split[1]].index)
        instances_right_split = np.setdiff1d(instances, instances_left_split)
        
        # usuń atrybut z listy możliwych atrybutów do wykonania podziałów dla poddrzew
        updated_attributes_left = [attribute for attribute in attributes if attribute != chosen_split[0]]
        updated_attributes_right = updated_attributes_left.copy()
        
        # zainicjalizuj nowe obiekty reprezentujące węzły pochodne
        left_child = Node()
        right_child = Node()
        
        # uaktualnij info o wykonanym podziale w rozpatrywanym obecnie węźle
        node.make_split(chosen_split[0], categorical_vars_dict[chosen_split[0]], chosen_split[1], left_child, right_child)
        
        # rekurencyjnie zbuduj lewe i prawe poddrzewo, uaktualniając głębokość w drzewie
        self._build_subtree(X, y, left_child, instances_left_split, updated_attributes_left, categorical_vars_dict, current_depth + 1)
        self._build_subtree(X, y, right_child, instances_right_split, updated_attributes_right, categorical_vars_dict, current_depth + 1)

        
    
    # metoda sprawdzająca, czy spełnione są kryteria stopu
    def _are_stop_criteria_met(self, X: pd.DataFrame, y: np.ndarray, instances: np.ndarray,
                               attributes: list, current_depth: int) -> bool:
        
        # brak atrybutów, po których można by dokonać podziału
        if len(attributes) == 0:
            return True
        
        if current_depth > self.max_depth:
            raise RuntimeError(f"Głębokość drzewa ({current_depth}) większa niż max_depth ({self.max_depth}).")
            
        # osiągnięta została maksymalna dopuszczalna głębokość drzewa
        if current_depth == self.max_depth:
            return True

        # w węźle nie ma wystarczająco dużo przykładów, by dokonać podziału
        if instances.shape[0] < self.min_samples_split:
            return True
        
        # wystarczająca dominacja przykładów jednej klasy w węźle
        _, counts = np.unique(y[instances], return_counts=True)
        if np.max(counts / instances.shape[0]) >= self.min_domination_req_leaf:
            return True
        
        return False


    # metoda zwracająca wszystkie dopuszczalne (!) do wykonania w węźle podziały
    # podział reprezentowany jest jako tuple: (<feature_name>, <threshold>)
    def _get_all_possible_splits(self, X: pd.DataFrame, instances: np.ndarray,
                                 attributes: list, categorical_vars_dict: dict) -> list:
        
        # generujemy wszystkie ogólnie możliwe do wykonania podziały
        all_splits = [(attribute, value) for attribute in attributes for value in X.iloc[instances][attribute].unique()]
        
        # odfiltrowujemy te podziały, które spowodowałyby, że w jednym z węzłów potomnych znalazłyby się
        # przykłady w liczbie mniejszej, niż minimalna dopuszczalna liczba przykładów w liściu
        possible_splits = []
        for split in all_splits:
                
            num_instances_filling_predicate = X.iloc[instances][X[split[0]] == split[1]].shape[0] if categorical_vars_dict[split[0]] else X.iloc[instances][X[split[0]] <= split[1]].shape[0]
            num_rest = instances.shape[0] - num_instances_filling_predicate
            
            if num_instances_filling_predicate >= self.min_samples_leaf and num_rest >= self.min_samples_leaf:
                possible_splits.append(split)
            
        return possible_splits

    
    # metoda mająca na celu określenie jakości każdego z dostarczonych jej podziałów
    def _evaluate_splits(self, X: pd.DataFrame, y: np.ndarray, instances: np.ndarray, categorical_vars_dict: dict, splits: list) -> np.ndarray:
        
        splits_eval = []
        
        for split in splits:
            
            instances_pass_test = np.array(X.iloc[instances][X[split[0]] == split[1]].index) if categorical_vars_dict[split[0]] else np.array(X.iloc[instances][X[split[0]] <= split[1]].index)
            instances_fail_test = np.setdiff1d(instances, instances_pass_test)
            
            pass_test_impurity = self._evaluate_subset(y, instances_pass_test)
            fail_test_impurity = self._evaluate_subset(y, instances_fail_test)
            
            split_eval = (pass_test_impurity * instances_pass_test.shape[0] + fail_test_impurity * instances_fail_test.shape[0]) / instances.shape[0]
            splits_eval.append(split_eval)

        return np.array(splits_eval)

    
    # metoda mająca na celu wyliczenie nieczystości podzbioru po dokonaniu podziału
    # stosowana miara zależy od parametrów z konstruktora obiektu klasy
    def _evaluate_subset(self, y: np.ndarray, instances_test: np.ndarray) -> float:
        
        _, classes_counts = np.unique(y[instances_test], return_counts=True)
        classes_proba = classes_counts / instances_test.shape[0]
        
        if self.criterion == 'entropy':
            subset_eval = 0.0
            for proba in classes_proba:
                if proba == 0.0:
                    continue
                subset_eval += proba * np.log(proba)
            return -subset_eval
        elif self.criterion == 'gini':
            return 1 - np.sum(classes_proba ** 2)
        else:
            raise ValueError("Niepoprawna miara wyliczania nieczystości zbioru. Wspierane miary to: 'gini' oraz 'entropy'.")

    
    # metoda mająca na celu wyliczenie prawdopodobieństw wylosowania każdego z podziałów
    # czyni to ruletkowo, tzn. lepsze podziały (o mniejszej nieczystości zbiorów) będą miały większe szanse na bycie wybranym
    def _map_eval_to_probas(self, split_evals: np.ndarray) -> np.ndarray:
        
        # zastąp wszystkie 0.0 poprzez pomijalnie małą wartość, aby uniknąć problemów z dzieleniem przez 0
        split_evals[split_evals == 0.0] = 0.000001
        # oblicz odwrotności miar jakości podziału, tak aby mniejsze wartości zmapować na większe (lepsze)
        reversed_evals = 1 / split_evals
        # dokonaj normalizacji i uzyskaj prawdopodobieństwa
        return reversed_evals / np.sum(reversed_evals)


















