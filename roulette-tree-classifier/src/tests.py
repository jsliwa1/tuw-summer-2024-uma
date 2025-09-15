import unittest
import pandas as pd
import numpy as np
import warnings
from roulette_tree import RouletteTree, Node


class NodeTest(unittest.TestCase):
    
    def setUp(self):
        self.df = pd.read_csv("data/RIONA.csv", sep=";")
        self.X = self.df[["Age", "Weight", "BloodGroup"]]
        self.y = np.array(self.df["class"])
        self.categorical_vars = [False, False, True]
        
        
    def prepareSimpleTree(self):
        root = Node()
        left_child = Node()
        right_child = Node()
        
        root.is_terminal_node = False
        root.feature_name = "Weight"
        root.is_nominal_feature = False
        root.threshold = 70
        root.left_child = left_child
        root.right_child = right_child
        
        left_child.is_terminal_node = True
        left_child.pred_class = 0
        left_child.class_counts = {0: 4, 1: 1}
        
        right_child.is_terminal_node = True
        right_child.pred_class = 1
        right_child.class_counts = {0: 0, 1: 2}
        
        return (root, left_child, right_child)
    
    
    def prepareSimpleNominalTree(self):
        root = Node()
        left_child = Node()
        right_child = Node()
        
        root.is_terminal_node = False
        root.feature_name = "BloodGroup"
        root.is_nominal_feature = True
        root.threshold = 3
        root.left_child = left_child
        root.right_child = right_child
        
        left_child.is_terminal_node = True
        left_child.pred_class = 0
        left_child.class_counts = {0: 2, 1: 1}
        
        right_child.is_terminal_node = True
        right_child.pred_class = 0
        right_child.class_counts = {0: 2, 1: 2}
        
        return (root, left_child, right_child)
    
    
    def test_visualization(self):
        root, _, _ = self.prepareSimpleTree()
        
        root_str_rep = root.visualize_node(0)
        self.assertEqual(root_str_rep, "Node - feature: Weight, is_nominal: False, threshold: 70\n    L: Leaf - predicted class: 0, class counts: [4, 1]\n    R: Leaf - predicted class: 1, class counts: [0, 2]\n")
       
        
    def test_make_leaf_both_classes_present(self):
        node = Node()
        instances = np.array([1, 2, 3])
        node.make_leaf(self.y, instances)
        
        self.assertEqual(node.is_terminal_node, True)
        self.assertEqual(node.class_counts, {0: 2, 1: 1})
        self.assertEqual(node.pred_class, 0)
        
    
    def test_make_leaf_one_class_absent(self):
        node = Node()
        instances = np.array([2, 3, 6])
        node.make_leaf(self.y, instances)
        
        self.assertEqual(node.is_terminal_node, True)
        self.assertEqual(node.class_counts, {0: 3, 1: 0})
        self.assertEqual(node.pred_class, 0)
       

    def test_make_split_numerical(self):
        node = Node()
        left_child = Node()
        right_child = Node()
        node.make_split("Age", False, 35, left_child, right_child)
        
        self.assertEqual(node.is_terminal_node, False)
        self.assertEqual(node.is_nominal_feature, False)
        self.assertEqual(node.threshold, 35.0)
        self.assertEqual(node.left_child, left_child)
        self.assertEqual(node.right_child, right_child)
        
    
    def test_make_split_nominal(self):
        node = Node()
        left_child = Node()
        right_child = Node()
        node.make_split("BloodGroup", True, 1.0, left_child, right_child)
        
        self.assertEqual(node.is_terminal_node, False)
        self.assertEqual(node.is_nominal_feature, True)
        self.assertEqual(node.threshold, 1)
        self.assertEqual(node.left_child, left_child)
        self.assertEqual(node.right_child, right_child)
        
    
    def test_predict(self):
        root, _, _ = self.prepareSimpleTree()
        instances = np.arange(self.X.shape[0])
        predictions = np.full(self.X.shape[0], -1)
        root.predict(self.X, instances, predictions)
    
        self.assertEqual(np.sum(np.equal(predictions, np.array([1, 0, 0, 0, 1, 0, 0]))), predictions.shape[0])
    
    
    def test_predict_nominal(self):
        root, _, _ = self.prepareSimpleNominalTree()
        instances = np.arange(self.X.shape[0])
        predictions = np.full(self.X.shape[0], -1)
        root.predict(self.X, instances, predictions)
    
        self.assertEqual(np.sum(np.equal(predictions, np.zeros(7))), predictions.shape[0])
    
    
    def test_predict_proba(self):
        root, _, _ = self.prepareSimpleTree()
        instances = np.array([0, 2, 5])
        predicted_probas = np.full((self.X.shape[0], 2), -1.0)
        root.predict_proba(self.X, instances, predicted_probas)
        
        self.assertEqual(np.sum(np.equal(predicted_probas, np.array([
            [0.0, 1.0], [-1.0, -1.0], [0.8, 0.2], [-1.0, -1.0], [-1.0, -1.0], [0.8, 0.2], [-1.0, -1.0]
            ]))), 7 * 2)
    
    
    def test_predict_proba_nominal(self):
        root, _, _ = self.prepareSimpleNominalTree()
        instances = np.array([0, 2, 5])
        predicted_probas = np.full((self.X.shape[0], 2), -1.0)
        root.predict_proba(self.X, instances, predicted_probas)
        
        self.assertEqual(np.sum(np.equal(predicted_probas, np.array([
            [0.5, 0.5], [-1.0, -1.0], [0.6667, 0.3333], [-1.0, -1.0], [-1.0, -1.0], [0.5, 0.5], [-1.0, -1.0]
            ]))), 7 * 2)



class RouletteTreeTest(unittest.TestCase):
    
    def setUp(self):
        self.df = pd.read_csv("data/RIONA.csv", sep=";")
        self.X = self.df[["Age", "Weight", "BloodGroup"]]
        self.y = np.array(self.df["class"])
        self.categorical_vars = [False, False, True]
    
    
    def test_are_stop_criteria_met_no_attributes(self):
        rt = RouletteTree('entropy', 5, 2, 1, 1.0, 42)
        stop_flag = rt._are_stop_criteria_met(self.X, self.y, np.array([0, 2, 5]), [], 4)
        self.assertEqual(stop_flag, True)


    def test_are_stop_criteria_met_max_depth_reached(self):
        rt = RouletteTree('entropy', 5, 2, 1, 1.0, 42)
        stop_flag = rt._are_stop_criteria_met(self.X, self.y, np.array([0, 2, 5]), ["Age", "Weight"], 5)
        self.assertEqual(stop_flag, True)


    def test_are_stop_criteria_met_too_few_instances(self):
        rt = RouletteTree('entropy', 5, 4, 1, 1.0, 42)
        stop_flag = rt._are_stop_criteria_met(self.X, self.y, np.array([0, 2, 5]), ["Age", "Weight"], 4)
        self.assertEqual(stop_flag, True)


    def test_are_stop_criteria_met_required_domination(self):
        rt = RouletteTree('entropy', 5, 2, 1, 0.6, 42)
        stop_flag = rt._are_stop_criteria_met(self.X, self.y, np.array([0, 2, 5]), ["Age", "Weight"], 4)
        self.assertEqual(stop_flag, True)


    def test_are_stop_criteria_met_no_criterion_filled(self):
        rt = RouletteTree('entropy', 5, 2, 1, 1.0, 42)
        stop_flag = rt._are_stop_criteria_met(self.X, self.y, np.array([0, 2, 5]), ["Age", "Weight"], 4)
        self.assertEqual(stop_flag, False)


    def test_get_all_possible_splits(self):
        rt = RouletteTree('entropy', 5, 2, 1, 1.0, 42)
        instances = np.arange(7)
        attributes = ["Age", "Weight", "BloodGroup"]
        categorical_vars_dict = {"Age": False, "Weight": False, "BloodGroup": True}
        possible_splits = rt._get_all_possible_splits(self.X, instances, attributes, categorical_vars_dict)
        expected_splits = [
            ("Age", 35), ("Age", 40), ("Weight", 65), ("Weight", 68), ("Weight", 70), ("Weight", 75), 
            ("BloodGroup", 1), ("BloodGroup", 3), ("BloodGroup", 2), ("BloodGroup", 0)
            ]
        self.assertEqual(possible_splits, expected_splits)
    
    
    def test_get_all_possible_splits_no_attributes(self):
        rt = RouletteTree('entropy', 5, 2, 1, 1.0, 42)
        instances = np.arange(7)
        attributes = []
        categorical_vars_dict = {"Age": False, "Weight": False, "BloodGroup": True}
        possible_splits = rt._get_all_possible_splits(self.X, instances, attributes, categorical_vars_dict)
        expected_splits = []
        self.assertEqual(possible_splits, expected_splits)
        
        
    def test_get_all_possible_splits_min_2_inst_leaf(self):
        rt = RouletteTree('entropy', 5, 2, 2, 1.0, 42)
        instances = np.arange(7)
        attributes = ["Age", "Weight", "BloodGroup"]
        categorical_vars_dict = {"Age": False, "Weight": False, "BloodGroup": True}
        possible_splits = rt._get_all_possible_splits(self.X, instances, attributes, categorical_vars_dict)
        expected_splits = [
            ("Age", 35), ("Age", 40), ("Weight", 68), ("Weight", 70), ("BloodGroup", 3), ("BloodGroup", 2)
            ]
        self.assertEqual(possible_splits, expected_splits)
    
    
    def test_get_all_possible_splits_min_3_inst_leaf(self):
        rt = RouletteTree('entropy', 5, 2, 3, 1.0, 42)
        instances = np.arange(7)
        attributes = ["Age", "Weight", "BloodGroup"]
        categorical_vars_dict = {"Age": False, "Weight": False, "BloodGroup": True}
        possible_splits = rt._get_all_possible_splits(self.X, instances, attributes, categorical_vars_dict)
        expected_splits = [
            ("Age", 40), ("BloodGroup", 3)
            ]
        self.assertEqual(possible_splits, expected_splits)


    def test_evaluate_subset_gini_blood_group_3(self):
        rt = RouletteTree('gini', 5, 2, 1, 1.0, 42)
        instances_left = np.array([1, 2, 3])
        instances_right = np.array([0, 4, 5, 6])
        
        left_eval = rt._evaluate_subset(self.y, instances_left)
        right_eval = rt._evaluate_subset(self.y, instances_right)
        
        self.assertEqual(left_eval, 4 / 9)
        self.assertEqual(right_eval, 0.5)


    def test_evaluate_subset_entropy_weight_70(self):
        rt = RouletteTree('entropy', 5, 2, 1, 1.0, 42)
        instances_left = np.array([0, 4])
        instances_right = np.array([1, 2, 3, 5, 6])
        
        left_eval = rt._evaluate_subset(self.y, instances_left)
        right_eval = rt._evaluate_subset(self.y, instances_right)
        
        self.assertEqual(left_eval, 0.0)
        self.assertEqual(right_eval, -0.2 * np.log(0.2) - 0.8 * np.log(0.8))
        
        
    def test_evaluate_splits_gini(self):
        rt = RouletteTree('gini', 5, 2, 1, 1.0, 42)
        instances = np.array([0, 1, 2, 3, 4, 5])
        categorical_vars_dict = {self.X.columns[i]: self.categorical_vars[i] for i in range(3)}
        splits = [("BloodGroup", 3), ("Weight", 70), ("Age", 35)]
        splits_eval = rt._evaluate_splits(self.X, self.y, instances, categorical_vars_dict, splits)
        expected_eval = [
            1 - (1/3) ** 2 - (2/3) ** 2,             # 0.4444444444444444
            (2/3) * (1 - (1/4) ** 2 - (3/4) ** 2),   # 0.25
            1 - (1/2) ** 2 - (1/2) ** 2              # 0.5
            ]
        
        self.assertListEqual(splits_eval.tolist(), expected_eval)
        
    
    def test_map_eval_to_probas(self):
        rt = RouletteTree('gini', 5, 2, 1, 1.0, 42)
        split_evals = np.array([0.4, 0.2, 0.5, 0.1])
        probas = rt._map_eval_to_probas(split_evals)
        expected_probas = [2.5 / 19.5, 5 / 19.5, 2 / 19.5, 10 / 19.5]
    
        self.assertListEqual(probas.tolist(), expected_probas)
    
    
    def test_map_eval_to_probas_with_zero(self):
        rt = RouletteTree('gini', 5, 2, 1, 1.0, 42)
        split_evals = np.array([0.4, 0.2, 0.5, 0.0])
        probas = rt._map_eval_to_probas(split_evals)
        expected_probas = [2.5 / 1000009.5, 5 / 1000009.5, 2 / 1000009.5, 1000000 / 1000009.5]
    
        self.assertListEqual(probas.tolist(), expected_probas)


    def test_build_predict(self):
        rt = RouletteTree('entropy', 5, 2, 1, 1.0, 42)
        rt.build_tree(self.X, self.y, True, self.categorical_vars)
        
        X_test = pd.DataFrame({"Age": [35, 40, 30, 50], "Weight": [75, 65, 60, 60], "BloodGroup": [3, 1, 2, 0]})
        predicted_classes = rt.predict(X_test)
        expected_classes = [1, 0, 0, 0]
        
        self.assertListEqual(predicted_classes.tolist(), expected_classes)
        
    
    def test_build_predict_proba(self):
        rt = RouletteTree('entropy', 5, 2, 1, 1.0, 42)
        rt.build_tree(self.X, self.y, True, self.categorical_vars)
        
        X_test = pd.DataFrame({"Age": [35, 40, 30, 50], "Weight": [75, 65, 60, 60], "BloodGroup": [3, 1, 2, 0]})
        predicted_probas = rt.predict_proba(X_test)
        expected_probas = [[0.0, 1.0], [0.6667, 0.3333], [1.0, 0.0], [1.0, 0.0]]
        
        self.assertListEqual(predicted_probas.tolist(), expected_probas)
        
        
    def test_build_tree_root_leaf(self):
        rt = RouletteTree('entropy', 5, 8, 1, 1.0, 42)
        rt.build_tree(self.X, self.y, True, self.categorical_vars)
        
        self.assertEqual(rt._root.is_terminal_node, True)
        self.assertEqual(rt._root.pred_class, 0)
        self.assertListEqual([item for item in rt._root.class_counts.items()], [(0, 4), (1, 3)])
    
        
    def test_build_tree_max_depth_1(self):
        rt = RouletteTree('entropy', 1, 2, 1, 1.0, 42)
        rt.build_tree(self.X, self.y, True, self.categorical_vars)
        
        self.assertEqual(rt._root.is_terminal_node, False)
        self.assertEqual(rt._root.right_child.is_terminal_node, True)
        self.assertEqual(rt._root.left_child.is_terminal_node, True)


if __name__ == '__main__':
    warnings.filterwarnings("ignore", category=UserWarning)
    unittest.main()
