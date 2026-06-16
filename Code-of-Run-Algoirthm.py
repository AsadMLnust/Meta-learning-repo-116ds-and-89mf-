import pandas as pd
import numpy as np
import time
import os
from sklearn.preprocessing import LabelEncoder
import glob
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, brier_score_loss, matthews_corrcoef, confusion_matrix
from sklearn.preprocessing import StandardScaler, label_binarize, minmax_scale
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone
import warnings
warnings.filterwarnings('ignore')
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

class MLAlgorithmAnalysis:
    def __init__(self, use_cross_validation=True, cv_folds=5):
        """
        Initialize analysis. Adds probability-based metrics and thresholded metrics.
        """
        self.use_cross_validation = use_cross_validation
        self.cv_folds = cv_folds
        self.algorithms = self._define_algorithms()
        self.algorithm_labels = self._define_algorithm_labels()
        self.all_results = []
        self.all_fold_data = []  # Store consolidated fold data across all datasets
        self.root_folder = None
        # thresholds from the PDF
        self.thresholds = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80]

    def _define_algorithms(self):
        def create_fast_smo():
            rbf_sampler = RBFSampler(gamma=1.0, n_components=100, random_state=42)
            logistic = LogisticRegression(max_iter=1000, C=1.0, random_state=42, n_jobs=-1)
            return Pipeline([
                ('rbf_sampler', rbf_sampler),
                ('logistic', logistic)
            ])
        def create_bayesnet_approximation():
            nb1 = GaussianNB(var_smoothing=1e-9)
            nb2 = GaussianNB(var_smoothing=1e-8)
            nb3 = GaussianNB(var_smoothing=1e-10)
            return VotingClassifier([
                ('nb1', nb1), ('nb2', nb2), ('nb3', nb3)
            ], voting='soft')

        return {
            'AdaBoost_NaiveBayes': AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=42),
            'AdaBoost_KStar': AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), n_estimators=10, algorithm='SAMME', random_state=42),
            'AdaBoost_PART': AdaBoostClassifier(estimator=DecisionTreeClassifier(criterion='entropy', max_depth=3, min_samples_leaf=2, random_state=42), n_estimators=10, algorithm='SAMME', random_state=42),
            'AdaBoost_J48': AdaBoostClassifier(estimator=DecisionTreeClassifier(criterion='entropy', max_depth=None, random_state=42), n_estimators=10, algorithm='SAMME', random_state=42),
            'Bagging_NaiveBayes': BaggingClassifier(estimator=GaussianNB(), n_estimators=10, random_state=42),
            'Bagging_KStar': BaggingClassifier(estimator=KNeighborsClassifier(n_neighbors=5, weights='distance', metric='minkowski'), n_estimators=10, random_state=42),
            'Bagging_PART': BaggingClassifier(estimator=DecisionTreeClassifier(criterion='entropy', max_depth=5, min_samples_leaf=2, random_state=42), n_estimators=10, random_state=42),
            'Bagging_J48': BaggingClassifier(estimator=DecisionTreeClassifier(criterion='entropy', max_depth=None, random_state=42), n_estimators=10, random_state=42),
            'BayesNet': create_bayesnet_approximation(),
            'NaiveBayes': GaussianNB(),
            # 'SMO': SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42, probability=True),
            'SMO': create_fast_smo(),
            'KStar': KNeighborsClassifier(n_neighbors=5, weights='distance', metric='minkowski', p=2),
            'JRip': DecisionTreeClassifier(criterion='entropy', max_depth=3, min_samples_split=10, min_samples_leaf=2, max_leaf_nodes=20, random_state=42),
            'PART': DecisionTreeClassifier(criterion='entropy', max_depth=8, min_samples_leaf=2, min_samples_split=4, random_state=42),
            'J48': DecisionTreeClassifier(criterion='entropy', max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=42),
            'RandomForest': RandomForestClassifier(n_estimators=100, criterion='gini', max_features='sqrt', random_state=42),
            'RandomTree': DecisionTreeClassifier(criterion='gini', max_features='sqrt', max_depth=None, min_samples_split=2, random_state=42)
        }

    def _define_algorithm_labels(self):
        return {
            'AdaBoost_NaiveBayes': 'AdaBoostM1 W weka.classifiers.bayes.NaiveBayes',
            'AdaBoost_KStar': 'AdaBoostM1 W weka.classifiers.lazy.Kstar',
            'AdaBoost_PART': 'AdaBoostM1 W weka.classifiers.rules.PART',
            'AdaBoost_J48': 'AdaBoostM1 W weka.classifiers.trees.J48',
            'Bagging_NaiveBayes': 'Bagging W weka.classifiers.bayes.NaiveBayes',
            'Bagging_KStar': 'Bagging W weka.classifiers.lazy.Kstar',
            'Bagging_PART': 'Bagging W weka.classifiers.rules.PART',
            'Bagging_J48': 'Bagging W weka.classifiers.trees.J48',
            'BayesNet': 'weka.classifiers.bayes.BayesNet',
            'NaiveBayes': 'weka.classifiers.bayes.NaiveBayes',
            'SMO': 'weka.classifiers.functions.SMO',
            'KStar': 'weka.classifiers.lazy.KStar',
            'JRip': 'weka.classifiers.rules.JRip',
            'PART': 'weka.classifiers.rules.PART',
            'J48': 'weka.classifiers.trees.J48',
            'RandomForest': 'weka.classifiers.trees.RandomForest',
            'RandomTree': 'weka.classifiers.trees.RandomTree'
        }

    def find_dataset_files(self, root_folder):
        dataset_files = []
        search_pattern = os.path.join(root_folder, "*.csv")
        found_files = glob.glob(search_pattern)
        for file_path in found_files:
            if os.path.isfile(file_path):
                file_name = Path(file_path).stem
                dataset_files.append({
                    'path': file_path,
                    'name': file_name,
                    'folder': str(Path(file_path).parent)
                })
        return dataset_files

    def load_dataset_from_csv(self, file_path, target_column_name_override=None):
        try:
            df = pd.read_csv(file_path)
            df_columns = list(df.columns)
            if target_column_name_override and target_column_name_override in df_columns:
                target_column = target_column_name_override
                X = df.drop(columns=[target_column])
                y = df[target_column]
                y = LabelEncoder().fit_transform(y)
            else:
                target_column = df_columns[-1]
                X = df.iloc[:, :-1]
                y = df.iloc[:, -1]
            X = X.values.astype(np.float64)
            y = y.values
            print(f"Dataset: {Path(file_path).stem}")
            print(f"Target column '{target_column}' unique values: {np.unique(y)}")
            print(f"Number of unique classes: {len(np.unique(y))}")
            print(f"Target data type: {y.dtype}")
            print("-" * 50)
            dataset_info = f"Shape: {X.shape}, Classes: {len(np.unique(y))}"
            return X, y, dataset_info
        except Exception as e:
            print(f"Error loading dataset from {file_path}: {str(e)}")
            return None, None, None

    def _get_probabilities(self, clf, X_test):
        try:
            probs = clf.predict_proba(X_test)
            return np.array(probs)
        except Exception:
            try:
                dec = clf.decision_function(X_test)
                dec = np.array(dec)
                if dec.ndim == 1:
                    scaled = minmax_scale(dec)
                    return scaled
                else:
                    scaled_cols = np.apply_along_axis(minmax_scale, 0, dec)
                    row_sums = scaled_cols.sum(axis=1, keepdims=True)
                    row_sums[row_sums == 0] = 1.0
                    probs = scaled_cols / row_sums
                    return probs
            except Exception:
                return None
    def _get_positive_probs_and_labels(self, clf, probs, y_test):
        """
        Get positive-class probabilities and binary labels (0/1) safely.
        Uses clf.classes_ to align probability columns with labels.
        """
        classes = list(clf.classes_)
        # Decide which class is "positive" → assume label '1' is positive
        if 1 in classes:
            pos_idx = classes.index(1)
        else:
            pos_idx = 1  # fallback: use second column
        pos_probs = probs[:, pos_idx]
        # Convert y_test into 0/1 labels
        mapping = {classes[0]: 0, classes[1]: 1}
        y_bin = np.vectorize(mapping.get)(y_test)
        return pos_probs, y_bin

    def _compute_threshold_metrics_binary(self, y_true, pos_probs, thresholds):
        results = {}
        for t in thresholds:
            y_pred_t = (pos_probs >= t).astype(int)
            unique_labels = np.unique(y_true)
            if set(unique_labels) <= {0, 1}:
                y_true_bin = y_true.astype(int)
            else:
                mapping = {unique_labels[0]: 0, unique_labels[1]: 1}
                y_true_bin = np.vectorize(mapping.get)(y_true)
            tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_t, labels=[0,1]).ravel()

            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
            precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
            npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
            balanced_acc = ((sensitivity if not np.isnan(sensitivity) else 0) +
                        (specificity if not np.isnan(specificity) else 0)) / 2.0
            try:
                mcc_val = matthews_corrcoef(y_true_bin, y_pred_t)
            except Exception:
                mcc_val = np.nan

            # ✅ NEW: Compute Accuracy at threshold
            acc = accuracy_score(y_true_bin, y_pred_t)

            # Store all metrics including Accuracy
            results[f"Sensitivity_t_{t:.2f}".replace('.', '_')] = sensitivity
            results[f"Specificity_t_{t:.2f}".replace('.', '_')] = specificity
            results[f"Precision_t_{t:.2f}".replace('.', '_')] = precision
            results[f"NPV_t_{t:.2f}".replace('.', '_')] = npv
            results[f"BalancedAccuracy_t_{t:.2f}".replace('.', '_')] = balanced_acc
            results[f"MCC_t_{t:.2f}".replace('.', '_')] = mcc_val
            results[f"Accuracy_t_{t:.2f}".replace('.', '_')] = acc  # 👈 Added Thresholded Accuracy

        return results

    # ===============================================
    # NEW: Multiclass Threshold Metrics via OvR
    # ===============================================
    def _compute_threshold_metrics_multiclass_ovr(self, y_true, probs, thresholds):
        results = {}
        n_classes = probs.shape[1]
        classes = np.unique(y_true)

        # Initialize all metric lists including Accuracy
        for t in thresholds:
            for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC', 'Accuracy']:
                key = f"{m}_t_{t:.2f}".replace('.', '_')
                results[key] = []

        for class_idx, class_label in enumerate(classes):
            y_binary = (y_true == class_label).astype(int)
            class_probs = probs[:, class_idx]

            # Reuse binary function to get all metrics including Accuracy
            class_metrics = self._compute_threshold_metrics_binary(y_binary, class_probs, thresholds)

            for key, value in class_metrics.items():
                if key in results:
                    results[key].append(value)

        # Average across classes
        final_results = {}
        for key, values in results.items():
            valid_values = [v for v in values if not (v is None or (isinstance(v, float) and np.isnan(v)))]
            final_results[key] = np.mean(valid_values) if valid_values else np.nan

        return final_results


    def run_single_algorithm_cv(self, name, algorithm, X, y):
        """Run algorithm with cross-validation and return per-fold results including prob metrics"""
        print(f"  Running {name} with {self.cv_folds}-fold CV...")
        try:
            skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
            accuracies, runtimes = [], []
            fold_aurocs, fold_auprcs, fold_briers = [], [], []
            threshold_fold_metrics = {f"{m}_t_{t:.2f}".replace('.', '_'): []
                                    for t in self.thresholds
                                    for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC','Accuracy']}

            for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
                X_train_fold, X_test_fold = X[train_idx], X[test_idx]
                y_train_fold, y_test_fold = y[train_idx], y[test_idx]

                current_X_train, current_X_test = X_train_fold, X_test_fold
                if any(keyword in name for keyword in ['SMO', 'KStar', 'SVM']):
                    scaler = StandardScaler()
                    current_X_train = scaler.fit_transform(X_train_fold)
                    current_X_test = scaler.transform(X_test_fold)

                algorithm_copy = clone(algorithm)
                start_time = time.time()
                algorithm_copy.fit(current_X_train, y_train_fold)
                fold_runtime = time.time() - start_time
                y_pred_fold = algorithm_copy.predict(current_X_test)

                accuracies.append(accuracy_score(y_test_fold, y_pred_fold))
                runtimes.append(fold_runtime)

                probs = self._get_probabilities(algorithm_copy, current_X_test)
                unique_labels = np.unique(y_train_fold)
                is_binary = (len(unique_labels) == 2)

                if probs is not None:
                    try:
                        # --- Binary branch ---
                        if (probs.ndim == 1) or (probs.ndim == 2 and probs.shape[1] == 2 and is_binary):
                            if probs.ndim == 1:
                                pos_probs = probs
                                y_bin = y_test_fold.astype(int)
                            else:
                                pos_probs, y_bin = self._get_positive_probs_and_labels(algorithm_copy, probs, y_test_fold)

                            auroc = roc_auc_score(y_bin, pos_probs)
                            auprc = average_precision_score(y_bin, pos_probs)
                            brier = brier_score_loss(y_bin, pos_probs)

                            fold_aurocs.append(round(auroc, 6))
                            fold_auprcs.append(round(auprc, 6))
                            fold_briers.append(round(brier, 6))

                            thr_res = self._compute_threshold_metrics_binary(y_bin, pos_probs, self.thresholds)
                            for k, v in thr_res.items():
                                key = k.replace('.', '_')
                                threshold_fold_metrics[key].append(
                                    round(v, 6) if not (v is None or (isinstance(v, float) and np.isnan(v))) else np.nan)

                        # --- Multiclass branch ---
                        else:
                            n_classes = probs.shape[1]
                            classes_sorted = np.unique(y_train_fold)
                            y_test_binarized = label_binarize(y_test_fold, classes=classes_sorted)

                            if n_classes == y_test_binarized.shape[1]:
                                try:
                                    auroc = roc_auc_score(y_test_binarized, probs, average='macro', multi_class='ovr')
                                except Exception:
                                    auroc = np.nan
                                ap_per_class = []
                                for c in range(n_classes):
                                    try:
                                        ap = average_precision_score(y_test_binarized[:, c], probs[:, c])
                                    except Exception:
                                        ap = np.nan
                                    ap_per_class.append(ap)
                                auprc = np.nanmean(ap_per_class)
                                try:
                                    brier = np.mean(np.sum((probs - y_test_binarized) ** 2, axis=1))
                                except Exception:
                                    brier = np.nan

                                fold_aurocs.append(round(float(auroc), 6) if not np.isnan(auroc) else np.nan)
                                fold_auprcs.append(round(float(auprc), 6) if not np.isnan(auprc) else np.nan)
                                fold_briers.append(round(float(brier), 6) if not np.isnan(brier) else np.nan)

                                try:
                                    thr_res = self._compute_threshold_metrics_multiclass_ovr(y_test_fold, probs, self.thresholds)
                                    for k, v in thr_res.items():
                                        key = k.replace('.', '_')
                                        threshold_fold_metrics[key].append(
                                            round(v, 6) if not (v is None or (isinstance(v, float) and np.isnan(v))) else np.nan)
                                except Exception as e:
                                    print(f"Warning: Could not compute multiclass threshold metrics: {e}")
                                    for t in self.thresholds:
                                        for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                                            key = f"{m}_t_{t:.2f}".replace('.', '_')
                                            threshold_fold_metrics[key].append(np.nan)
                            else:
                                fold_aurocs.append(np.nan)
                                fold_auprcs.append(np.nan)
                                fold_briers.append(np.nan)
                                for t in self.thresholds:
                                    for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                                        key = f"{m}_t_{t:.2f}".replace('.', '_')
                                        threshold_fold_metrics[key].append(np.nan)

                    except Exception:
                        fold_aurocs.append(np.nan)
                        fold_auprcs.append(np.nan)
                        fold_briers.append(np.nan)
                        for t in self.thresholds:
                            for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                                key = f"{m}_t_{t:.2f}".replace('.', '_')
                                threshold_fold_metrics[key].append(np.nan)
                else:
                    fold_aurocs.append(np.nan)
                    fold_auprcs.append(np.nan)
                    fold_briers.append(np.nan)
                    for t in self.thresholds:
                        for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                            key = f"{m}_t_{t:.2f}".replace('.', '_')
                            threshold_fold_metrics[key].append(np.nan)

            # --- aggregate results ---
            mean_accuracy, std_accuracy = np.nanmean(accuracies), np.nanstd(accuracies)
            mean_runtime, std_runtime = np.nanmean(runtimes), np.nanstd(runtimes)

            result = {
                'Algorithm': name,
                'Algorithm_Label': self.algorithm_labels.get(name, name),
                'Accuracy': round(mean_accuracy, 6) if not np.isnan(mean_accuracy) else np.nan,
                'Accuracy_Std': round(std_accuracy, 6) if not np.isnan(std_accuracy) else np.nan,
                'Runtime_seconds': round(mean_runtime, 6) if not np.isnan(mean_runtime) else np.nan,
                'Runtime_Std': round(std_runtime, 6) if not np.isnan(std_runtime) else np.nan,
                'CV_Folds': self.cv_folds,
                'Status': 'Success',
                'Fold_Accuracies': [round(a, 6) if not (a is None or (isinstance(a, float) and np.isnan(a))) else np.nan for a in accuracies],
                'Fold_Runtimes': [round(r, 6) for r in runtimes],
                'Fold_AUROC': fold_aurocs,
                'AUROC': round(np.nanmean([v for v in fold_aurocs if not np.isnan(v)]), 6) if any([not np.isnan(v) for v in fold_aurocs]) else np.nan,
                'AUROC_Std': round(np.nanstd(fold_aurocs), 6) if len([v for v in fold_aurocs if not np.isnan(v)]) > 0 else np.nan,
                'Fold_AUPRC': fold_auprcs,
                'AUPRC': round(np.nanmean([v for v in fold_auprcs if not np.isnan(v)]), 6) if any([not np.isnan(v) for v in fold_auprcs]) else np.nan,
                'AUPRC_Std': round(np.nanstd(fold_auprcs), 6) if len([v for v in fold_auprcs if not np.isnan(v)]) > 0 else np.nan,
                'Fold_Brier': fold_briers,
                'Brier_Score': round(np.nanmean([v for v in fold_briers if not np.isnan(v)]), 6) if any([not np.isnan(v) for v in fold_briers]) else np.nan,
                'Brier_Std': round(np.nanstd(fold_briers), 6) if len([v for v in fold_briers if not np.isnan(v)]) > 0 else np.nan,
            }

            for t in self.thresholds:
                for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC','Accuracy']:
                    key = f"{m}_t_{t:.2f}".replace('.', '_')
                    vals = threshold_fold_metrics.get(key, [])
                    numeric_vals = [v for v in vals if not np.isnan(v)]
                    result[key] = round(np.nanmean(numeric_vals), 6) if len(numeric_vals) > 0 else np.nan
                    result[f"{key}_Std"] = round(np.nanstd(numeric_vals), 6) if len(numeric_vals) > 0 else np.nan
                    result[f"Fold_{key}"] = vals

            return result

        except Exception as e:
            print(f"      Error with {name}: {str(e)}")
            err_res = {
                'Algorithm': name,
                'Algorithm_Label': self.algorithm_labels.get(name, name),
                'Accuracy': 0.0, 'Accuracy_Std': 0.0,
                'Runtime_seconds': 0.0, 'Runtime_Std': 0.0,
                'CV_Folds': self.cv_folds,
                'Status': f'Error: {str(e)}',
                'Fold_Accuracies': [], 'Fold_Runtimes': []
            }
            for key_base in ['AUROC', 'AUPRC', 'Brier_Score']:
                err_res[key_base] = np.nan
                err_res[f"{key_base}_Std"] = np.nan
                err_res[f"Fold_{key_base}"] = []
            for t in self.thresholds:
                for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                    key = f"{m}_t_{t:.2f}".replace('.', '_')
                    err_res[key] = np.nan
                    err_res[f"{key}_Std"] = np.nan
                    err_res[f"Fold_{key}"] = []
            return err_res


    def run_single_algorithm_simple(self, name, algorithm, X_train, X_test, y_train, y_test):
        """Run algorithm with simple train-test split and compute metrics once"""
        print(f"  Running {name}...")
        try:
            algorithm_copy = clone(algorithm)
            current_X_train, current_X_test = X_train, X_test
            if any(keyword in name for keyword in ['SMO', 'KStar', 'SVM']):
                scaler = StandardScaler()
                current_X_train = scaler.fit_transform(X_train)
                current_X_test = scaler.transform(X_test)

            start_time = time.time()
            algorithm_copy.fit(current_X_train, y_train)
            training_time = time.time() - start_time

            y_pred = algorithm_copy.predict(current_X_test)
            accuracy = accuracy_score(y_test, y_pred)
            probs = self._get_probabilities(algorithm_copy, current_X_test)
            unique_labels = np.unique(y_train)

            result = {
                'Algorithm': name,
                'Algorithm_Label': self.algorithm_labels.get(name, name),
                'Accuracy': round(accuracy, 6),
                'Runtime_seconds': round(training_time, 6),
                'Status': 'Success',
                'Fold_Accuracies': [],
                'Fold_Runtimes': []
            }

            if probs is not None:
                is_binary = (len(unique_labels) == 2)

                # --- Binary branch ---
                if probs.ndim == 1 or (probs.ndim == 2 and probs.shape[1] == 2 and is_binary):
                    if probs.ndim == 1:
                        pos_probs = probs
                        y_bin = y_test.astype(int)
                    else:
                        pos_probs, y_bin = self._get_positive_probs_and_labels(algorithm_copy, probs, y_test)

                    try:
                        auroc = roc_auc_score(y_bin, pos_probs)
                        auprc = average_precision_score(y_bin, pos_probs)
                        brier = brier_score_loss(y_bin, pos_probs)
                    except Exception:
                        auroc, auprc, brier = np.nan, np.nan, np.nan

                    result['AUROC'] = round(auroc, 6) if not np.isnan(auroc) else np.nan
                    result['AUROC_Std'] = np.nan
                    result['Fold_AUROC'] = [round(auroc, 6)] if not np.isnan(auroc) else []
                    result['AUPRC'] = round(auprc, 6) if not np.isnan(auprc) else np.nan
                    result['AUPRC_Std'] = np.nan
                    result['Fold_AUPRC'] = [round(auprc, 6)] if not np.isnan(auprc) else []
                    result['Brier_Score'] = round(brier, 6) if not np.isnan(brier) else np.nan
                    result['Brier_Std'] = np.nan
                    result['Fold_Brier'] = [round(brier, 6)] if not np.isnan(brier) else []

                    thr_res = self._compute_threshold_metrics_binary(y_bin, pos_probs, self.thresholds)
                    for k, v in thr_res.items():
                        key = k.replace('.', '_')
                        result[key] = round(v, 6) if not (v is None or (isinstance(v, float) and np.isnan(v))) else np.nan
                        result[f"{key}_Std"] = np.nan
                        result[f"Fold_{key}"] = [round(v, 6)] if not (v is None or (isinstance(v, float) and np.isnan(v))) else []

                # --- Multiclass branch ---
                else:
                    n_classes = probs.shape[1]
                    classes_sorted = np.unique(y_train)
                    try:
                        y_test_binarized = label_binarize(y_test, classes=classes_sorted)
                    except Exception:
                        y_test_binarized = None

                    if y_test_binarized is not None and probs.shape[1] == y_test_binarized.shape[1]:
                        try:
                            auroc = roc_auc_score(y_test_binarized, probs, average='macro', multi_class='ovr')
                        except Exception:
                            auroc = np.nan

                        ap_per_class = []
                        for c in range(n_classes):
                            try:
                                ap = average_precision_score(y_test_binarized[:, c], probs[:, c])
                            except Exception:
                                ap = np.nan
                            ap_per_class.append(ap)
                        auprc = np.nanmean(ap_per_class)

                        try:
                            brier = np.mean(np.sum((probs - y_test_binarized) ** 2, axis=1))
                        except Exception:
                            brier = np.nan

                        result['AUROC'] = round(float(auroc), 6) if not np.isnan(auroc) else np.nan
                        result['AUROC_Std'] = np.nan
                        result['Fold_AUROC'] = [round(float(auroc), 6)] if not np.isnan(auroc) else []
                        result['AUPRC'] = round(float(auprc), 6) if not np.isnan(auprc) else np.nan
                        result['AUPRC_Std'] = np.nan
                        result['Fold_AUPRC'] = [round(float(auprc), 6)] if not np.isnan(auprc) else []
                        result['Brier_Score'] = round(float(brier), 6) if not np.isnan(brier) else np.nan
                        result['Brier_Std'] = np.nan
                        result['Fold_Brier'] = [round(float(brier), 6)] if not np.isnan(brier) else []

                        try:
                            thr_res = self._compute_threshold_metrics_multiclass_ovr(y_test, probs, self.thresholds)
                            for k, v in thr_res.items():
                                key = k.replace('.', '_')
                                result[key] = round(v, 6) if not (v is None or (isinstance(v, float) and np.isnan(v))) else np.nan
                                result[f"{key}_Std"] = np.nan
                                result[f"Fold_{key}"] = [round(v, 6)] if not (v is None or (isinstance(v, float) and np.isnan(v))) else []
                        except Exception as e:
                            print(f"Warning: Could not compute multiclass threshold metrics: {e}")
                            for t in self.thresholds:
                                for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                                    key = f"{m}_t_{t:.2f}".replace('.', '_')
                                    result[key] = np.nan
                                    result[f"{key}_Std"] = np.nan
                                    result[f"Fold_{key}"] = []
                    else:
                        result['AUROC'] = np.nan
                        result['AUPRC'] = np.nan
                        result['Brier_Score'] = np.nan
                        result['AUROC_Std'] = None
                        result['AUPRC_Std'] = None
                        result['Brier_Std'] = None
                        result['Fold_AUROC'] = []
                        result['Fold_AUPRC'] = []
                        result['Fold_Brier'] = []
                        for t in self.thresholds:
                            for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                                key = f"{m}_t_{t:.2f}".replace('.', '_')
                                result[key] = np.nan
                                result[f"{key}_Std"] = np.nan
                                result[f"Fold_{key}"] = []

            else:
                result['AUROC'] = np.nan
                result['AUPRC'] = np.nan
                result['Brier_Score'] = np.nan
                result['AUROC_Std'] = np.nan
                result['AUPRC_Std'] = np.nan
                result['Brier_Std'] = np.nan
                result['Fold_AUROC'] = []
                result['Fold_AUPRC'] = []
                result['Fold_Brier'] = []
                for t in self.thresholds:
                    for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                        key = f"{m}_t_{t:.2f}".replace('.', '_')
                        result[key] = np.nan
                        result[f"{key}_Std"] = np.nan
                        result[f"Fold_{key}"] = []

            return result

        except Exception as e:
            print(f"      Error with {name}: {str(e)}")
            err_res = {
                'Algorithm': name,
                'Algorithm_Label': self.algorithm_labels.get(name, name),
                'Accuracy': 0.0,
                'Runtime_seconds': 0.0,
                'Status': f'Error: {str(e)}',
                'Fold_Accuracies': [],
                'Fold_Runtimes': []
            }
            err_res['AUROC'] = np.nan
            err_res['AUPRC'] = np.nan
            err_res['Brier_Score'] = np.nan
            for t in self.thresholds:
                for m in ['Sensitivity', 'Specificity', 'Precision', 'NPV', 'BalancedAccuracy', 'MCC']:
                    key = f"{m}_t_{t:.2f}".replace('.', '_')
                    err_res[key] = np.nan
                    err_res[f"{key}_Std"] = np.nan
                    err_res[f"Fold_{key}"] = []
            return err_res


    def calculate_arr_scores(self, results_for_dataset):
        alpha_values = [0.05]
        alpha_key_map = {0.05: 'ARR_alpha_005'}

        # Also create thresholded versions
        threshold_metrics_list = ['Sensitivity', 'Specificity', 'Precision', 'NPV',
                                'BalancedAccuracy', 'MCC', 'Accuracy']

        successful_runs = [res for res in results_for_dataset if res['Status'] == 'Success']
        if not successful_runs or len(successful_runs) < 2:
            for res in results_for_dataset:
                for alpha in alpha_values:
                    alpha_key = alpha_key_map[alpha]
                    res[alpha_key] = 0.0
                    # Add zero values for thresholded ARR
                    for t in self.thresholds:
                        t_suffix = f"{t:.2f}".replace('.', '_')
                        res[f"{alpha_key}_t_{t_suffix}"] = 0.0
            return

        # Build lookup dict by Algorithm name
        algo_dict = {res['Algorithm']: res for res in successful_runs}
        algorithm_names = list(algo_dict.keys())

        for alpha in alpha_values:
            alpha_key = alpha_key_map[alpha]

            # --- First: Compute standard ARR using regular Accuracy ---
            for algo_i in algorithm_names:
                acc_i = algo_dict[algo_i].get('Accuracy', 0.0) or 0.0
                time_i = algo_dict[algo_i].get('Runtime_seconds', 0.0) or 0.0

                arr_sum = 0.0
                comparison_count = 0

                for algo_j in algorithm_names:
                    if algo_i == algo_j:
                        continue
                    acc_j = algo_dict[algo_j].get('Accuracy', 0.0) or 1e-12
                    time_j = algo_dict[algo_j].get('Runtime_seconds', 0.0) or 1e-12

                    if acc_j <= 0: acc_j = 1e-12
                    if time_j <= 0: time_j = 1e-12
                    if time_i <= 0: time_i = 1e-12

                    accuracy_ratio = acc_i / acc_j
                    time_ratio = time_i / time_j
                    denominator = 1.0 + alpha * np.log(time_ratio)
                    if abs(denominator) < 1e-12:
                        denominator = 1e-12

                    arr_pairwise = accuracy_ratio / denominator
                    arr_sum += arr_pairwise
                    comparison_count += 1

                final_arr = arr_sum / comparison_count if comparison_count > 0 else 0.0
                algo_dict[algo_i][alpha_key] = round(final_arr, 6)

            # --- Second: Compute thresholded ARR using thresholded accuracy ---
            for t in self.thresholds:
                t_suffix = f"{t:.2f}".replace('.', '_')
                thresholded_arr_key = f"{alpha_key}_t_{t_suffix}"

                for algo_i in algorithm_names:
                    # Get thresholded accuracy
                    acc_key = f"Accuracy_t_{t_suffix}"
                    acc_i = algo_dict[algo_i].get(acc_key, 0.0) or 0.0
                    time_i = algo_dict[algo_i].get('Runtime_seconds', 0.0) or 0.0

                    arr_sum = 0.0
                    comparison_count = 0

                    for algo_j in algorithm_names:
                        if algo_i == algo_j:
                            continue
                        acc_j_key = f"Accuracy_t_{t_suffix}"
                        acc_j = algo_dict[algo_j].get(acc_j_key, 0.0) or 1e-12
                        time_j = algo_dict[algo_j].get('Runtime_seconds', 0.0) or 1e-12

                        if acc_j <= 0: acc_j = 1e-12
                        if time_j <= 0: time_j = 1e-12
                        if time_i <= 0: time_i = 1e-12

                        accuracy_ratio = acc_i / acc_j
                        time_ratio = time_i / time_j
                        denominator = 1.0 + alpha * np.log(time_ratio)
                        if abs(denominator) < 1e-12:
                            denominator = 1e-12

                        arr_pairwise = accuracy_ratio / denominator
                        arr_sum += arr_pairwise
                        comparison_count += 1

                    final_arr = arr_sum / comparison_count if comparison_count > 0 else 0.0
                    algo_dict[algo_i][thresholded_arr_key] = round(final_arr, 6)

        # --- Final: Update original results list ---
        for res in results_for_dataset:
            if res['Status'] == 'Success' and res['Algorithm'] in algo_dict:
                for alpha in alpha_values:
                    alpha_key = alpha_key_map[alpha]
                    res[alpha_key] = algo_dict[res['Algorithm']].get(alpha_key, 0.0)
                    # Add all thresholded ARR values
                    for t in self.thresholds:
                        t_suffix = f"{t:.2f}".replace('.', '_')
                        thr_arr_key = f"{alpha_key}_t_{t_suffix}"
                        res[thr_arr_key] = algo_dict[res['Algorithm']].get(thr_arr_key, 0.0)
            else:
                for alpha in alpha_values:
                    alpha_key = alpha_key_map[alpha]
                    res[alpha_key] = 0.0
                    for t in self.thresholds:
                        t_suffix = f"{t:.2f}".replace('.', '_')
                        res[f"{alpha_key}_t_{t_suffix}"] = 0.0

    def run_algorithms_on_dataset(self, X, y, dataset_name, test_size=0.3):
        print(f"\n{'='*60}")
        print(f"PROCESSING DATASET: {dataset_name}")
        print(f"{'='*60}")
        print(f"Samples: {len(X)}, Features: {X.shape[1]}, Classes: {len(np.unique(y))}")
        if len(X) < 10 or len(np.unique(y)) < 2:
            print(f"Dataset {dataset_name} skipped due to size or class count.")
            return None
        results_for_dataset = []
        total_algorithms = len(self.algorithms)
        use_cv_for_this_dataset = self.use_cross_validation
        large_datasets = [
            # "Diabetes_130_US_Hospitals_for_Years_1999_2008",
            # "Drug_Reviews__Druglib_com_",
            # "Breast-cancer-prediction",
            # "Medical-Appointment"
        ]
        if dataset_name in large_datasets:
            use_cv_for_this_dataset = False
            print(f"📊 Using train-test split for large dataset: {dataset_name}")

        if use_cv_for_this_dataset:
            for idx, (name, algorithm) in enumerate(self.algorithms.items(), 1):
                print(f"  Progress: {idx}/{total_algorithms}")
                result = self.run_single_algorithm_cv(name, algorithm, X, y)
                results_for_dataset.append(result)
        else:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
            for idx, (name, algorithm) in enumerate(self.algorithms.items(), 1):
                print(f"  Progress: {idx}/{total_algorithms}")
                result = self.run_single_algorithm_simple(name, algorithm, X_train, X_test, y_train, y_test)
                results_for_dataset.append(result)

        self.calculate_arr_scores(results_for_dataset)

        if use_cv_for_this_dataset:
            for res in results_for_dataset:
                alg_name = res['Algorithm']
                fold_accs = res.get('Fold_Accuracies', [])
                for fold_idx, acc in enumerate(fold_accs):
                    fold_data_entry = {
                        'Dataset': dataset_name,
                        'Algorithm': alg_name,
                        'Fold': f"fold_{fold_idx + 1}",
                        'Accuracy': round(acc, 6) if not (acc is None or (isinstance(acc, float) and np.isnan(acc))) else np.nan
                    }
                    self.all_fold_data.append(fold_data_entry)
                if fold_accs:
                    mean_acc = np.nanmean([a for a in fold_accs if not (a is None or (isinstance(a, float) and np.isnan(a)))])
                    mean_data_entry = {
                        'Dataset': dataset_name,
                        'Algorithm': alg_name,
                        'Fold': 'Mean',
                        'Accuracy': round(mean_acc, 6) if not np.isnan(mean_acc) else np.nan
                    }
                    self.all_fold_data.append(mean_data_entry)

        for res in results_for_dataset:
            res['Dataset'] = dataset_name
            res['Dataset_Samples'] = len(X)
            res['Dataset_Features'] = X.shape[1]
            res['Dataset_Classes'] = len(np.unique(y))
            self.all_results.append(res)

        dataset_df = pd.DataFrame(results_for_dataset)
        self.display_dataset_results(dataset_df, dataset_name)
        return dataset_df

    def display_dataset_results(self, df, dataset_name):
        print(f"\nRESULTS FOR {dataset_name}:")
        print("-" * 50)
        successful_runs = df[df['Status'] == 'Success']
        failed_runs = df[df['Status'] != 'Success']
        print(f"Successful algorithms: {len(successful_runs)}/{len(df)}")
        if not successful_runs.empty:
            top_accuracy = successful_runs.nlargest(3, 'Accuracy')[['Algorithm', 'Accuracy', 'Runtime_seconds']]
            print("\nTop 3 by Accuracy:")
            print(top_accuracy.to_string(index=False))
            if 'ARR_alpha_0005' in successful_runs.columns:
                top_arr = successful_runs.nlargest(3, 'ARR_alpha_0005')[['Algorithm', 'ARR_alpha_0005', 'Accuracy', 'Runtime_seconds']]
                print("\nTop 3 by ARR Score (α=0.0005):")
                print(top_arr.to_string(index=False))
            if 'AUROC' in successful_runs.columns:
                top_auroc = successful_runs.nlargest(3, 'AUROC')[['Algorithm', 'AUROC', 'Accuracy']]
                print("\nTop 3 by AUROC:")
                print(top_auroc.to_string(index=False))
            fastest = successful_runs.nsmallest(3, 'Runtime_seconds')[['Algorithm', 'Runtime_seconds', 'Accuracy']]
            print("\nFastest 3 algorithms:")
            print(fastest.to_string(index=False))
        if not failed_runs.empty:
            print(f"\nFailed algorithms: {len(failed_runs)}")
            for _, row in failed_runs.iterrows():
                print(f"  - {row['Algorithm']}: {row['Status']}")

    def create_comprehensive_summary_files(self, root_folder):
        if not self.all_results:
            print("No results to summarize.")
            return

        # Create result directory
        result_dir = os.path.join(root_folder, "result")
        os.makedirs(result_dir, exist_ok=True)

        all_results_df = pd.DataFrame(self.all_results)
        successful_results = all_results_df[all_results_df['Status'] == 'Success']

        if successful_results.empty:
            print("No successful results to summarize.")
            return

        # -------------------------------
        # 1. Accuracy Matrix
        # -------------------------------
        accuracy_pivot = successful_results.pivot_table(index='Dataset', columns='Algorithm', values='Accuracy')
        accuracy_pivot.loc['Mean'] = accuracy_pivot.mean(numeric_only=True)
        accuracy_pivot.loc['Std'] = accuracy_pivot.std(numeric_only=True)
        accuracy_csv_path = os.path.join(result_dir, "accuracy_summary_matrix.csv")
        accuracy_pivot.to_csv(accuracy_csv_path)
        print("📊 Accuracy Matrix saved.")

        # -------------------------------
        # 2. Runtime Matrix
        # -------------------------------
        runtime_pivot = successful_results.pivot_table(index='Dataset', columns='Algorithm', values='Runtime_seconds')
        runtime_pivot.loc['Mean'] = runtime_pivot.mean(numeric_only=True)
        runtime_pivot.loc['Std'] = runtime_pivot.std(numeric_only=True)
        runtime_csv_path = os.path.join(result_dir, "runtime_summary_matrix.csv")
        runtime_pivot.to_csv(runtime_csv_path)
        print("📊 Runtime Matrix saved.")

        # -------------------------------
        # 3. ARR Matrices
        # -------------------------------
        # Dynamically find all ARR columns (excluding thresholded ones)
        arr_alpha_keys = [col for col in successful_results.columns if col.startswith('ARR_alpha_') and '_t_' not in col]
        for alpha_key in arr_alpha_keys:
            arr_pivot = successful_results.pivot_table(index='Dataset', columns='Algorithm', values=alpha_key)
            arr_pivot.loc['Mean'] = arr_pivot.mean(numeric_only=True)
            arr_pivot.loc['Std'] = arr_pivot.std(numeric_only=True)
            filename = f"{alpha_key}_summary_matrix.csv"
            arr_csv_path = os.path.join(result_dir, filename)
            arr_pivot.to_csv(arr_csv_path)
            print(f"📊 {alpha_key} Matrix saved as {filename}.")

        # -------------------------------
        # 4. Other Metric Matrices (AUROC, AUPRC, Brier)
        # -------------------------------
        metric_names = {
            'AUROC': 'auroc_summary_matrix.csv',
            'AUPRC': 'auprc_summary_matrix.csv',
            'Brier_Score': 'brier_score_summary_matrix.csv'
        }
        for metric_key, filename in metric_names.items():
            if metric_key in successful_results.columns:
                metric_pivot = successful_results.pivot_table(index='Dataset', columns='Algorithm', values=metric_key)
                if not metric_pivot.empty and len(metric_pivot.columns) > 0:
                    metric_pivot.loc['Mean'] = metric_pivot.mean(numeric_only=True)
                    metric_pivot.loc['Std'] = metric_pivot.std(numeric_only=True)
                    metric_csv_path = os.path.join(result_dir, filename)
                    metric_pivot.to_csv(metric_csv_path)
                    print(f"📊 {metric_key} Matrix saved as {filename}.")
                else:
                    print(f"⚠️ Skipping {metric_key} — no valid values found.")

        # -------------------------------
        # 5. Thresholded Metrics: Sensitivity, Specificity, ..., Accuracy
        # -------------------------------
        threshold_metrics = [
            'Sensitivity', 'Specificity', 'Precision', 'NPV',
            'BalancedAccuracy', 'MCC', 'Accuracy'
        ]

        for t in self.thresholds:
            for m in threshold_metrics:
                col_name = f"{m}_t_{t:.2f}".replace('.', '_')
                if col_name in successful_results.columns:
                    pivot = successful_results.pivot_table(index='Dataset', columns='Algorithm', values=col_name)
                    if not pivot.empty and len(pivot.columns) > 0:
                        pivot.loc['Mean'] = pivot.mean(numeric_only=True)
                        pivot.loc['Std'] = pivot.std(numeric_only=True)
                        file_suffix = str(t).replace('.', '_')
                        filename = f"{m.lower()}_t_{file_suffix}_summary_matrix.csv"
                        csv_path = os.path.join(result_dir, filename)
                        pivot.to_csv(csv_path)
                        print(f"📊 {m} @ t={t:.2f} saved as {filename}.")
                else:
                    print(f"⚠️ Skipping {m} @ t={t:.2f} — no valid values found.")

        # -------------------------------
        # 6. Thresholded ARR Scores
        # -------------------------------
        # Dynamically find all base ARR keys and generate thresholded versions
        base_arr_keys = [col for col in successful_results.columns if col.startswith('ARR_alpha_') and '_t_' not in col]
        for base_arr_key in base_arr_keys:
            for t in self.thresholds:
                t_suffix = f"{t:.2f}".replace('.', '_')
                col_name = f"{base_arr_key}_t_{t_suffix}"
                if col_name in successful_results.columns:
                    pivot = successful_results.pivot_table(index='Dataset', columns='Algorithm', values=col_name)
                    if not pivot.empty and len(pivot.columns) > 0:
                        pivot.loc['Mean'] = pivot.mean(numeric_only=True)
                        pivot.loc['Std'] = pivot.std(numeric_only=True)
                        filename = f"{base_arr_key.lower()}_t_{t_suffix}_summary_matrix.csv"
                        csv_path = os.path.join(result_dir, filename)
                        pivot.to_csv(csv_path)
                        print(f"📊 {base_arr_key} @ t={t:.2f} saved as {filename}.")
                else:
                    print(f"⚠️ Skipping {base_arr_key} @ t={t:.2f} — no valid values found.")

        # -------------------------------
        # 7. Consolidated Fold Accuracies
        # -------------------------------
        self.create_consolidated_fold_csv(root_folder)

    def create_consolidated_fold_csv(self, root_folder):
        if not self.all_fold_data:
            print("No fold data to consolidate.")
            return
        fold_df = pd.DataFrame(self.all_fold_data)
        if fold_df.empty:
            print("No fold data available for consolidation.")
            return
        fold_df['Dataset_Fold'] = fold_df['Dataset'] + '_' + fold_df['Fold']
        consolidated_pivot = fold_df.pivot_table(
            index='Dataset_Fold',
            columns='Algorithm',
            values='Accuracy',
            aggfunc='first'
        )
        result_dir = os.path.join(root_folder, "result")
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
        consolidated_csv_path = os.path.join(result_dir, "consolidated_fold_accuracies.csv")
        consolidated_pivot.to_csv(consolidated_csv_path, index=True)
        print(f"📄 Consolidated fold accuracies saved: {consolidated_csv_path}")

    def create_excel_summary(self, root_folder):
        if not self.all_results:
            return
        try:
            excel_path = os.path.join(root_folder, "comprehensive_ml_analysis_summary.xlsx")
            all_results_df = pd.DataFrame(self.all_results)
            successful_results = all_results_df[all_results_df['Status'] == 'Success']
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                all_results_df.to_excel(writer, sheet_name='Complete_Results', index=False)
                if not successful_results.empty:
                    successful_results.to_excel(writer, sheet_name='Successful_Results', index=False)
                    successful_results.pivot_table(index='Dataset', columns='Algorithm', values='Accuracy').to_excel(writer, sheet_name='Accuracy_Matrix')
                    successful_results.pivot_table(index='Dataset', columns='Algorithm', values='Runtime_seconds').to_excel(writer, sheet_name='Runtime_Matrix')
                    # Dynamically add ARR matrices
                    arr_columns = [col for col in successful_results.columns if col.startswith('ARR_alpha_') and '_t_' not in col]
                    for arr_col in arr_columns:
                        sheet_name = f'{arr_col}_Matrix'
                        successful_results.pivot_table(index='Dataset', columns='Algorithm', values=arr_col).to_excel(writer, sheet_name=sheet_name)
            print(f"📊 Excel summary saved: {excel_path}")
        except Exception as e:
            print(f"Could not create Excel file: {e}")

    def process_all_datasets(self, root_folder):
        self.root_folder = root_folder
        print(f"Searching for CSV files in: {root_folder}")
        dataset_files = self.find_dataset_files(root_folder)
        if not dataset_files:
            print("No CSV files found!")
            return
        print(f"Found {len(dataset_files)} CSV datasets:")
        for dataset in dataset_files:
            print(f"  - {dataset['name']} ({dataset['path']})")

        skip_datasets = ["891_CDC_Diabetes_Health_Indicators", "760_Multivariate_Gait_Data"]
        successful_datasets = 0
        failed_datasets = 0
        for dataset_info in dataset_files:
            if dataset_info['name'] in skip_datasets:
                print(f"Skipping dataset: {dataset_info['name']}")
                failed_datasets += 1
                continue
            X, y, info = self.load_dataset_from_csv(dataset_info['path'])
            if X is not None and y is not None:
                result_df = self.run_algorithms_on_dataset(X, y, dataset_info['name'])
                if result_df is not None and not result_df[result_df['Status'] == 'Success'].empty:
                    successful_datasets += 1
                else:
                    failed_datasets += 1
            else:
                failed_datasets += 1
        self.generate_comprehensive_summary_report(successful_datasets, failed_datasets, len(dataset_files))
        self.create_comprehensive_summary_files(root_folder)

    def generate_comprehensive_summary_report(self, successful_datasets, failed_datasets, total_datasets):
        print(f"\n{'='*80}")
        print("COMPREHENSIVE FINAL ANALYSIS REPORT")
        print(f"{'='*80}")
        print(f"✅ Total datasets found: {total_datasets}")
        print(f"✅ Successfully processed: {successful_datasets}")
        print(f"❌ Failed/Skipped: {failed_datasets}")
        print(f"📈 Success rate: {(successful_datasets / total_datasets) * 100:.1f}%")
        if not self.all_results:
            return
        all_results_df = pd.DataFrame(self.all_results)
        successful_results = all_results_df[all_results_df['Status'] == 'Success']
        print(f"\n📊 Total algorithm runs: {len(all_results_df)}")
        print(f"✅ Successful runs: {len(successful_results)}")
        print(f"❌ Failure rate: {((len(all_results_df) - len(successful_results)) / len(all_results_df)) * 100:.1f}%")
        if not successful_results.empty:
            top_algos = successful_results.groupby(['Algorithm', 'Algorithm_Label'])['Accuracy'].mean().sort_values(ascending=False).head(5)
            print(f"\n🏆 Top 5 Algorithms by Accuracy:\n{top_algos}")
        print(f"\n📊 Files generated: accuracy_summary_matrix.csv, runtime_summary_matrix.csv, ARR_alpha_0005_summary_matrix.csv, consolidated_fold_accuracies.csv, and per-metric files (AUROC/AUPRC/Brier and thresholded metrics).")


def main():
    analyzer = MLAlgorithmAnalysis(use_cross_validation=True, cv_folds=5)
    root_folder = r"preprocessing-of-Dataset"
    print(f"Using root folder: {os.path.abspath(root_folder)}")
    analyzer.process_all_datasets(root_folder)


if __name__ == "__main__":
    main()