import os
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
import networkx as nx
import time
import warnings
warnings.filterwarnings('ignore')

class MetaFeatureExtractor:
    def __init__(self):
        self.meta_features = {}

    def extract_all_features(self, X, y):
        """Extract all meta-features from dataset"""
        self.meta_features = {}

        # Convert categorical variables to numeric if needed
        X_processed = self._preprocess_data(X)
        y_processed = self._encode_labels(y)

        # Extract all feature groups
        self._extract_overlapping_features(X_processed, y_processed)
        self._extract_neighborhood_features(X_processed, y_processed)
        self._extract_linearity_features(X_processed, y_processed)
        self._extract_dimensionality_features(X_processed, y_processed)
        self._extract_balance_features(y_processed)
        self._extract_network_features(X_processed, y_processed)
        self._extract_simple_features(X, y, X_processed, y_processed)
        self._extract_statistical_features(X_processed)
        self._extract_inftheo_features(X_processed, y_processed)
        self._extract_modelbased_features(X_processed, y_processed)
        self._extract_landmarking_features(X_processed, y_processed)
        self._extract_time_features(X_processed, y_processed)

        return self.meta_features

    def _preprocess_data(self, X):
        """Convert categorical data to numeric"""
        X_processed = X.copy()
        le = LabelEncoder()

        for col in X_processed.columns:
            if X_processed[col].dtype == 'object':
                X_processed[col] = le.fit_transform(X_processed[col].astype(str))

        return X_processed.astype(float)

    def _encode_labels(self, y):
        """Encode target labels"""
        if y.dtype == 'object':
            le = LabelEncoder()
            return le.fit_transform(y)
        return y

    def _extract_overlapping_features(self, X, y):
        """Extract overlapping features F1, F1v, F2, F3, F4"""
        try:
            classes = np.unique(y)
            n_classes = len(classes)
            n_features = X.shape[1]

            if n_classes < 2:
                self.meta_features.update({
                    'overlapping.F1': 0, 'overlapping.F1v': 0, 'overlapping.F2': 0,
                    'overlapping.F3': 0, 'overlapping.F4': 0
                })
                return

            # F1: Maximum Fisher's discriminant ratio
            f1_scores = []
            for i in range(n_features):
                feature_vals = X.iloc[:, i]
                class_means = [feature_vals[y == c].mean() for c in classes]
                class_vars = [feature_vals[y == c].var() for c in classes]

                if len(class_means) >= 2 and all(v > 0 for v in class_vars):
                    fisher_ratio = np.var(class_means) / np.mean(class_vars)
                    f1_scores.append(fisher_ratio)

            self.meta_features['overlapping.F1'] = max(f1_scores) if f1_scores else 0

            # F1v: Directional-vector maximum Fisher's discriminant ratio
            self.meta_features['overlapping.F1v'] = np.mean(f1_scores) if f1_scores else 0

            # F2: Volume of overlapping region
            overlap_volume = 0
            for c1 in classes:
                for c2 in classes:
                    if c1 < c2:
                        mask1, mask2 = y == c1, y == c2
                        if np.sum(mask1) > 0 and np.sum(mask2) > 0:
                            overlap = 0
                            for i in range(n_features):
                                min1, max1 = X.iloc[mask1, i].min(), X.iloc[mask1, i].max()
                                min2, max2 = X.iloc[mask2, i].min(), X.iloc[mask2, i].max()
                                overlap += max(0, min(max1, max2) - max(min1, min2))
                            overlap_volume += overlap / n_features

            self.meta_features['overlapping.F2'] = overlap_volume / (n_classes * (n_classes - 1) / 2)

            # F3: Maximum individual feature efficiency
            f3_scores = []
            for i in range(n_features):
                feature_vals = X.iloc[:, i]
                correct = 0
                total = 0
                for c in classes:
                    class_data = feature_vals[y == c]
                    if len(class_data) > 0:
                        threshold = class_data.median()
                        correct += np.sum((feature_vals >= threshold) == (y == c))
                        total += len(feature_vals)
                if total > 0:
                    f3_scores.append(correct / total)

            self.meta_features['overlapping.F3'] = max(f3_scores) if f3_scores else 0

            # F4: Collective feature efficiency
            self.meta_features['overlapping.F4'] = np.mean(f3_scores) if f3_scores else 0

        except Exception as e:
            self.meta_features.update({
                'overlapping.F1': 0, 'overlapping.F1v': 0, 'overlapping.F2': 0,
                'overlapping.F3': 0, 'overlapping.F4': 0
            })

    def _extract_neighborhood_features(self, X, y):
        """Extract neighborhood features N1, N2, N3, N4, T1, LSC"""
        try:
            from sklearn.neighbors import NearestNeighbors

            # N1: Fraction of borderline points
            nn = NearestNeighbors(n_neighbors=2)
            nn.fit(X)
            _, indices = nn.kneighbors(X)

            borderline = 0
            for i, neighbors in enumerate(indices):
                if len(neighbors) > 1 and y[i] != y[neighbors[1]]:
                    borderline += 1

            self.meta_features['neighborhood.N1'] = borderline / len(X)

            # N2: Ratio of intra/extra class nearest neighbor distance
            intra_dist, extra_dist = [], []
            for i, neighbors in enumerate(indices):
                if len(neighbors) > 1:
                    dist = np.linalg.norm(X.iloc[i] - X.iloc[neighbors[1]])
                    if y[i] == y[neighbors[1]]:
                        intra_dist.append(dist)
                    else:
                        extra_dist.append(dist)

            intra_mean = np.mean(intra_dist) if intra_dist else 1
            extra_mean = np.mean(extra_dist) if extra_dist else 1
            self.meta_features['neighborhood.N2'] = intra_mean / extra_mean if extra_mean > 0 else 1

            # N3: Error rate of nearest neighbor classifier
            if len(X) > 1:
                knn = KNeighborsClassifier(n_neighbors=1)
                scores = cross_val_score(knn, X, y, cv=min(5, len(np.unique(y))))
                self.meta_features['neighborhood.N3'] = 1 - np.mean(scores)
            else:
                self.meta_features['neighborhood.N3'] = 0.5

            # N4: Non-linearity of nearest neighbor classifier
            if len(X) > 2:
                knn_linear = KNeighborsClassifier(n_neighbors=1)
                knn_scores = cross_val_score(knn_linear, X, y, cv=min(3, len(np.unique(y))))

                from sklearn.linear_model import LogisticRegression
                lr = LogisticRegression(max_iter=1000)
                lr_scores = cross_val_score(lr, X, y, cv=min(3, len(np.unique(y))))

                self.meta_features['neighborhood.N4'] = max(0, np.mean(lr_scores) - np.mean(knn_scores))
            else:
                self.meta_features['neighborhood.N4'] = 0

            # T1: Fraction of hyperspheres covering data
            self.meta_features['neighborhood.T1'] = min(1.0, len(np.unique(y)) / len(X))

            # LSC: Local set average cardinality
            self.meta_features['neighborhood.LSC'] = np.mean([np.sum(y == c) for c in np.unique(y)])

        except Exception as e:
            self.meta_features.update({
                'neighborhood.N1': 0, 'neighborhood.N2': 1, 'neighborhood.N3': 0.5,
                'neighborhood.N4': 0, 'neighborhood.T1': 0, 'neighborhood.LSC': 0
            })

    def _extract_linearity_features(self, X, y):
        """Extract linearity features L1, L2, L3"""
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.svm import SVC

            # L1: Sum of the error distance by linear programming
            lr = LogisticRegression(max_iter=1000)
            scores = cross_val_score(lr, X, y, cv=min(5, len(np.unique(y))))
            self.meta_features['linearity.class.L1'] = 1 - np.mean(scores)

            # L2: Error rate of linear classifier
            self.meta_features['linearity.class.L2'] = 1 - np.mean(scores)

            # L3: Non-linearity of linear classifier
            try:
                svm = SVC(kernel='rbf', probability=True)
                svm_scores = cross_val_score(svm, X, y, cv=min(3, len(np.unique(y))))
                self.meta_features['linearity.class.L3'] = max(0, np.mean(svm_scores) - np.mean(scores))
            except:
                self.meta_features['linearity.class.L3'] = 0

        except Exception as e:
            self.meta_features.update({
                'linearity.class.L1': 0.5, 'linearity.class.L2': 0.5, 'linearity.class.L3': 0
            })

    def _extract_dimensionality_features(self, X, y):
        """Extract dimensionality features T2, T3, T4"""
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        self.meta_features['dimensionality.T2'] = n_features / n_samples
        self.meta_features['dimensionality.T3'] = n_classes / n_features if n_features > 0 else 0
        self.meta_features['dimensionality.T4'] = n_classes / n_samples

    def _extract_balance_features(self, y):
        """Extract balance features C1, C2"""
        class_counts = pd.Series(y).value_counts()

        # C1: Entropy of class proportions
        proportions = class_counts / len(y)
        self.meta_features['balance.C1'] = entropy(proportions)

        # C2: Imbalance ratio
        max_class = class_counts.max()
        min_class = class_counts.min()
        self.meta_features['balance.C2'] = min_class / max_class if max_class > 0 else 0

    def _extract_network_features(self, X, y):
        """Extract network features Density, ClsCoef, Hubs"""
        try:
            # Create a simple network based on nearest neighbors
            from sklearn.neighbors import NearestNeighbors

            nn = NearestNeighbors(n_neighbors=min(5, len(X)))
            nn.fit(X)
            distances, indices = nn.kneighbors(X)

            # Create graph
            G = nx.Graph()
            for i in range(len(X)):
                for j in indices[i][1:]:  # Skip self
                    if distances[i][np.where(indices[i] == j)[0][0]] < np.median(distances):
                        G.add_edge(i, j)

            # Network density
            n_nodes = len(G.nodes())
            n_edges = len(G.edges())
            max_edges = n_nodes * (n_nodes - 1) / 2
            self.meta_features['network.Density'] = n_edges / max_edges if max_edges > 0 else 0

            # Clustering coefficient
            self.meta_features['network.ClsCoef'] = nx.average_clustering(G) if n_nodes > 0 else 0

            # Hub score
            if n_nodes > 0:
                degrees = [G.degree(n) for n in G.nodes()]
                self.meta_features['network.Hubs'] = max(degrees) / n_nodes if degrees else 0
            else:
                self.meta_features['network.Hubs'] = 0

        except Exception as e:
            self.meta_features.update({
                'network.Density': 0, 'network.ClsCoef': 0, 'network.Hubs': 0
            })

    def _extract_simple_features(self, X, y, X_processed, y_processed):
        """Extract simple meta-features"""
        n_samples, n_features = X.shape

        self.meta_features['simple.classes'] = len(np.unique(y))
        self.meta_features['simple.attributes'] = n_features

        # Count numeric and nominal attributes
        numeric_count = sum(1 for col in X.columns if pd.api.types.is_numeric_dtype(X[col]))
        nominal_count = n_features - numeric_count

        self.meta_features['simple.numeric'] = numeric_count
        self.meta_features['simple.nominal'] = nominal_count
        self.meta_features['simple.samples'] = n_samples
        self.meta_features['simple.dimensionality'] = n_features / n_samples if n_samples > 0 else 0
        self.meta_features['simple.numeric_rate'] = numeric_count / n_features if n_features > 0 else 0
        self.meta_features['simple.nominal_rate'] = nominal_count / n_features if n_features > 0 else 0

        # Symbol-based features
        if nominal_count > 0:
            symbol_counts = []
            for col in X.columns:
                if not pd.api.types.is_numeric_dtype(X[col]):
                    symbol_counts.append(X[col].nunique())

            if symbol_counts:
                self.meta_features['simple.symbols_min'] = min(symbol_counts)
                self.meta_features['simple.symbols_max'] = max(symbol_counts)
                self.meta_features['simple.symbols_mean'] = np.mean(symbol_counts)
                self.meta_features['simple.symbols_sd'] = np.std(symbol_counts)
                self.meta_features['simple.symbols_sum'] = sum(symbol_counts)
            else:
                self.meta_features.update({
                    'simple.symbols_min': 0, 'simple.symbols_max': 0, 'simple.symbols_mean': 0,
                    'simple.symbols_sd': 0, 'simple.symbols_sum': 0
                })
        else:
            self.meta_features.update({
                'simple.symbols_min': 0, 'simple.symbols_max': 0, 'simple.symbols_mean': 0,
                'simple.symbols_sd': 0, 'simple.symbols_sum': 0
            })

        # Class probability features
        class_probs = pd.Series(y).value_counts(normalize=True)
        self.meta_features['simple.class_prob_min'] = class_probs.min()
        self.meta_features['simple.class_prob_max'] = class_probs.max()
        self.meta_features['simple.class_prob_mean'] = class_probs.mean()
        self.meta_features['simple.class_prob_sd'] = class_probs.std()

    def _extract_statistical_features(self, X):
        """Extract statistical meta-features"""
        try:
            # Calculate skewness and kurtosis for each feature
            skewness_vals = []
            kurtosis_vals = []

            for col in X.columns:
                col_data = X[col].dropna()
                if len(col_data) > 1:
                    skewness_vals.append(abs(stats.skew(col_data)))
                    kurtosis_vals.append(abs(stats.kurtosis(col_data)))

            self.meta_features['statistical.skewness'] = np.mean(skewness_vals) if skewness_vals else 0
            self.meta_features['statistical.skewness_prep'] = np.std(skewness_vals) if skewness_vals else 0
            self.meta_features['statistical.kurtosis'] = np.mean(kurtosis_vals) if kurtosis_vals else 0
            self.meta_features['statistical.kurtosis_prep'] = np.std(kurtosis_vals) if kurtosis_vals else 0

            # Correlation features
            corr_matrix = X.corr().abs()
            upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            correlations = upper_triangle.stack().values

            self.meta_features['statistical.abs_cor'] = np.mean(correlations) if len(correlations) > 0 else 0

            # Canonical correlation (simplified)
            try:
                from sklearn.cross_decomposition import CCA
                if X.shape[1] > 1:
                    cca = CCA(n_components=1)
                    X_split = np.array_split(X.T, 2)
                    if len(X_split[0]) > 0 and len(X_split[1]) > 0:
                        cca.fit(X_split[0].T, X_split[1].T)
                        self.meta_features['statistical.cancor_1'] = np.corrcoef(
                            cca.transform(X_split[0].T).flatten(),
                            cca.transform(X_split[1].T).flatten()
                        )[0, 1]
                    else:
                        self.meta_features['statistical.cancor_1'] = 0
                else:
                    self.meta_features['statistical.cancor_1'] = 0
            except:
                self.meta_features['statistical.cancor_1'] = 0

            # Fraction of discriminant functions
            self.meta_features['statistical.fract_1'] = min(1.0, X.shape[1] / X.shape[0]) if X.shape[0] > 0 else 0

        except Exception as e:
            self.meta_features.update({
                'statistical.skewness': 0, 'statistical.skewness_prep': 0,
                'statistical.kurtosis': 0, 'statistical.kurtosis_prep': 0,
                'statistical.abs_cor': 0, 'statistical.cancor_1': 0, 'statistical.fract_1': 0
            })

    def _extract_inftheo_features(self, X, y):
        """Extract information theory features"""
        try:
            # Class entropy
            class_probs = pd.Series(y).value_counts(normalize=True)
            class_entropy = entropy(class_probs)
            max_class_entropy = np.log2(len(class_probs)) if len(class_probs) > 1 else 1

            self.meta_features['inftheo.class_entropy'] = class_entropy
            self.meta_features['inftheo.normalized_class_entropy'] = class_entropy / max_class_entropy if max_class_entropy > 0 else 0

            # Attribute entropy (average)
            attr_entropies = []
            for col in X.columns:
                col_probs = pd.Series(X[col]).value_counts(normalize=True)
                attr_entropies.append(entropy(col_probs))

            avg_attr_entropy = np.mean(attr_entropies) if attr_entropies else 0
            max_attr_entropy = np.log2(X.shape[0]) if X.shape[0] > 1 else 1

            self.meta_features['inftheo.attribute_entropy'] = avg_attr_entropy
            self.meta_features['inftheo.normalized_attribute_entropy'] = avg_attr_entropy / max_attr_entropy if max_attr_entropy > 0 else 0

            # Joint entropy (simplified)
            self.meta_features['inftheo.joint_entropy'] = class_entropy + avg_attr_entropy

            # Mutual information (simplified)
            self.meta_features['inftheo.mutual_information'] = max(0, class_entropy + avg_attr_entropy - self.meta_features['inftheo.joint_entropy'])

            # Equivalent attributes
            self.meta_features['inftheo.equivalent_attributes'] = len([e for e in attr_entropies if abs(e - avg_attr_entropy) < 0.1])

            # Noise-to-signal ratio
            self.meta_features['inftheo.noise_signal_ratio'] = (avg_attr_entropy - class_entropy) / class_entropy if class_entropy > 0 else 1

        except Exception as e:
            self.meta_features.update({
                'inftheo.class_entropy': 0, 'inftheo.normalized_class_entropy': 0,
                'inftheo.attribute_entropy': 0, 'inftheo.normalized_attribute_entropy': 0,
                'inftheo.joint_entropy': 0, 'inftheo.mutual_information': 0,
                'inftheo.equivalent_attributes': 0, 'inftheo.noise_signal_ratio': 1
            })

    def _extract_modelbased_features(self, X, y):
        """Extract model-based features using decision trees"""
        try:
            dt = DecisionTreeClassifier(random_state=42)
            dt.fit(X, y)

            # Tree structure features
            self.meta_features['modelbased.nodes'] = dt.tree_.node_count
            self.meta_features['modelbased.leaves'] = dt.tree_.n_leaves
            self.meta_features['modelbased.nodes_per_attribute'] = dt.tree_.node_count / X.shape[1] if X.shape[1] > 0 else 0
            self.meta_features['modelbased.nodes_per_instance'] = dt.tree_.node_count / X.shape[0] if X.shape[0] > 0 else 0

            # Leaf corroboration (simplified)
            leaf_samples = []
            for leaf_id in range(dt.tree_.n_leaves):
                leaf_samples.append(dt.tree_.n_node_samples[leaf_id])

            self.meta_features['modelbased.leaf_corrobation'] = np.mean(leaf_samples) if leaf_samples else 0

            # Tree depth features
            def get_depth(node, depth=0):
                left_child = dt.tree_.children_left[node]
                right_child = dt.tree_.children_right[node]

                if left_child == right_child:  # Leaf node
                    return depth
                else:
                    return max(get_depth(left_child, depth + 1), get_depth(right_child, depth + 1))

            max_depth = get_depth(0)
            self.meta_features['modelbased.level_min'] = 1
            self.meta_features['modelbased.level_max'] = max_depth
            self.meta_features['modelbased.level_mean'] = max_depth / 2
            self.meta_features['modelbased.level_sd'] = max_depth / 4

            # Branch features (simplified)
            self.meta_features['modelbased.branch_min'] = 1
            self.meta_features['modelbased.branch_max'] = max_depth
            self.meta_features['modelbased.branch_mean'] = max_depth / 2
            self.meta_features['modelbased.branch_sd'] = max_depth / 4

            # Attribute usage
            used_features = len(set(dt.tree_.feature[dt.tree_.feature >= 0]))
            self.meta_features['modelbased.attribute_min'] = 1 if used_features > 0 else 0
            self.meta_features['modelbased.attribute_max'] = used_features
            self.meta_features['modelbased.attribute_mean'] = used_features / 2
            self.meta_features['modelbased.attribute_sd'] = used_features / 4

        except Exception as e:
            self.meta_features.update({
                'modelbased.nodes': 1, 'modelbased.leaves': 1, 'modelbased.nodes_per_attribute': 0,
                'modelbased.nodes_per_instance': 0, 'modelbased.leaf_corrobation': 0,
                'modelbased.level_min': 1, 'modelbased.level_max': 1, 'modelbased.level_mean': 1,
                'modelbased.level_sd': 0, 'modelbased.branch_min': 1, 'modelbased.branch_max': 1,
                'modelbased.branch_mean': 1, 'modelbased.branch_sd': 0, 'modelbased.attribute_min': 0,
                'modelbased.attribute_max': 0, 'modelbased.attribute_mean': 0, 'modelbased.attribute_sd': 0
            })

    def _extract_landmarking_features(self, X, y):
        """Extract landmarking features using various classifiers"""
        try:
            cv_folds = min(5, len(np.unique(y)))

            # Naive Bayes
            nb = GaussianNB()
            nb_scores = cross_val_score(nb, X, y, cv=cv_folds)
            self.meta_features['landmarking.naive_bayes'] = np.mean(nb_scores)

            # Linear Discriminant Analysis
            try:
                lda = LinearDiscriminantAnalysis()
                lda_scores = cross_val_score(lda, X, y, cv=cv_folds)
                self.meta_features['landmarking.lda'] = np.mean(lda_scores)
            except:
                self.meta_features['landmarking.lda'] = 0.5

            # Decision Stump
            stump_scores = []
            for _ in range(10):  # Multiple random stumps
                stump = DecisionTreeClassifier(max_depth=1, random_state=np.random.randint(1000))
                scores = cross_val_score(stump, X, y, cv=cv_folds)
                stump_scores.append(np.mean(scores))

            self.meta_features['landmarking.stump_min'] = min(stump_scores) if stump_scores else 0
            self.meta_features['landmarking.stump_max'] = max(stump_scores) if stump_scores else 0
            self.meta_features['landmarking.stump_mean'] = np.mean(stump_scores) if stump_scores else 0
            self.meta_features['landmarking.stump_sd'] = np.std(stump_scores) if stump_scores else 0

            # Random stump
            random_stump = DecisionTreeClassifier(max_depth=1, splitter='random', random_state=42)
            random_scores = cross_val_score(random_stump, X, y, cv=cv_folds)
            self.meta_features['landmarking.stump_random'] = np.mean(random_scores)
            self.meta_features['landmarking.stump_min_gain'] = min(random_scores)

            # k-NN
            knn = KNeighborsClassifier(n_neighbors=1)
            knn_scores = cross_val_score(knn, X, y, cv=cv_folds)
            self.meta_features['landmarking.nn_1'] = np.mean(knn_scores)
            self.meta_features['landmarking.nn_sd'] = np.std(knn_scores)

        except Exception as e:
            self.meta_features.update({
                'landmarking.naive_bayes': 0.5, 'landmarking.lda': 0.5,
                'landmarking.stump_min': 0.5, 'landmarking.stump_max': 0.5,
                'landmarking.stump_mean': 0.5, 'landmarking.stump_sd': 0,
                'landmarking.stump_min_gain': 0.5, 'landmarking.stump_random': 0.5,
                'landmarking.nn_1': 0.5, 'landmarking.nn_sd': 0
            })

    def _extract_time_features(self, X, y):
        """Extract timing features for different algorithms"""
        try:
            # Decision Tree time
            start_time = time.time()
            dt = DecisionTreeClassifier(random_state=42)
            dt.fit(X, y)
            self.meta_features['time.tree_time'] = time.time() - start_time

            # Naive Bayes time
            start_time = time.time()
            nb = GaussianNB()
            nb.fit(X, y)
            self.meta_features['time.naive_bayes_time'] = time.time() - start_time

            # LDA time
            start_time = time.time()
            try:
                lda = LinearDiscriminantAnalysis()
                lda.fit(X, y)
                self.meta_features['time.lda_time'] = time.time() - start_time
            except:
                self.meta_features['time.lda_time'] = 0

            # Decision Stump time
            start_time = time.time()
            stump = DecisionTreeClassifier(max_depth=1, random_state=42)
            stump.fit(X, y)
            self.meta_features['time.stump_time'] = time.time() - start_time

            # k-NN time
            start_time = time.time()
            knn = KNeighborsClassifier(n_neighbors=1)
            knn.fit(X, y)
            self.meta_features['time.nn_time'] = time.time() - start_time

            # Simple features time (constant)
            self.meta_features['time.simple_time'] = 0.001

            # Statistical features time (constant)
            self.meta_features['time.statistical_time'] = 0.001

            # Information theory features time (constant)
            self.meta_features['time.inftheo_time'] = 0.001

        except Exception as e:
            self.meta_features.update({
                'time.tree_time': 0.001, 'time.naive_bayes_time': 0.001, 'time.lda_time': 0.001,
                'time.stump_time': 0.001, 'time.nn_time': 0.001, 'time.simple_time': 0.001,
                'time.statistical_time': 0.001, 'time.inftheo_time': 0.001
            })


def process_single_folder(input_directory, output_file="MetaFeatures-of-Dataset.csv"):
    """Process all CSV files in a single folder and consolidate meta-features"""
    extractor = MetaFeatureExtractor()
    processed_count = 0
    failed_count = 0
    n_sample = 25000  # For large datasets
    all_metafeatures = []  # Store all meta-features here

    print(f"Starting processing of CSV files in: {input_directory}")
    print(f"Output will be saved to: {output_file}")
    print("=" * 60)

    LARGE_DATASET_KEYWORDS = [
        "760_Multivariate_Gait_Data",
        "891_CDC_Diabetes_Health_Indicators", 
        "healthcare_dataset",
        "Medical-Appointment",
        "Medical-Appointment-No-Shows",
        "296_Diabetes_130_US_Hospitals_for_Years_1999_2008"
    ]

    # Get all CSV files in the input directory
    csv_files = [f for f in os.listdir(input_directory) if f.endswith('.csv')]
    
    if not csv_files:
        print(f"No CSV files found in {input_directory}")
        return

    print(f"Found {len(csv_files)} CSV files to process")
    print("-" * 60)

    for csv_file in csv_files:
        dataset_path = os.path.join(input_directory, csv_file)
        dataset_name = os.path.splitext(csv_file)[0]  # Remove .csv extension

        try:
            print(f"Processing: {csv_file}")
            df = pd.read_csv(dataset_path)

            X, y = None, None

            # === STEP 1: Special handling for specific datasets ===
            target_col = None
            
            if "461_Drug_Reviews" in csv_file or "drug_reviews" in csv_file.lower():
                print(f"  Special handling for Drug Reviews dataset")
                target_col = 'rating'
            elif "EHR" in csv_file:
                print(f"  Special handling for EHR dataset")
                target_col = 'unitdischargestatus'
            elif "smoking" in csv_file.lower():
                print(f"  Special handling for smoking dataset")
                target_col = 'current_smoker'
            elif "mental_health" in csv_file.lower():
                print(f"  Special handling for mental health dataset")
                target_col = 'Outcome'
            elif "medicine" in csv_file.lower():
                print(f"  Special handling for medicines dataset")
                target_col = 'Year'
            elif "breast_cancer" in csv_file.lower() or "Breast-cancer" in csv_file:
                print(f"  Special handling for breast cancer dataset")
                target_col = 'Family_History_Of_Breast_Cancer'
            elif "760_Multivariate_Gait" in csv_file:
                print(f"  Special handling for Multivariate Gait dataset")
                target_col = 'time'

            # Apply target assignment
            if target_col:
                if target_col in df.columns:
                    y = df[target_col]
                    X = df.drop(columns=[target_col])
                    print(f"  Using '{target_col}' column as target")
                else:
                    print(f"  Warning: '{target_col}' not found, using last column as target")
                    X = df.iloc[:, :-1]
                    y = df.iloc[:, -1]
            else:
                X = df.iloc[:, :-1]
                y = df.iloc[:, -1]
                print(f"  Using default behavior: last column as target")

            # === STEP 2: Subsampling if large ===
            is_large_dataset = any(keyword in csv_file for keyword in LARGE_DATASET_KEYWORDS)
            if is_large_dataset or len(df) > n_sample:
                print(f"  Large dataset detected: {dataset_name}")
                if len(df) > n_sample:
                    print(f"  Applying subsampling to max {n_sample} rows")
                    if len(np.unique(y)) > 1:
                        try:
                            from sklearn.model_selection import train_test_split
                            X, _, y, _ = train_test_split(
                                X, y,
                                train_size=n_sample,
                                stratify=y,
                                random_state=42
                            )
                            X = X.reset_index(drop=True)
                            y = y.reset_index(drop=True)
                            print(f"  ✓ Subsampled to {n_sample} rows (stratified)")
                        except Exception as e:
                            print(f"  ⚠️ Stratification failed ({e}), using random sampling")
                            idx = np.random.choice(len(df), n_sample, replace=False)
                            X = X.iloc[idx].reset_index(drop=True)
                            y = y.iloc[idx].reset_index(drop=True)
                    else:
                        idx = np.random.choice(len(df), n_sample, replace=False)
                        X = X.iloc[idx].reset_index(drop=True)
                        y = y.iloc[idx].reset_index(drop=True)
                        print(f"  ✓ Randomly sampled {n_sample} rows")
                else:
                    print(f"  ✓ Dataset has {len(df)} rows (≤25K), using full data")

            # === STEP 3: Meta-feature extraction ===
            print(f"  Final dataset shape: {X.shape[0]} samples, {X.shape[1]} features")
            print(f"  Classes: {len(pd.Series(y).unique())}")

            start_time = time.time()
            meta_features = extractor.extract_all_features(X, y)
            extraction_time = time.time() - start_time

            # Add dataset name to meta-features
            meta_features['dataset'] = dataset_name
            all_metafeatures.append(meta_features)

            print(f"  ✓ Meta-features extracted in {extraction_time:.2f}s")
            print(f"  Features extracted: {len(meta_features)-1}")  # -1 for dataset name

            processed_count += 1

        except Exception as e:
            print(f"  ✗ Error processing {csv_file}: {str(e)}")
            failed_count += 1

        print("-" * 60)

    # === STEP 4: Save consolidated meta-features ===
    if all_metafeatures:
        consolidated_df = pd.DataFrame(all_metafeatures)
        
        # Reorder columns to put 'dataset' first
        cols = consolidated_df.columns.tolist()
        cols.remove('dataset')
        cols.insert(0, 'dataset')
        consolidated_df = consolidated_df[cols]
        
        consolidated_df.to_csv(output_file, index=False)
        
        print(f"\n🎉 Consolidated meta-features saved to: {output_file}")
        print(f"Shape: {consolidated_df.shape[0]} datasets × {consolidated_df.shape[1]} features")
    
    print(f"\nBatch processing completed!")
    print(f"Successfully processed: {processed_count} datasets")
    print(f"Failed: {failed_count} datasets")
    if processed_count > 0:
        print(f"Total meta-features per dataset: {len(all_metafeatures[0])-1}")  # -1 for dataset name




def main():
    """Main function to run the single folder processor"""
    print("Meta-feature Extraction Tool - Single Folder Mode")
    print("=" * 60)

    # Set default directories
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, "preprocessing-of-Dataset")
    output_file = "MetaFeatures-of-Dataset.csv"

    print(f"Input directory: {input_dir}")
    print(f"Output file: {output_file}")

    if not os.path.exists(input_dir):
        print(f"Error: Directory '{input_dir}' does not exist!")
        print("Please ensure the 'preprocessing-of-Dataset' folder exists in the same directory as this script.")
        return

    # Check if CSV files exist in the directory
    csv_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]
    if not csv_files:
        print(f"Error: No CSV files found in '{input_dir}'!")
        return

    # Show processing information
    print(f"\nFound {len(csv_files)} CSV files in: {input_dir}")
    print(f"Output will be saved to: {output_file}")
    print("Each CSV file will be processed and all meta-features will be consolidated into one file.")
    print("Special handling for known dataset types is included.")

    confirm = input("\nDo you want to continue? (y/n): ").strip().lower()
    if confirm != 'y':
        print("Operation cancelled.")
        return

    # Process the folder
    process_single_folder(input_dir, output_file)


if __name__ == "__main__":
    main()


# Alternative function for direct use in scripts
def extract_metafeatures_for_folder(input_directory=None, output_file="MetaFeatures-of-Dataset.csv"):
    """
    Extract meta-features for all CSV files in a folder and consolidate results

    Args:
        input_directory (str): Path to folder containing CSV files (defaults to 'preprocessing-of-Dataset')
        output_file (str): Output file path for consolidated meta-features

    Returns:
        pandas.DataFrame: DataFrame containing all meta-features with dataset names
    """
    # Use default input directory if not provided
    if input_directory is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        input_directory = os.path.join(script_dir, "preprocessing-of-Dataset")
    
    if not os.path.exists(input_directory):
        raise ValueError(f"Input directory '{input_directory}' does not exist!")
    
    csv_files = [f for f in os.listdir(input_directory) if f.endswith('.csv')]
    if not csv_files:
        raise ValueError(f"No CSV files found in '{input_directory}'!")
    
    print(f"Processing {len(csv_files)} CSV files from: {input_directory}")
    process_single_folder(input_directory, output_file)
    
    # Return the consolidated dataframe
    if os.path.exists(output_file):
        return pd.read_csv(output_file)
    else:
        return None


def extract_metafeatures_for_dataset(dataset_path, output_path=None):
    """
    Extract meta-features for a single dataset (legacy function - kept for compatibility)

    Args:
        dataset_path (str): Path to the CSV file
        output_path (str): Output path for meta-features (optional)

    Returns:
        dict: Dictionary of meta-features
    """
    extractor = MetaFeatureExtractor()

    # Load dataset
    df = pd.read_csv(dataset_path)
    dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]

    # Check for special datasets and handle target column accordingly
    target_col = None
    
    if "461_Drug_Reviews" in dataset_name or "drug_reviews" in dataset_name.lower():
        print(f"Special handling for Drug Reviews dataset")
        target_col = 'rating'
    elif "EHR" in dataset_name:
        print(f"Special handling for EHR dataset")
        target_col = 'unitdischargestatus'
    elif "smoking" in dataset_name.lower():
        print(f"Special handling for smoking dataset")
        target_col = 'current_smoker'
    elif "mental_health" in dataset_name.lower():
        print(f"Special handling for mental health dataset")
        target_col = 'Outcome'
    elif "medicine" in dataset_name.lower():
        print(f"Special handling for medicines dataset")
        target_col = 'Year'
    elif "breast_cancer" in dataset_name.lower() or "Breast-cancer" in dataset_name:
        print(f"Special handling for breast cancer dataset")
        target_col = 'Family_History_Of_Breast_Cancer'
    elif "760_Multivariate_Gait" in dataset_name:
        print(f"Special handling for Multivariate Gait dataset")
        target_col = 'time'

    # Apply target assignment
    if target_col:
        if target_col in df.columns:
            y = df[target_col]
            X = df.drop(columns=[target_col])
            print(f"Using '{target_col}' column as target")
        else:
            print(f"Warning: '{target_col}' not found, using last column as target")
            X = df.iloc[:, :-1]
            y = df.iloc[:, -1]
    else:
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

    # Extract meta-features
    meta_features = extractor.extract_all_features(X, y)

    # Save if output path provided
    if output_path:
        meta_df = pd.DataFrame([meta_features])
        meta_df.to_csv(output_path, index=False)
        print(f"Meta-features saved to: {output_path}")

    return meta_features


# Example usage functions
def example_single_folder():
    """Example of how to use for processing a folder of CSV files"""
    input_folder = "path/to/your/csv/files"
    output_file = "MetaFeatures-of-Dataset.csv"
    
    # Method 1: Using the main function (interactive)
    # main()
    
    # Method 2: Using the programmatic function
    try:
        df = extract_metafeatures_for_folder(input_folder, output_file)
        print("Meta-features extracted successfully!")
        print(f"Shape: {df.shape}")
        print(f"Datasets processed: {df['dataset'].nunique()}")
    except Exception as e:
        print(f"Error: {e}")


def example_single_dataset():
    """Example of how to use for a single dataset (legacy)"""
    dataset_path = "path/to/your/dataset.csv"
    output_path = "path/to/output/metafeatures.csv"

    meta_features = extract_metafeatures_for_dataset(dataset_path, output_path)

    print("Extracted meta-features:")
    for feature, value in meta_features.items():
        print(f"{feature}: {value:.6f}")


if __name__ == "__main__":
    main()