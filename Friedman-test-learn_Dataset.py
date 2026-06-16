import os
import pandas as pd
import xml.etree.ElementTree as ET
import json
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# NEW: imports for KNN imputation
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

# Try to use scikit-posthocs if installed (for Nemenyi)
try:
    import scikit_posthocs as sp
    HAS_SCPH = True
except Exception:
    HAS_SCPH = False


# ========================================
# PART 1: DATASET CREATION FUNCTIONS
# ========================================

def read_metafeatures_from_file(filepath):
    """
    Read meta-features from a file (supports .csv, .xml, .json).
    Returns a dictionary of key-value pairs.
    """
    _, ext = os.path.splitext(filepath)
    ext = ext.lower()

    if ext == '.csv':
        df = pd.read_csv(filepath)
        # Assume first row is key-value or single-row data
        if df.shape[0] == 1:
            return df.iloc[0].to_dict()
        elif 'property' in df.columns and 'value' in df.columns:
            return dict(zip(df['property'], df['value']))
        else:
            # Treat column names as features, first row as values
            return df.iloc[0].to_dict()

    elif ext == '.xml':
        tree = ET.parse(filepath)
        root = tree.getroot()
        meta_dict = {}
        # Assume simple key-value structure: <meta name="x">value</meta>
        for elem in root.iter():
            if 'name' in elem.attrib:
                meta_dict[elem.attrib['name']] = elem.text
            elif elem.tag and elem.text and elem.text.strip():
                meta_dict[elem.tag] = elem.text.strip()
        return meta_dict

    elif ext == '.json':
        with open(filepath, 'r') as f:
            data = json.load(f)
        # Flatten if nested
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
        else:
            return {'json_data': str(data)}

    else:
        print(f"Unsupported file type: {ext} for {filepath}")
        return {}

def load_all_metafeatures(base_dir):
    """
    Traverse each subdirectory in base_dir, look for 'metafeature.csv',
    extract meta-features, and return a DataFrame with Dataset as column.
    """
    meta_data = []

    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path):
            dataset_name = item  # Use folder name as dataset name
            meta_dict = {'Dataset': dataset_name}

            # Look specifically for 'metafeature.csv'
            metafile_path = os.path.join(item_path, "metafeature.csv")
            if os.path.exists(metafile_path):
                try:
                    file_meta = read_metafeatures_from_file(metafile_path)
                    meta_dict.update(file_meta)
                    print(f"Loaded meta-features for '{dataset_name}' from {metafile_path}")
                except Exception as e:
                    print(f"Error reading {metafile_path}: {e}")
            else:
                print(f"Warning: No 'metafeature.csv' found in '{item_path}'")

            meta_data.append(meta_dict)

    # Convert to DataFrame
    meta_df = pd.DataFrame(meta_data)
    
    # Ensure 'Dataset' column exists
    if 'Dataset' not in meta_df.columns:
        raise ValueError("Meta-feature files must contain a 'Dataset' identifier.")
    
    return meta_df

def create_meta_learning_dataset(accuracy_csv_file):
    """
    Create the initial meta-learning dataset by combining meta-features and accuracy data.
    """
    # ⚠️ CHANGE THIS TO YOUR ACTUAL META-FEATURES FILE PATH
    metafeatures_csv_file = r"MetaFeatures-of-Dataset.csv"

    if not os.path.exists(metafeatures_csv_file):
        raise FileNotFoundError(f"Meta-features file not found: {metafeatures_csv_file}")
    
    if not os.path.exists(accuracy_csv_file):
        raise FileNotFoundError(f"Accuracy file not found: {accuracy_csv_file}")

    # Load meta-features from CSV file
    print(f"Loading meta-features from CSV file...")
    meta_features_df = pd.read_csv(metafeatures_csv_file)
    # Rename the first column to 'Dataset' if it's named differently
    if 'dataset' in meta_features_df.columns:
        meta_features_df = meta_features_df.rename(columns={'dataset': 'Dataset'})
    print(f"Loaded meta-features for {len(meta_features_df)} datasets.")

    # Load accuracy data from file
    print(f"Loading accuracy data from {os.path.basename(accuracy_csv_file)}...")
    accuracy_df = pd.read_csv(accuracy_csv_file)
    print(f"Loaded accuracy for {len(accuracy_df)} datasets.")

    # Rename accuracy columns
    accuracy_cols = {col: f"{col}_Accuracy" for col in accuracy_df.columns if col != "Dataset"}
    accuracy_df = accuracy_df.rename(columns=accuracy_cols)

    # Merge all data
    final_dataset = meta_features_df.merge(accuracy_df, on="Dataset", how="left")

    # Report missing merges
    merged_datasets = final_dataset['Dataset'].nunique()
    print(f"Final dataset created with {len(final_dataset)} rows and {len(final_dataset.columns)} columns.")
    print(f"Datasets merged: {merged_datasets}")

    # Save result with unique name based on input file
    base_name = os.path.splitext(os.path.basename(accuracy_csv_file))[0]
    output_file = f"meta_learning_dataset_{base_name}.csv"
    final_dataset.to_csv(output_file, index=False)
    print(f"✅ Final dataset saved as '{output_file}'")
    
    return output_file

def process_all_metrics_files():
    """
    Process all CSV files in the results folder and generate learning datasets for each.
    """
    results_folder = "results"
    output_folder = "output_results"
    
    if not os.path.exists(results_folder):
        raise FileNotFoundError(f"Results folder not found: {results_folder}")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"📁 Created output directory: {output_folder}")
    
    # Get all CSV files in results folder
    csv_files = [f for f in os.listdir(results_folder) if f.endswith('.csv')]
    
    if not csv_files:
        raise ValueError(f"No CSV files found in {results_folder} folder")
    
    print(f"🎯 Found {len(csv_files)} CSV files to process:")
    for file in csv_files:
        print(f"   • {file}")
    
    all_results = {}
    all_algorithm_stats = []
    all_distribution_stats = []
    all_summary_stats = []  # NEW: For processing summary
    
    for i, csv_file in enumerate(csv_files, 1):
        print(f"\n{'='*80}")
        print(f"📊 PROCESSING FILE {i}/{len(csv_files)}: {csv_file}")
        print(f"{'='*80}")
        
        try:
            # Full path to the CSV file
            csv_path = os.path.join(results_folder, csv_file)
            
            # Create meta-learning dataset for this metric
            dataset_file = create_meta_learning_dataset(csv_path)
            
            # Get base name without extension for output prefix
            base_name = os.path.splitext(csv_file)[0]
            out_prefix = os.path.join(output_folder, base_name)
            
            # Run the enhanced meta-learning pipeline
            pipeline = EnhancedMetaLearningPipeline(alpha=0.05)
            results = pipeline.run_complete_pipeline(
                meta_and_accuracy_csv=dataset_file,
                dataset_col="Dataset",
                selection_strategy="mcp",
                out_prefix=out_prefix
            )
            
            # Store results for summary
            all_results[base_name] = {
                'total_datasets': results['statistics']['total_datasets'],
                'total_algorithms': results['statistics']['total_algorithms'],
                'total_meta_features': results['statistics']['total_meta_features'],
                'avg_best_algorithms': results['statistics']['average_best_algorithms'],
                'output_file': f"{out_prefix}_learning_dataset_expanded.csv"
            }
            
            # Collect summary statistics for this file
            all_summary_stats.append({
                'Metric_File': base_name,
                'Total_Datasets': results['statistics']['total_datasets'],
                'Total_Algorithms': results['statistics']['total_algorithms'],
                'Total_Meta_Features': results['statistics']['total_meta_features'],
                'Avg_Best_Algorithms': round(results['statistics']['average_best_algorithms'], 2),
                'Friedman_PValue': round(results['statistical_results']['friedman_pvalue'], 6) if 'friedman_pvalue' in results['statistical_results'] else 'N/A'
            })
            
            # Collect algorithm selection frequency stats
            for algo, count in results['statistics']['algorithm_selection_frequency'].items():
                pct = 100 * count / results['statistics']['total_datasets']
                all_algorithm_stats.append({
                    'Metric_File': base_name,
                    'Algorithm': algo,
                    'Selection_Count': count,
                    'Selection_Percentage': round(pct, 2),
                    'Total_Datasets': results['statistics']['total_datasets']
                })
            
            # Collect distribution stats
            for num_algos, dataset_count in results['statistics']['num_best_distribution'].items():
                pct = 100 * dataset_count / results['statistics']['total_datasets']
                all_distribution_stats.append({
                    'Metric_File': base_name,
                    'Num_Best_Algorithms': num_algos,
                    'Dataset_Count': dataset_count,
                    'Percentage': round(pct, 2),
                    'Total_Datasets': results['statistics']['total_datasets']
                })
            
            print(f"✅ Successfully processed {csv_file}")
            
            # Clean up intermediate file
            if os.path.exists(dataset_file):
                os.remove(dataset_file)
                print(f"🗑️  Cleaned up intermediate file: {dataset_file}")
                
        except Exception as e:
            print(f"❌ Error processing {csv_file}: {e}")
            continue
    
    # Save consolidated statistics to CSV files
    if all_algorithm_stats:
        algo_stats_df = pd.DataFrame(all_algorithm_stats)
        algo_stats_file = os.path.join(output_folder, "consolidated_algorithm_selection_statistics.csv")
        algo_stats_df.to_csv(algo_stats_file, index=False)
        print(f"\n📊 Saved consolidated algorithm statistics to: {algo_stats_file}")
    
    if all_distribution_stats:
        dist_stats_df = pd.DataFrame(all_distribution_stats)
        dist_stats_file = os.path.join(output_folder, "consolidated_distribution_statistics.csv")
        dist_stats_df.to_csv(dist_stats_file, index=False)
        print(f"📊 Saved consolidated distribution statistics to: {dist_stats_file}")
    
    if all_summary_stats:
        summary_stats_df = pd.DataFrame(all_summary_stats)
        summary_stats_file = os.path.join(output_folder, "processing_summary_overview.csv")
        summary_stats_df.to_csv(summary_stats_file, index=False)
        print(f"📊 Saved processing summary overview to: {summary_stats_file}")
    
    # Create a pivot table for algorithm selection across metrics
    if all_algorithm_stats:
        pivot_algo = algo_stats_df.pivot_table(
            index='Algorithm',
            columns='Metric_File',
            values='Selection_Count',
            fill_value=0
        )
        pivot_algo_file = os.path.join(output_folder, "algorithm_selection_pivot_table.csv")
        pivot_algo.to_csv(pivot_algo_file)
        print(f"📊 Saved algorithm selection pivot table to: {pivot_algo_file}")
        
        # Create percentage pivot table
        pivot_pct = algo_stats_df.pivot_table(
            index='Algorithm',
            columns='Metric_File',
            values='Selection_Percentage',
            fill_value=0
        )
        pivot_pct_file = os.path.join(output_folder, "algorithm_selection_percentage_pivot_table.csv")
        pivot_pct.to_csv(pivot_pct_file)
        print(f"📊 Saved algorithm selection percentage pivot table to: {pivot_pct_file}")
    
    return all_results


# ========================================
# PART 2: META-LEARNING PIPELINE CLASS
# ========================================

class EnhancedMetaLearningPipeline:
    """
    Enhanced meta-learning pipeline for creating a learning dataset where:
    - Input: Meta-features of a dataset
    - Output: Set of best-performing algorithms (via MCP)

    Follows the methodology in 'Learning Dataset Creation.docx':
    1. Use Friedman + Holm to find non-significantly worse algorithms
    2. Construct multi-label learning examples
    3. Output in expanded (ML-ready) and compact (readable) formats
    """

    def __init__(self, alpha: float = 0.05):
        """
        Initialize pipeline.

        Args:
            alpha: Significance level for statistical tests (default: 0.05)
        """
        self.alpha = alpha
        self.meta_knowledge_db = None
        self.algorithm_names = []
        self.meta_feature_names = []
        self.best_algorithms_per_dataset = {}
        self.statistical_results = {}

    # ----------------------------
    # Utility Functions
    # ----------------------------
    def _clean_algo_names(self, cols: List[str]) -> List[str]:
        """Strip whitespace from algorithm names."""
        return [c.strip() for c in cols]

    def _detect_algorithm_columns(self, df: pd.DataFrame, known_algos: Optional[List[str]] = None) -> List[str]:
        """Detect algorithm columns by name and numeric type."""
        if known_algos is None:
            known_algos = [
                'AdaBoost_J48_Accuracy', 'AdaBoost_KStar_Accuracy', 'AdaBoost_NaiveBayes_Accuracy', 'AdaBoost_PART_Accuracy',
                'Bagging_J48_Accuracy', 'Bagging_KStar_Accuracy', 'Bagging_NaiveBayes_Accuracy', 'Bagging_PART_Accuracy',
                'BayesNet_Accuracy', 'J48_Accuracy', 'JRip_Accuracy', 'KStar_Accuracy', 'NaiveBayes_Accuracy', 'PART_Accuracy',
                'RandomForest_Accuracy', 'RandomTree_Accuracy', 'SMO_Accuracy'
            ]

        # First try to find columns ending with '_Accuracy'
        accuracy_cols = [col for col in df.columns if col.endswith('_Accuracy') and np.issubdtype(df[col].dtype, np.number)]
        if accuracy_cols:
            print(f"🎯 Found {len(accuracy_cols)} accuracy columns ending with '_Accuracy'")
            return self._clean_algo_names(accuracy_cols)

        # Fallback: look for known algorithms
        found = []
        for algo in known_algos:
            if algo in df.columns and np.issubdtype(df[algo].dtype, np.number):
                found.append(algo)

        if not found:
            # Last resort: exclude meta-features and find remaining numeric columns
            numeric = df.select_dtypes(include=[np.number]).columns.tolist()
            exclude = ['Dataset'] + [c for c in df.columns if c.startswith('time.') or 
                      c.startswith('overlapping.') or c.startswith('neighborhood.') or 
                      c.startswith('linearity.') or c.startswith('dimensionality.') or 
                      c.startswith('balance.') or c.startswith('network.') or 
                      c.startswith('simple.') or c.startswith('statistical.') or 
                      c.startswith('inftheo.') or c.startswith('modelbased.') or 
                      c.startswith('landmarking.')]
            found = [col for col in numeric if col not in exclude]

        return self._clean_algo_names(found)

    def _detect_meta_features(self, df: pd.DataFrame, algo_cols: List[str]) -> List[str]:
        """Detect meta-feature columns (non-Dataset, non-algorithm)."""
        exclude = ['Dataset'] + algo_cols
        meta_features = [col for col in df.columns if col not in exclude]
        
        # Further filter to ensure we only get actual meta-features (not algorithm accuracy columns)
        meta_features = [col for col in meta_features if not col.endswith('_Accuracy')]
        
        time_cols = [col for col in meta_features if col.startswith('time.')]
        if time_cols:
            print(f"💡 Meta-features include {len(time_cols)} 'time.*' columns (computation times).")
        return meta_features

    def _impute_meta_features_knn(self, df: pd.DataFrame, n_neighbors: int = 5, weights: str = "distance") -> pd.DataFrame:
        """Impute missing meta-features using KNN (with scaling and clipping)."""
        if not self.meta_feature_names:
            return df

        X = df[self.meta_feature_names].apply(pd.to_numeric, errors='coerce')
        orig = X.copy()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights)
        X_imputed = scaler.inverse_transform(imputer.fit_transform(X_scaled))

        X_filled = pd.DataFrame(X_imputed, columns=self.meta_feature_names, index=df.index)

        # Clip to original min/max
        mins, maxs = orig.min(skipna=True), orig.max(skipna=True)
        for col in self.meta_feature_names:
            mn, mx = mins[col], maxs[col]
            if pd.notna(mn) and pd.notna(mx):
                X_filled[col] = X_filled[col].clip(lower=mn, upper=mx)

        # Final fallback
        for col in self.meta_feature_names:
            med = orig[col].median(skipna=True)
            fill_val = med if pd.notna(med) else 0.0
            X_filled[col] = X_filled[col].fillna(fill_val)

        df.loc[:, self.meta_feature_names] = X_filled
        print(f"🧩 KNN imputation applied to {len(self.meta_feature_names)} meta-features.")
        return df

    # ----------------------------
    # Core Statistical Functions
    # ----------------------------
    def compute_accuracy_table(self, acc_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process accuracy table for statistical analysis.
        Returns accuracy values with proper column naming for consistency.
        """
        acc_df = acc_df.copy()
        for col in acc_df.columns:
            acc_df[col] = pd.to_numeric(acc_df[col], errors='coerce')
        
        # Handle missing values by imputing with median
        if acc_df.isna().any().any():
            missing_info = []
            for col in acc_df.columns:
                missing_count = acc_df[col].isna().sum()
                if missing_count > 0:
                    median_val = acc_df[col].median()
                    acc_df[col].fillna(median_val, inplace=True)
                    missing_info.append(f"{col}: {missing_count} values imputed with median {median_val:.6f}")
            
            if missing_info:
                print(f"⚠️  Imputed missing algorithm accuracy values:")
                for info in missing_info:
                    print(f"   • {info}")
        
        # Final check for any remaining NaN values
        if acc_df.isna().any().any():
            raise ValueError("NaN values still present in accuracy data after imputation.")

        # Create result with consistent naming (keeping ARR_ prefix for compatibility with existing code)
        result = pd.DataFrame(index=acc_df.index, columns=[f"ARR_{algo}" for algo in self.algorithm_names])
        for algo in self.algorithm_names:
            result[f"ARR_{algo}"] = acc_df[algo].astype(float)
        
        return result

    def friedman_test_from_matrix(self, matrix_df: pd.DataFrame) -> Tuple[float, float]:
        """Friedman test on performance matrix."""
        samples = [matrix_df[col].values for col in matrix_df.columns]
        return friedmanchisquare(*samples)

    def posthoc_matrix(self, matrix_df: pd.DataFrame) -> pd.DataFrame:
        """Compute pairwise p-values using Wilcoxon + Holm correction."""
        algos = list(matrix_df.columns)
        pairs, pvals = [], []

        for i in range(len(algos)):
            for j in range(i + 1, len(algos)):
                a, b = algos[i], algos[j]
                x = matrix_df[a].values
                y = matrix_df[b].values
                diffs = x - y
                nonzero_idx = np.where(np.abs(diffs) > 1e-12)[0]

                if len(nonzero_idx) == 0:
                    p = 1.0
                else:
                    try:
                        p = wilcoxon(x[nonzero_idx], y[nonzero_idx], zero_method="wilcox", alternative="two-sided").pvalue
                    except:
                        p = 1.0

                pairs.append((a, b))
                pvals.append(p)

        _, p_adj, _, _ = multipletests(pvals, alpha=self.alpha, method="holm")
        M = pd.DataFrame(1.0, index=algos, columns=algos)
        for (a, b), p in zip(pairs, p_adj):
            M.loc[a, b] = p
            M.loc[b, a] = p

        return M

    def average_ranks(self, matrix_df: pd.DataFrame) -> pd.Series:
        """Compute average ranks (lower is better)."""
        ranks = matrix_df.apply(lambda row: rankdata(row, method="average"), axis=1, result_type="expand")
        avg = ranks.mean(axis=0)
        avg.name = "Average_Rank"
        return avg.sort_values()

    # ----------------------------
    # Best Algorithm Selection
    # ----------------------------
    def identify_best_algorithms_per_dataset(
        self,
        arr_df: pd.DataFrame,
        posthoc_df: pd.DataFrame,
        selection_strategy: str = "mcp"
    ) -> Dict[str, List[str]]:
        """
        Identify best algorithms per dataset using MCP (Holm procedure).
        Strategy: 'mcp' — all algorithms not significantly worse than the best.
        """
        best_algorithms = {}
        print(f"🎯 Using '{selection_strategy}' strategy (MCP-based)")

        for idx in arr_df.index:
            arr_values = {
    col.replace("ARR_", ""): (
        arr_df.loc[idx, col].item() 
        if isinstance(arr_df.loc[idx, col], (pd.Series, pd.DataFrame)) 
        else arr_df.loc[idx, col]
    )
    for col in arr_df.columns
}
            if not arr_values:
                best_algorithms[idx] = []
                continue

            best_algo = max(arr_values, key=arr_values.get)

            selected = [best_algo]
            if selection_strategy == "mcp":
                for algo in self.algorithm_names:
                    if algo == best_algo:
                        continue
                    try:
                        p_val = posthoc_df.loc[f"ARR_{best_algo}", f"ARR_{algo}"]
                        if p_val >= self.alpha:
                            selected.append(algo)
                    except KeyError:
                        continue
            else:
                raise ValueError(f"Unknown strategy: {selection_strategy}")

            best_algorithms[idx] = selected

        avg_selected = np.mean([len(v) for v in best_algorithms.values()])
        print(f"📊 Average algorithms selected per dataset: {avg_selected:.2f}")
        return best_algorithms

    # ----------------------------
    # Main Pipeline Functions
    # ----------------------------
    def load_data(
    self,
    meta_and_accuracy_csv: str,
    dataset_col: str = "Dataset",
    known_algorithms: Optional[List[str]] = None
) -> pd.DataFrame:
        """Load and validate data."""
        print("📊 Loading and validating data...")
        df = pd.read_csv(meta_and_accuracy_csv)

        if dataset_col not in df.columns:
            raise ValueError(f"Column '{dataset_col}' not found.")

        # Handle duplicate dataset names
        if df[dataset_col].duplicated().any():
            print(f"⚠️  Duplicate dataset names found in '{dataset_col}'. Appending index to ensure uniqueness.")
            df[dataset_col] = df[dataset_col] + "_" + df.groupby(dataset_col).cumcount().astype(str)
            df[dataset_col] = df[dataset_col].replace(r"_0$", "", regex=True)  # Clean: remove _0

        self.meta_knowledge_db = df

        self.algorithm_names = self._detect_algorithm_columns(self.meta_knowledge_db, known_algorithms)
        if not self.algorithm_names:
            raise ValueError("No algorithm columns detected.")

        print(f"✅ Detected {len(self.algorithm_names)} algorithms: {self.algorithm_names}")
        self.meta_feature_names = self._detect_meta_features(self.meta_knowledge_db, self.algorithm_names)
        print(f"✅ Detected {len(self.meta_feature_names)} meta-features")

        # Impute missing meta-features
        self.meta_knowledge_db = self._impute_meta_features_knn(self.meta_knowledge_db)

        # Set index safely
        self.meta_knowledge_db.set_index(dataset_col, inplace=True)

        print(f"✅ Loaded {len(self.meta_knowledge_db)} datasets")
        return self.meta_knowledge_db.head()

    def run_statistical_analysis(self) -> Dict:
        """Run full statistical analysis."""
        if self.meta_knowledge_db is None:
            raise ValueError("Load data first.")

        acc_df = self.meta_knowledge_db[self.algorithm_names].copy()

        if acc_df.empty:
            raise ValueError("No data to analyze.")

        accuracy_results = self.compute_accuracy_table(acc_df)
        friedman_stat, friedman_p = self.friedman_test_from_matrix(accuracy_results)
        posthoc_df = self.posthoc_matrix(accuracy_results)
        avg_ranks = self.average_ranks(accuracy_results)

        self.statistical_results = {
            'arr_table': accuracy_results,
            'friedman_statistic': friedman_stat,
            'friedman_pvalue': friedman_p,
            'posthoc_pvalues': posthoc_df,
            'average_ranks': avg_ranks,
            'accuracy_table': acc_df
        }

        print(f"   Friedman test: p={friedman_p:.6f}")
        print("✅ Statistical analysis completed")
        return self.statistical_results

    def create_meta_learning_dataset_analysis(self, selection_strategy: str = "mcp") -> Dict[str, pd.DataFrame]:
        """Create learning dataset."""
        print("🎯 Creating meta-learning dataset...")
        if not self.statistical_results:
            raise ValueError("Run statistical analysis first.")

        self.best_algorithms_per_dataset = self.identify_best_algorithms_per_dataset(
            self.statistical_results['arr_table'],
            self.statistical_results['posthoc_pvalues'],
            selection_strategy=selection_strategy
        )

        # Expanded format: one column per meta-feature and label
        expanded = pd.DataFrame(index=self.meta_knowledge_db.index)
        for i, mf in enumerate(self.meta_feature_names):
            col_name = f'MF_{i+1:03d}_{mf.replace(".", "_")}'
            expanded[col_name] = self.meta_knowledge_db[mf]

        for algo in self.algorithm_names:
            col_name = f'Label_{algo}'
            expanded[col_name] = expanded.index.map(
                lambda x: 1 if algo in self.best_algorithms_per_dataset.get(x, []) else 0
            )

        # Compact format: human-readable
        compact = pd.DataFrame(index=self.meta_knowledge_db.index)
        compact['Meta_Features'] = self.meta_knowledge_db[self.meta_feature_names].astype(str).agg(','.join, axis=1)
        compact['Best_Algorithms'] = compact.index.map(
            lambda x: ','.join(self.best_algorithms_per_dataset.get(x, []))
        )
        compact['Num_Best_Algorithms'] = compact.index.map(
            lambda x: len(self.best_algorithms_per_dataset.get(x, []))
        )

        print(f"✅ Meta-learning dataset created. Avg best: {compact['Num_Best_Algorithms'].mean():.2f}")
        return {'expanded': expanded, 'compact': compact}

    def save_all_results(self, out_prefix: str = "meta_learning_results") -> List[str]:
        """Save only the expanded learning dataset file."""
        if not self.statistical_results:
            raise ValueError("Run analysis first.")

        import os
        out_dir = os.path.dirname(out_prefix)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
            print(f"📁 Created output directory: {out_dir}")

        # Only save the expanded learning dataset
        datasets = self.create_meta_learning_dataset_analysis()  # Generate the datasets
        filename = f"{out_prefix}_learning_dataset_expanded.csv"
        
        try:
            datasets['expanded'].to_csv(filename, index=False)
            created_files = [filename]
            print(f"   ✓ {filename}")
            print(f"✅ Saved 1 file (expanded learning dataset only)")
            return created_files
        except Exception as e:
            print(f"   ✗ Failed to save {filename}: {e}")
            return []

    def get_comprehensive_statistics(self) -> Dict:
        """Print and return statistics using available results."""
        if not self.best_algorithms_per_dataset:
            raise ValueError("Learning dataset not created. Run create_meta_learning_dataset() first.")

        print("\n" + "="*60)
        print("📊 META-LEARNING DATASET STATISTICS")
        print("="*60)

        # Algorithm selection frequency
        algo_counts = {a: 0 for a in self.algorithm_names}
        for algos in self.best_algorithms_per_dataset.values():
            for a in algos:
                algo_counts[a] += 1

        print("\n🏆 Algorithm Selection Frequency:")
        for a, c in sorted(algo_counts.items(), key=lambda x: x[1], reverse=True):
            pct = 100 * c / len(self.best_algorithms_per_dataset)
            print(f"   {a:20s}: {c:3d} ({pct:4.1f}%)")

        # Distribution of number of best algorithms per dataset
        num_best_list = [len(v) for v in self.best_algorithms_per_dataset.values()]
        num_dist = pd.Series(num_best_list).value_counts().sort_index()

        print("\n📊 Distribution of Best Algorithms per Dataset:")
        for n, c in num_dist.items():
            pct = 100 * c / len(self.best_algorithms_per_dataset)
            print(f"   {n}: {c} datasets ({pct:4.1f}%)")

        avg_best = np.mean(num_best_list)
        total_datasets = len(self.best_algorithms_per_dataset)

        print(f"\n📈 Average best algorithms per dataset: {avg_best:.2f}")
        print(f"📊 Total datasets: {total_datasets}")
        print(f"🔢 Total meta-features: {len(self.meta_feature_names)}")
        print(f"🤖 Total algorithms: {len(self.algorithm_names)}")
        
        if self.statistical_results:
            p_val = self.statistical_results['friedman_pvalue']
            print(f"📉 Friedman test p-value: {p_val:.6f}")

        print("\n✅ Dataset ready for multi-label meta-learning (e.g., ML-KNN)")
        print("💡 Use the expanded CSV for training your meta-learner")

        return {
            'algorithm_selection_frequency': algo_counts,
            'num_best_distribution': dict(num_dist),
            'average_best_algorithms': avg_best,
            'total_datasets': total_datasets,
            'total_meta_features': len(self.meta_feature_names),
            'total_algorithms': len(self.algorithm_names)
        }

    def run_complete_pipeline(
    self,
    meta_and_accuracy_csv: str,
    dataset_col: str = "Dataset",
    known_algorithms: Optional[List[str]] = None,
    selection_strategy: str = "mcp",
    out_prefix: str = "meta_learning_results"
) -> Dict:
        """Run full pipeline."""
        print("\n" + "="*60)
        print("🚀 STEP 2: RUNNING META-LEARNING ANALYSIS PIPELINE")
        print("="*60)

        self.load_data(meta_and_accuracy_csv, dataset_col, known_algorithms)
        self.run_statistical_analysis()
        learning_datasets = self.create_meta_learning_dataset_analysis(selection_strategy)
        created_files = self.save_all_results(out_prefix)
        statistics = self.get_comprehensive_statistics()

        print("\n" + "="*60)
        print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"📁 Created {len(created_files)} file")
        print(f"   • {out_prefix}_learning_dataset_expanded.csv (for ML training)")
        print("💡 Only the expanded learning dataset file is saved as requested.")

        return {
            'statistical_results': self.statistical_results,
            'learning_datasets': learning_datasets,
            'statistics': statistics,
            'created_files': created_files,
            'best_algorithms_per_dataset': self.best_algorithms_per_dataset
        }


# ========================================
# MAIN EXECUTION: UNIFIED PIPELINE
# ========================================

if __name__ == "__main__":
    try:
        print("🚀 STARTING COMPREHENSIVE META-LEARNING PIPELINE")
        print("="*80)
        print("Processing ALL metric files in the results folder...")
        
        # Process all CSV files in the results folder
        all_results = process_all_metrics_files()
        
        print("\n" + "="*100)
        print("🎉 ALL FILES PROCESSED SUCCESSFULLY!")
        print("="*100)
        
        # Print summary for all processed files
        print(f"📊 COMPREHENSIVE SUMMARY:")
        print(f"   • Total metrics processed: {len(all_results)}")
        
        for metric_name, result in all_results.items():
            print(f"\n📈 {metric_name}:")
            print(f"   • Datasets: {result['total_datasets']}")
            print(f"   • Algorithms: {result['total_algorithms']}")
            print(f"   • Meta-features: {result['total_meta_features']}")
            print(f"   • Avg best algorithms: {result['avg_best_algorithms']:.2f}")
            print(f"   • Output file: {os.path.basename(result['output_file'])}")
        
        print(f"\n✅ All processing completed successfully!")
        print(f"💡 Check the 'output_results' folder for all {len(all_results)} generated learning datasets.")
        print("🎯 Each file is named: {metric_name}_learning_dataset_expanded.csv")
        
        # Create a summary overview CSV file
        if all_results:
            summary_data = []
            for metric_name, result in all_results.items():
                summary_data.append({
                    'Metric_File': metric_name,
                    'Total_Datasets': result['total_datasets'],
                    'Total_Algorithms': result['total_algorithms'],
                    'Total_Meta_Features': result['total_meta_features'],
                    'Avg_Best_Algorithms': round(result['avg_best_algorithms'], 2),
                    'Output_File': os.path.basename(result['output_file'])
                })
            
            summary_df = pd.DataFrame(summary_data)
            summary_file = os.path.join("output_results", "processing_summary_overview.csv")
            summary_df.to_csv(summary_file, index=False)
            print(f"\n📋 Saved processing summary overview to: {summary_file}")
            
            print("\n" + "="*100)
            print("📊 CONSOLIDATED STATISTICS FILES CREATED:")
            print("="*100)
            print("   1. processing_summary_overview.csv - Overall metrics summary")
            print("   2. consolidated_algorithm_selection_statistics.csv - Algorithm selection details")
            print("   3. consolidated_distribution_statistics.csv - Best algorithms distribution")
            print("   4. algorithm_selection_pivot_table.csv - Algorithm counts across metrics")
            print("   5. algorithm_selection_percentage_pivot_table.csv - Algorithm percentages across metrics")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()