import pandas as pd
import numpy as np
import os
import logging
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Additional imports for advanced encoding
from category_encoders import BinaryEncoder, TargetEncoder
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- 🔧 GLOBAL CONFIGURATION ---
MISSING_INDICATORS = [
    "?", "??", "???", "missing", "Missing", "MISSING",
    "N/A", "NA", "na", "n/a", "NULL", "null", " ", "", "Not Available"
]

ID_COLUMNS = [
    'id', 'patient_id', 'subject_id', 'record_id', 'case_id',
    'sample_id', 'row_id', 'index', 'uid', 'uuid',
    'customer_id', 'user_id', 'file_id'
]

# --- 🎯 SPECIAL DATASET TARGET COLUMN MAPPING ---
SPECIAL_TARGET_COLUMNS = {
    "Breast-cancer-prediction.csv": "Is_Film_Or_Digital_Mammogram",
    "CBC_data_for_meandeley_csv.csv": "Sex",
    "Multivariate_Gait_Data.csv": "joint",
    "Drug_Reviews_Druglib.com.csv": "rating",
    "EHR.csv": "unitdischargestatus",
    "medicines_new.csv": "Year",
    "Parkinsons_Telemonitoring.csv": "age",
    "chscase_health.csv": "col_3",
    # Add more special cases here as needed
    # "dataset_name.csv": "target_column_name",
}

@dataclass
class FeatureTypeInfo:
    feature_name: str
    detected_type: str
    unique_count: int
    data_type: str
    encoding_strategy: str
    encoding_details: Dict[str, Any]

@dataclass
class EncodingReport:
    features_encoded: Dict[str, FeatureTypeInfo]
    target_encoded: bool
    target_encoding_details: Dict[str, Any]
    encoding_steps: List[str]
    total_features_before: int
    total_features_after: int

@dataclass
class PreprocessingReport:
    original_shape: Tuple[int, int]
    final_shape: Tuple[int, int]
    missing_values_handled: Dict[str, Any]
    duplicates_removed: int
    columns_transformed: List[str]
    data_types_converted: Dict[str, str]
    recommendations: List[str]
    preprocessing_steps: List[str]
    data_quality_score: float
    encoding_report: Optional[EncodingReport] = None

@dataclass
class BatchProcessingReport:
    total_folders: int  # Now represents total files to process
    processed_successfully: int
    failed_folders: List[str]  # Now represents failed files
    processing_details: Dict[str, Dict[str, Any]]


class IntelligentDataPreprocessor:
    def __init__(self, openai_api_key: str = None, model_name: str = "gpt-4"):
        self.llm = None
        logger.info("Using fallback recommendations (AI is disabled)")
        self.preprocessing_steps = []
        self.encoding_steps = []
        self.report = None
        self.feature_encoders = {}
        self.target_encoder = None
        self.feature_types = {}

    def load_data(self, file_path: str) -> pd.DataFrame:
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")

            file_extension = os.path.splitext(file_path)[1].lower()
            df = None

            if file_extension == '.csv':
                encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
                separators = [',', ';', '\t', '|']
                for encoding in encodings:
                    for sep in separators:
                        try:
                            df = pd.read_csv(file_path, encoding=encoding, sep=sep, dtype=str)
                            if df.shape[1] > 1:
                                logger.info(f"Loaded CSV: {encoding}, sep='{sep}'")
                                break
                        except:
                            continue
                    if df is not None:
                        break
                if df is None:
                    df = pd.read_csv(file_path, dtype=str)
            elif file_extension in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path, dtype=str)
            else:
                raise ValueError(f"Unsupported format: {file_extension}")

            # --- 🔧 STEP 1: Normalize missing values ---
            df = df.replace(MISSING_INDICATORS, np.nan)

            # --- 🔧 STEP 2: Normalize boolean-like strings ---
            bool_map = {
                'true': True, 'True': True, 'TRUE': True, 'T': True, 't': True,
                'false': False, 'False': False, 'FALSE': False, 'F': False, 'f': False
            }
            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].map(lambda x: bool_map.get(x, x))

            # --- 🔧 STEP 3: Clean column names (remove leading/trailing spaces) ---
            df.columns = df.columns.str.strip()

            # --- 🔧 STEP 4: Convert to proper types ---
            for col in df.columns:
                numeric_series = pd.to_numeric(df[col], errors='coerce')
                if not numeric_series.isna().all():
                    df[col] = numeric_series
                elif df[col].dropna().isin([True, False]).all():
                    df[col] = df[col].astype('boolean')  # Nullable boolean

            logger.info(f"Loaded and normalized data with shape: {df.shape}")
            return df

        except Exception as e:
            logger.error(f"Error loading file: {str(e)}")
            raise

    def remove_id_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        cols_to_drop = [col for col in df.columns if col.lower().strip() in ID_COLUMNS]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            self.preprocessing_steps.append(f"🗑️ Removed ID columns: {cols_to_drop}")
            logger.info(f"Removed ID columns: {cols_to_drop}")
        return df

    def get_target_column_for_dataset(self, file_path: str, df: pd.DataFrame = None) -> Optional[str]:
        """
        Determine the target column for a specific dataset based on filename.
        
        Args:
            file_path: Path to the dataset file
            df: DataFrame to check if target column exists (optional)
            
        Returns:
            Target column name if it's a special case and exists, None otherwise (will use last column)
        """
        filename = os.path.basename(file_path)
        
        # Check if this dataset has a special target column configuration
        if filename in SPECIAL_TARGET_COLUMNS:
            target_col = SPECIAL_TARGET_COLUMNS[filename]
            
            # If dataframe is provided, verify the column exists
            if df is not None:
                if target_col in df.columns:
                    logger.info(f"🎯 Special target column for {filename}: '{target_col}'")
                    return target_col
                else:
                    logger.warning(f"⚠️ Special target column '{target_col}' not found in {filename}. Available columns: {list(df.columns)}")
                    logger.info(f"📊 Falling back to default behavior (last column) for {filename}")
                    return None
            else:
                logger.info(f"🎯 Special target column for {filename}: '{target_col}'")
                return target_col
        
        # Default behavior: use last column (return None)
        logger.info(f"📊 Using default behavior (last column) for {filename}")
        return None

    def detect_feature_types(self, df: pd.DataFrame, target_column: str = None) -> Dict[str, FeatureTypeInfo]:
        feature_types = {}
        columns_list = list(df.columns)
        last_column = columns_list[-1] if len(columns_list) > 0 else None

        for column in df.columns:
            if column == target_column:
                continue

            unique_count = df[column].nunique()
            data_type = str(df[column].dtype)
            non_null_count = df[column].count()
            is_last_column = (column == last_column)

            feature_info = FeatureTypeInfo(
                feature_name=column,
                detected_type="unknown",
                unique_count=unique_count,
                data_type=data_type,
                encoding_strategy="none",
                encoding_details={}
            )

            if is_last_column and data_type in ['object', 'category']:
                feature_info.detected_type = "target_categorical"
                feature_info.encoding_strategy = "label_encoding"
                feature_info.encoding_details = {"reason": "last_column_categorical"}

            # --- ✅ Added 'bool' to numeric check ---
            elif data_type in ['int64', 'int32', 'int16', 'int8', 'float64', 'float32', 'float16', 'bool']:
                # --- ✅ Enhanced binary detection ---
                if ((unique_count == 2 and set(df[column].dropna().unique()).issubset({0, 1})) or
                        df[column].dtype == 'bool'):
                    feature_info.detected_type = "binary"
                    feature_info.encoding_strategy = "keep_as_is"
                elif unique_count <= 10 and non_null_count > 0 and not is_last_column:
                    unique_vals = sorted(df[column].dropna().unique())
                    if len(unique_vals) > 1 and all(isinstance(x, (int, np.integer)) for x in unique_vals):
                        if unique_vals == list(range(min(unique_vals), max(unique_vals) + 1)):
                            feature_info.detected_type = "ordinal_categorical"
                            feature_info.encoding_strategy = "label_encoding"
                        else:
                            feature_info.detected_type = "nominal_categorical"
                            feature_info.encoding_strategy = "one_hot_encoding"
                    else:
                        feature_info.detected_type = "numeric"
                        feature_info.encoding_strategy = "keep_as_is"
                elif is_last_column and unique_count <= 50:
                    feature_info.detected_type = "target_categorical"
                    feature_info.encoding_strategy = "label_encoding"
                    feature_info.encoding_details = {"reason": "last_column_limited_unique"}
                else:
                    feature_info.detected_type = "numeric"
                    feature_info.encoding_strategy = "keep_as_is"

            elif data_type in ['object', 'category']:
                if is_last_column:
                    feature_info.detected_type = "target_categorical"
                    feature_info.encoding_strategy = "label_encoding"
                    feature_info.encoding_details = {"reason": "last_column_categorical"}
                elif unique_count == 2:
                    feature_info.detected_type = "binary"
                    feature_info.encoding_strategy = "label_encoding"
                elif unique_count <= 10:
                    unique_vals = df[column].dropna().unique()
                    ordinal_patterns = [
                        ['low', 'medium', 'high'], ['small', 'medium', 'large'],
                        ['poor', 'fair', 'good', 'excellent'], ['never', 'rarely', 'sometimes', 'often', 'always'],
                        ['none', 'mild', 'moderate', 'severe'], ['1st', '2nd', '3rd', '4th'], ['yes', 'no']
                    ]
                    is_ordinal = any(set(str(v).lower() for v in unique_vals if pd.notna(v)).issubset(set(p)) for p in ordinal_patterns)
                    if is_ordinal:
                        feature_info.detected_type = "ordinal_categorical"
                        feature_info.encoding_strategy = "ordinal_encoding"
                    else:
                        feature_info.detected_type = "nominal_categorical"
                        feature_info.encoding_strategy = "one_hot_encoding"
                else:
                    feature_info.detected_type = "high_cardinality_categorical"
                    feature_info.encoding_strategy = "target_encoding" if unique_count > 50 else "binary_encoding"

            feature_types[column] = feature_info
        return feature_types

    def optimize_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        df_processed = df.copy()
        conversions = {}
        for column in df_processed.columns:
            original_dtype = str(df_processed[column].dtype)

            # Convert bool to int8 for consistency
            if df_processed[column].dtype == 'boolean' or df_processed[column].dtype == 'bool':
                df_processed[column] = df_processed[column].fillna(False).astype(bool).astype('int8')
                conversions[column] = "boolean -> int8"

            elif df_processed[column].dtype == 'object':
                numeric_series = pd.to_numeric(df_processed[column], errors='coerce')
                if not numeric_series.isna().all():
                    df_processed[column] = numeric_series
                    conversions[column] = f"{original_dtype} -> numeric"

            elif df_processed[column].dtype in ['int64']:
                if df_processed[column].min() >= 0:
                    if df_processed[column].max() <= 255:
                        df_processed[column] = df_processed[column].astype('uint8')
                        conversions[column] = f"{original_dtype} -> uint8"
                else:
                    if df_processed[column].min() >= -128 and df_processed[column].max() <= 127:
                        df_processed[column] = df_processed[column].astype('int8')
                        conversions[column] = f"{original_dtype} -> int8"

            elif df_processed[column].dtype == 'float64':
                df_processed[column] = df_processed[column].astype('float32')
                conversions[column] = f"{original_dtype} -> float32"

        return df_processed

    def preprocess_data(self, file_path: str, target_column: str = None,
                       apply_encoding: bool = True, scale_features: bool = False,
                       scaling_method: str = 'standard') -> Tuple[pd.DataFrame, PreprocessingReport]:
        logger.info("Starting intelligent data preprocessing...")
        self.preprocessing_steps = []
        self.encoding_steps = []

        try:
            df = self.load_data(file_path)
            if df is None or df.empty:
                raise ValueError("Loaded DataFrame is empty or None")

            original_shape = df.shape
            logger.info(f"Loaded data with shape: {original_shape}")

            # --- Remove ID columns ---
            df = self.remove_id_columns(df)

            analysis = self.analyze_data_quality(df)
            recommendations = self._get_default_recommendations(analysis)

            df = self.handle_duplicates(df)
            df = self.handle_missing_values(df)
            df = self.optimize_data_types(df)

            encoding_report = None
            if apply_encoding and len(df.columns) > 1:
                logger.info("🤖 Starting automated encoding...")
                feature_types = self.detect_feature_types(df, target_column)
                self.feature_types = feature_types

                features_before = df.shape[1]
                df = self.encode_features(df, feature_types, target_column, is_training=True)
                features_after = df.shape[1]

                target_encoded = False
                target_encoding_details = {}
                if target_column and target_column in df.columns:
                    df[target_column] = self.encode_target(df[target_column], is_training=True)
                    target_encoded = True

                encoding_report = EncodingReport(
                    features_encoded=feature_types,
                    target_encoded=target_encoded,
                    target_encoding_details=target_encoding_details,
                    encoding_steps=self.encoding_steps,
                    total_features_before=features_before,
                    total_features_after=features_after
                )
                logger.info(f"✅ Encoding: {features_before} → {features_after} features")

            final_analysis = self.analyze_data_quality(df)
            final_shape = df.shape

            self.report = PreprocessingReport(
                original_shape=original_shape,
                final_shape=final_shape,
                missing_values_handled=analysis['missing_values'],
                duplicates_removed=original_shape[0] - final_shape[0],
                columns_transformed=list(df.columns),
                data_types_converted={col: str(dtype) for col, dtype in df.dtypes.items()},
                recommendations=recommendations,
                preprocessing_steps=self.preprocessing_steps,
                data_quality_score=final_analysis['quality_score'],
                encoding_report=encoding_report
            )

            logger.info(f"Preprocessing completed! Final shape: {final_shape}")
            return df, self.report

        except Exception as e:
            logger.error(f"Preprocessing failed: {str(e)}")
            raise

    # --- Keep the rest of your methods as-is ---
    def encode_features(self, df: pd.DataFrame, feature_types: Dict[str, FeatureTypeInfo],
                       target_column: str = None, is_training: bool = True) -> pd.DataFrame:
        df_encoded = df.copy()
        columns_list = list(df_encoded.columns)
        actual_target_column = target_column if target_column else columns_list[-1]

        target_data = df_encoded[actual_target_column].copy()
        df_features = df_encoded.drop(columns=[actual_target_column])

        for column, feature_info in feature_types.items():
            if column == actual_target_column:
                continue
            strategy = feature_info.encoding_strategy
            try:
                if strategy == "keep_as_is":
                    self.encoding_steps.append(f"✅ {column}: Kept as is (binary/numeric)")
                elif strategy == "label_encoding":
                    if is_training:
                        encoder = LabelEncoder()
                        df_features[column] = encoder.fit_transform(df_features[column].astype(str))
                        self.feature_encoders[column] = encoder
                    else:
                        if column in self.feature_encoders:
                            encoder = self.feature_encoders[column]
                            mask = df_features[column].astype(str).isin(encoder.classes_)
                            df_features.loc[mask, column] = encoder.transform(df_features.loc[mask, column].astype(str))
                            df_features.loc[~mask, column] = -1
                            df_features[column] = df_features[column].astype(int)
                    self.encoding_steps.append(f"🏷️ {column}: Label Encoding ({feature_info.unique_count} values)")
                elif strategy == "one_hot_encoding":
                    if is_training:
                        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                        encoded_data = encoder.fit_transform(df_features[[column]])
                        feature_names = [f"{column}_{cat}" for cat in encoder.categories_[0]]
                        encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=df_features.index)
                        df_features = df_features.drop(columns=[column])
                        df_features = pd.concat([df_features, encoded_df], axis=1)
                        self.feature_encoders[column] = encoder
                        feature_info.encoding_details = {"feature_names": feature_names}
                    else:
                        if column in self.feature_encoders:
                            encoder = self.feature_encoders[column]
                            encoded_data = encoder.transform(df_features[[column]])
                            feature_names = feature_info.encoding_details.get("feature_names", [])
                            encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=df_features.index)
                            df_features = df_features.drop(columns=[column])
                            df_features = pd.concat([df_features, encoded_df], axis=1)
                    self.encoding_steps.append(f"🔄 {column}: One-Hot → {len(feature_info.encoding_details.get('feature_names', []))} cols")
                elif strategy == "ordinal_encoding":
                    if is_training:
                        encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                        df_features[column] = encoder.fit_transform(df_features[[column]]).astype(int)
                        self.feature_encoders[column] = encoder
                    else:
                        if column in self.feature_encoders:
                            encoder = self.feature_encoders[column]
                            df_features[column] = encoder.transform(df_features[[column]]).astype(int)
                    self.encoding_steps.append(f"📊 {column}: Ordinal Encoding")
                elif strategy == "binary_encoding":
                    if is_training:
                        encoder = BinaryEncoder(cols=[column], handle_unknown='return_nan')
                        df_features = encoder.fit_transform(df_features)
                        self.feature_encoders[column] = encoder
                        new_cols = [c for c in df_features.columns if c.startswith(f"{column}_")]
                        feature_info.encoding_details = {"feature_names": new_cols}
                    else:
                        if column in self.feature_encoders:
                            df_features = self.feature_encoders[column].transform(df_features)
                    self.encoding_steps.append(f"🔢 {column}: Binary Encoding")
                elif strategy == "target_encoding":
                    if is_training and target_data is not None:
                        encoder = TargetEncoder(cols=[column], handle_unknown='return_nan')
                        df_features[column] = encoder.fit_transform(df_features[column], target_data)
                        self.feature_encoders[column] = encoder
                        feature_info.encoding_details = {"requires_target": True}
                        self.encoding_steps.append(f"🎯 {column}: Target Encoding (high-card)")
                    else:
                        if is_training:
                            encoder = BinaryEncoder(cols=[column], handle_unknown='return_nan')
                            df_features = encoder.fit_transform(df_features)
                            self.feature_encoders[column] = encoder
                        else:
                            if column in self.feature_encoders:
                                df_features = self.feature_encoders[column].transform(df_features)
                        self.encoding_steps.append(f"🔢 {column}: Binary Encoding (fallback)")
            except Exception as e:
                logger.warning(f"Failed to encode {column}: {str(e)}")

        if actual_target_column in feature_types:
            target_info = feature_types[actual_target_column]
            if target_info.encoding_strategy == "label_encoding":
                if is_training:
                    encoder = LabelEncoder()
                    target_data = pd.Series(encoder.fit_transform(target_data.astype(str)),
                                            index=target_data.index, name=actual_target_column)
                    self.feature_encoders[actual_target_column] = encoder
                else:
                    if actual_target_column in self.feature_encoders:
                        encoder = self.feature_encoders[actual_target_column]
                        mask = target_data.astype(str).isin(encoder.classes_)
                        encoded_vals = np.where(mask, encoder.transform(target_data.astype(str)), -1)
                        target_data = pd.Series(encoded_vals, index=target_data.index, name=actual_target_column)
                self.encoding_steps.append(f"🏷️ {actual_target_column}: Label Encoding - TARGET")

        df_final = pd.concat([df_features, target_data], axis=1)
        if actual_target_column != df_final.columns[-1]:
            cols = [c for c in df_final.columns if c != actual_target_column] + [actual_target_column]
            df_final = df_final[cols]

        self.encoding_steps.append(f"✅ Target column '{actual_target_column}' at end")
        return df_final

    def encode_target(self, target_series: pd.Series, is_training: bool = True) -> pd.Series:
        if target_series.dtype in ['object', 'category']:
            if is_training:
                self.target_encoder = LabelEncoder()
                encoded_target = self.target_encoder.fit_transform(target_series.astype(str))
                self.encoding_steps.append(f"🎯 Target: Label Encoding ({target_series.nunique()} classes)")
                return pd.Series(encoded_target, index=target_series.index)
            else:
                if self.target_encoder:
                    mask = target_series.astype(str).isin(self.target_encoder.classes_)
                    encoded_target = np.where(mask, self.target_encoder.transform(target_series.astype(str)), -1)
                    return pd.Series(encoded_target, index=target_series.index)
                else:
                    return target_series
        else:
            self.encoding_steps.append("🎯 Target: Already numeric")
            return target_series

    def analyze_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        analysis = {
            'shape': df.shape,
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'duplicates': df.duplicated().sum(),
            'data_types': df.dtypes.to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'unique_values': {col: df[col].nunique() for col in df.columns},
            'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,
        }
        missing_penalty = sum(analysis['missing_percentage'].values()) / len(df.columns)
        duplicate_penalty = (analysis['duplicates'] / len(df)) * 100
        analysis['quality_score'] = max(0, 100 - missing_penalty - duplicate_penalty)
        return analysis

    def _get_default_recommendations(self, analysis: Dict[str, Any]) -> List[str]:
        recommendations = []
        if analysis['duplicates'] > 0:
            recommendations.append(f"1. Remove {analysis['duplicates']} duplicate rows")
        high_missing = [col for col, pct in analysis['missing_percentage'].items() if pct > 50]
        if high_missing:
            recommendations.append(f"2. Consider dropping columns with >50% missing: {high_missing}")
        if len(analysis['categorical_columns']) > 0:
            recommendations.append(f"3. Apply encoding for categorical columns: {analysis['categorical_columns']}")
        return recommendations[:10]

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        df_processed = df.copy()
        initial_rows = len(df_processed)
        total_missing = df_processed.isnull().sum().sum()
        if total_missing == 0:
            self.preprocessing_steps.append("✅ No missing values found")
            return df_processed

        for column in df_processed.columns:
            missing_pct = df_processed[column].isnull().sum() / len(df_processed) * 100
            if missing_pct == 0:
                continue
            elif missing_pct > 65:
                df_processed = df_processed.drop(columns=[column])
                self.preprocessing_steps.append(f"Dropped column '{column}' ({missing_pct:.1f}% missing)")
            elif missing_pct > 40:
                df_processed[f'{column}_was_missing'] = df_processed[column].isnull().astype(int)
                if df_processed[column].dtype in ['object', 'category']:
                    df_processed[column].fillna('Unknown_Missing', inplace=True)
                else:
                    df_processed[column].fillna(df_processed[column].median(), inplace=True)
                self.preprocessing_steps.append(f"Indicator + fill for '{column}' ({missing_pct:.1f}% missing)")
            elif missing_pct > 20:
                if df_processed[column].dtype in ['object', 'category']:
                    df_processed[column].fillna('Other_Missing', inplace=True)
                else:
                    df_processed[column].fillna(df_processed[column].median(), inplace=True)
                self.preprocessing_steps.append(f"Filled '{column}' ({missing_pct:.1f}% missing)")
            else:
                if df_processed[column].dtype in ['object', 'category']:
                    fill_val = df_processed[column].mode()[0] if not df_processed[column].mode().empty else 'Unknown'
                    df_processed[column].fillna(fill_val, inplace=True)
                else:
                    df_processed[column].fillna(df_processed[column].median(), inplace=True)
                self.preprocessing_steps.append(f"Filled '{column}' ({missing_pct:.1f}% missing)")

        remaining = df_processed.isnull().sum().sum()
        if remaining > 0:
            df_processed.fillna(0, inplace=True)
            self.preprocessing_steps.append(f"Final cleanup: filled {remaining} remaining NaNs with 0")

        return df_processed

    def handle_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        initial_rows = len(df)
        df_processed = df.drop_duplicates()
        removed = initial_rows - len(df_processed)
        if removed > 0:
            self.preprocessing_steps.append(f"Removed {removed} duplicate rows")
        return df_processed

    def save_processed_data(self, df: pd.DataFrame, output_path: str):
        try:
            ext = os.path.splitext(output_path)[1].lower()
            if ext == '.csv':
                df.to_csv(output_path, index=False)
            elif ext in ['.xlsx', '.xls']:
                df.to_excel(output_path, index=False)
            else:
                df.to_csv(output_path + '.csv', index=False)
            logger.info(f"Saved: {output_path}")
        except Exception as e:
            logger.error(f"Save error: {str(e)}")
            raise

    def print_report(self):
        if not self.report:
            print("No report available.")
            return
        print("\n" + "="*80)
        print("📊 INTELLIGENT DATA PREPROCESSING REPORT")
        print("="*80)
        print(f"Original Shape: {self.report.original_shape}")
        print(f"Final Shape: {self.report.final_shape}")
        for i, step in enumerate(self.report.preprocessing_steps, 1):
            print(f" {i}. {step}")
        if self.report.encoding_report:
            print(f"\nEncoding Steps:")
            for step in self.report.encoding_report.encoding_steps:
                print(f" • {step}")
        print(f"\nRecommendations:")
        for rec in self.report.recommendations:
            print(f" • {rec}")
        print("="*80)

    def process_single_folder(self, input_folder: str, output_folder: str = "preprocessing-of-Dataset", 
                             target_column: str = None, apply_encoding: bool = True) -> BatchProcessingReport:
        """
        Process all CSV files from a single input folder and save preprocessed files to output folder.
        
        Args:
            input_folder: Path to folder containing CSV files to process
            output_folder: Path to folder where preprocessed files will be saved (default: "preprocessing-of-Dataset")
            target_column: Name of target column for encoding
            apply_encoding: Whether to apply feature encoding
            
        Returns:
            BatchProcessingReport: Report containing processing statistics
        """
        if not os.path.exists(input_folder):
            raise FileNotFoundError(f"Input folder not found: {input_folder}")
        
        # Create output folder if it doesn't exist
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
            logger.info(f"Created output folder: {output_folder}")
        
        # Get all CSV files from input folder
        csv_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.csv')]
        
        if not csv_files:
            logger.warning(f"No CSV files found in {input_folder}")
            return BatchProcessingReport(0, 0, [], {})
        
        batch_report = BatchProcessingReport(len(csv_files), 0, [], {})
        
        logger.info(f"Found {len(csv_files)} CSV files to process")
        
        for csv_file in csv_files:
            file_path = os.path.join(input_folder, csv_file)
            # Keep original filename (without _cleaned suffix)
            output_path = os.path.join(output_folder, csv_file)
            
            try:
                logger.info(f"Processing: {csv_file}")
                
                # Reset encoders for each file to ensure independence
                self.feature_encoders = {}
                self.target_encoder = None
                
                # Load the data first to check available columns
                df_temp = self.load_data(file_path)
                
                # Determine target column for this specific dataset
                dataset_target_column = self.get_target_column_for_dataset(file_path, df_temp)
                # If no special target column is defined, it will use the provided target_column parameter or default to last column
                final_target_column = dataset_target_column if dataset_target_column else target_column
                
                # Process the data
                processed_df, report = self.preprocess_data(file_path, final_target_column, apply_encoding)
                
                # Save processed data with original filename
                self.save_processed_data(processed_df, output_path)
                
                # Update batch report
                batch_report.processing_details[csv_file] = {
                    'status': 'success',
                    'original_shape': report.original_shape,
                    'final_shape': report.final_shape,
                    'quality_score': report.data_quality_score,
                    'output_path': output_path
                }
                batch_report.processed_successfully += 1
                
                logger.info(f"✅ Successfully processed: {csv_file} -> {output_path}")
                
            except Exception as e:
                error_msg = f"{csv_file}: {str(e)}"
                batch_report.failed_folders.append(error_msg)
                logger.error(f"❌ Failed to process {csv_file}: {str(e)}")
        
        return batch_report

# --- 🚀 Main Execution ---
if __name__ == "__main__":
    agent = IntelligentDataPreprocessor()
    
    # Specify the input folder containing CSV files
    INPUT_FOLDER = r"Old_New_Dataset"
    
    # Specify the output folder where preprocessed files will be saved
    OUTPUT_FOLDER = r"preprocessing-of-Dataset"
    
    try:
        logger.info(f"Starting single folder processing...")
        logger.info(f"Input folder: {INPUT_FOLDER}")
        logger.info(f"Output folder: {OUTPUT_FOLDER}")
        
        batch_report = agent.process_single_folder(
            input_folder=INPUT_FOLDER,
            output_folder=OUTPUT_FOLDER,
            apply_encoding=True
        )
        
        print("\n" + "="*80)
        print("📊 BATCH PROCESSING SUMMARY")
        print("="*80)
        print(f"Total CSV files found: {batch_report.total_folders}")
        print(f"Successfully processed: {batch_report.processed_successfully}")
        print(f"Failed: {len(batch_report.failed_folders)}")
        
        if batch_report.failed_folders:
            print(f"\nFailed files:")
            for failure in batch_report.failed_folders:
                print(f" ❌ {failure}")
        
        if batch_report.processed_successfully > 0:
            print(f"\nSuccessfully processed files:")
            for filename, details in batch_report.processing_details.items():
                if details['status'] == 'success':
                    print(f" ✅ {filename} -> {details['output_path']}")
                    print(f"    Shape: {details['original_shape']} -> {details['final_shape']}")
                    print(f"    Quality Score: {details['quality_score']:.1f}/100")
        
        print("="*80)
        print(f"✅ Processing complete! {batch_report.processed_successfully} files preprocessed.")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        logger.error(f"Main execution failed: {str(e)}")