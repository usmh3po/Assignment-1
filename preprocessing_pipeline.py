"""
Preprocessing Pipeline for Airbnb Price Classification
This module creates a reusable preprocessing pipeline that handles:
- Missing value imputation (numerical and categorical)
- One-hot encoding for categorical features
- Standard scaling for numerical features
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.ion()  # Turn on interactive mode for displaying plots


class ProbabilisticCategoricalImputer():
    """
    Custom imputer that fills missing categorical values using 
    probabilistic random sampling based on the distribution of existing values.
    """
    
    def __init__(self):
        self.distributions_ = {}
    
    def fit(self, X, y=None):
        """Learn the distribution of each categorical column."""
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        
        for col_idx, col_name in enumerate(X_df.columns):
            # Get value counts and normalize to get probabilities
            value_counts = X_df.iloc[:, col_idx].value_counts(normalize=True)
            self.distributions_[col_idx] = {
                'categories': value_counts.index.tolist(),
                'probabilities': value_counts.values
            }
        
        return self
    
    def transform(self, X):
        """Fill missing values using the learned distributions."""
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        
        for col_idx, col_name in enumerate(X_df.columns):
            if col_idx in self.distributions_:
                missing_mask = X_df.iloc[:, col_idx].isnull()
                
                if missing_mask.any():
                    dist = self.distributions_[col_idx]
                    n_missing = missing_mask.sum()
                    
                    # Sample from the learned distribution
                    imputed_values = np.random.choice(
                        dist['categories'],
                        size=n_missing,
                        p=dist['probabilities']
                    )
                    
                    X_df.loc[missing_mask, X_df.columns[col_idx]] = imputed_values
        
        return X_df


class PreprocessingPipeline:
    """
    Main preprocessing pipeline class that handles all data preprocessing steps.
    """
    
    def __init__(self):
        self.numerical_cols = ['minimum_nights', 'amenity_score', 'number_of_reviews', 'availability_365']
        self.categorical_cols = ['neighbourhood_group', 'room_type']
        self.target_col = 'price_class'
        self.pipeline = None
        self.feature_names_ = None
        
    def build_pipeline(self):
        """Build the complete preprocessing pipeline."""
        
        # Numerical pipeline: Impute with mean, then scale
        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical pipeline: Probabilistic imputation, then one-hot encoding
        categorical_pipeline = Pipeline([
            ('imputer', ProbabilisticCategoricalImputer()),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine both pipelines
        self.pipeline = ColumnTransformer([
            ('numerical', numerical_pipeline, self.numerical_cols),
            ('categorical', categorical_pipeline, self.categorical_cols)
        ])
        
        return self.pipeline
    
    def fit(self, df):
        """
        Fit the pipeline on training data.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Training dataframe with all features and target
            
        Returns:
        --------
        self : PreprocessingPipeline
        """
        if self.pipeline is None:
            self.build_pipeline()
        
        # Separate features and target
        X = df[self.numerical_cols + self.categorical_cols]
        
        # Fit the pipeline
        self.pipeline.fit(X)
        
        # Store feature names for later use
        self._extract_feature_names()
        
        print("Pipeline fitted successfully!")
        print(f"Number of features after transformation: {len(self.feature_names_)}")
        
        return self
    
    def transform(self, df):
        """
        Transform data using the fitted pipeline.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Dataframe to transform
            
        Returns:
        --------
        X_transformed : pandas.DataFrame
            Transformed features
        y : pandas.Series or None
            Target variable if present in df
        """
        if self.pipeline is None:
            raise ValueError("Pipeline not fitted yet. Call fit() first.")
        
        # Separate features and target
        X = df[self.numerical_cols + self.categorical_cols]
        y = df[self.target_col] if self.target_col in df.columns else None
        
        # Transform features
        X_transformed = self.pipeline.transform(X)
        
        # Convert to DataFrame with proper column names
        X_transformed_df = pd.DataFrame(
            X_transformed,
            columns=self.feature_names_,
            index=df.index
        )
        
        return X_transformed_df, y
    
    def fit_transform(self, df):
        """
        Fit the pipeline and transform the data.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Training dataframe
            
        Returns:
        --------
        X_transformed : pandas.DataFrame
            Transformed features
        y : pandas.Series
            Target variable
        """
        self.fit(df)
        return self.transform(df)
    
    def _extract_feature_names(self):
        """Extract feature names after transformation."""
        # Get numerical feature names (same as input)
        numerical_features = self.numerical_cols
        
        # Get one-hot encoded feature names
        categorical_transformer = self.pipeline.named_transformers_['categorical']
        onehot_encoder = categorical_transformer.named_steps['onehot']
        categorical_features = onehot_encoder.get_feature_names_out(self.categorical_cols).tolist()
        
        # Combine all feature names
        self.feature_names_ = numerical_features + categorical_features
    
    def save(self, filepath='preprocessing_pipeline.pkl'):
        """
        Save the fitted pipeline to disk.
        
        Parameters:
        -----------
        filepath : str
            Path where to save the pipeline
        """
        if self.pipeline is None:
            raise ValueError("Pipeline not fitted yet. Call fit() first.")
        
        pipeline_data = {
            'pipeline': self.pipeline,
            'feature_names': self.feature_names_,
            'numerical_cols': self.numerical_cols,
            'categorical_cols': self.categorical_cols,
            'target_col': self.target_col
        }
        
        joblib.dump(pipeline_data, filepath)
        print(f"Pipeline saved to {filepath}")
    
    @staticmethod
    def load(filepath='preprocessing_pipeline.pkl'):
        """
        Load a fitted pipeline from disk.
        
        Parameters:
        -----------
        filepath : str
            Path to the saved pipeline
            
        Returns:
        --------
        pipeline : PreprocessingPipeline
            Loaded pipeline object
        """
        pipeline_data = joblib.load(filepath)
        
        # Create new instance and restore saved data
        instance = PreprocessingPipeline()
        instance.pipeline = pipeline_data['pipeline']
        instance.feature_names_ = pipeline_data['feature_names']
        instance.numerical_cols = pipeline_data['numerical_cols']
        instance.categorical_cols = pipeline_data['categorical_cols']
        instance.target_col = pipeline_data['target_col']
        
        print(f"Pipeline loaded from {filepath}")
        return instance
    
    def get_feature_names(self):
        """Return the feature names after transformation."""
        return self.feature_names_


def main():
    """
    Part A: Data Preprocessing and Exploratory Analysis
    Complete analysis of the Airbnb NYC dataset with detailed answers to all questions.
    """
    
    print("="*80)
    print("QUESTION 1: FEEDFORWARD NEURAL NETWORKS USING TABULAR DATA")
    print("Part A: Data Preprocessing and Exploratory Analysis")
    print("="*80)
    
    # Load training data
    print("\nLoading training data...")
    train_df = pd.read_csv('train.csv')
    
    # ============================================================================
    # 1. Dataset Structure Description
    # ============================================================================
    print("\n" + "="*80)
    print("Question 1.1: Dataset Structure")
    print("="*80)
    
    print(f"\nNumber of samples (rows): {train_df.shape[0]}")
    print(f"Number of features (columns): {train_df.shape[1]}")
    print(f"\nNote: Total features = {train_df.shape[1] - 1} input features + 1 target variable")
    
    print("\nData types and non-null counts:")
    print("-" * 80)
    train_df.info()
    
    print("\nFeature Summary:")
    print("-" * 80)
    print("Categorical Features:")
    print("  1. neighbourhood_group - NYC borough (categorical)")
    print("  2. room_type - Type of accommodation (categorical)")
    print("\nNumerical Features:")
    print("  3. minimum_nights - Minimum nights required for booking (numeric)")
    print("  4. amenity_score - Listing amenity/quality score (numeric)")
    print("  5. number_of_reviews - Total number of reviews (numeric)")
    print("  6. availability_365 - Number of available days in the next year (numeric)")
    print("\nTarget Variable:")
    print("  7. price_class - Price category label {0=Budget, 1=Moderate, 2=Premium, 3=Luxury}")
    
    # ============================================================================
    # 2. Missing Values Analysis
    # ============================================================================
    print("\n" + "="*80)
    print("Question 1.2: Missing Values Analysis and Handling Strategy")
    print("="*80)
    
    missing_values = train_df.isnull().sum()
    percentage_missing = (train_df.isnull().sum() / train_df.shape[0]) * 100
    
    missing_info_df = pd.DataFrame({
        'Missing Values': missing_values,
        'Percentage (%)': percentage_missing
    })
    
    print("\nMissing Values Information:")
    print("-" * 80)
    print(missing_info_df[missing_info_df['Missing Values'] > 0].sort_values(by='Missing Values', ascending=False))
    
    print("\n\nMissing Data Handling Strategy:")
    print("-" * 80)
    print("\n1. NUMERICAL FEATURES (Mean Imputation):")
    print("   Features: minimum_nights, amenity_score, number_of_reviews, availability_365")
    print("   Strategy: Fill missing values with the mean of the respective column")
    print("\n   Justification:")
    print("   - Mean imputation preserves the central tendency of the distribution")
    print("   - Mean is less sensitive to outliers compared to removing rows entirely")
    
    print("\n2. CATEGORICAL FEATURES (Probabilistic Random Sampling):")
    print("   Features: neighbourhood_group, room_type")
    print("   Strategy: Fill missing values using probabilistic random sampling based on")
    print("             the distribution of existing values")
    print("\n   Justification:")
    print("   - Preserves the original distribution of categories")
    print("   - Prevents bias towards majority class")
    print("   - Reflects the actual likelihood of each category")
    
    # ============================================================================
    # 3. Class Distribution Analysis
    # ============================================================================
    print("\n" + "="*80)
    print("Question 1.3: Target Variable Class Distribution")
    print("="*80)
    
    class_distribution = train_df['price_class'].value_counts().sort_index()
    class_percentages = (class_distribution / len(train_df) * 100).round(2)
    
    print("\nClass Distribution:")
    print("-" * 80)
    for class_label in sorted(class_distribution.index):
        count = class_distribution[class_label]
        percentage = class_percentages[class_label]
        class_name = ['Budget', 'Moderate', 'Premium', 'Luxury'][class_label]
        print(f"Class {class_label} ({class_name:8s}): {count:5d} samples ({percentage:5.2f}%)")
    
    print("\nTotal samples:", len(train_df))
    
    print("\n\nClass Imbalance Analysis:")
    print("-" * 80)
    print("OBSERVATION: There is SIGNIFICANT class imbalance in the dataset.")
    print("\nImbalance Characteristics:")
    print(f"  - Majority Class (Class 1 - Moderate): {class_distribution[1]:5d} samples ({class_percentages[1]:5.2f}%)")
    print(f"  - Second Largest (Class 2 - Premium):  {class_distribution[2]:5d} samples ({class_percentages[2]:5.2f}%)")
    print(f"  - Third Largest (Class 0 - Budget):    {class_distribution[0]:5d} samples ({class_percentages[0]:5.2f}%)")
    print(f"  - Minority Class (Class 3 - Luxury):    {class_distribution[3]:5d} samples ({class_percentages[3]:5.2f}%)")
    
    print("\n  Imbalance Ratio:")
    print(f"  - Majority to Minority ratio: {class_distribution[1] / class_distribution[3]:.2f}:1")
    print(f"  - Class 1 is {class_distribution[1] / class_distribution[3]:.2f}x larger than Class 3")
    
    print("\n\nIMPLICATIONS FOR MODEL TRAINING:")
    print("  1. Model may be biased toward predicting Class 1 (Moderate)")
    print("  2. Poor performance expected on Class 3 (Luxury) due to limited samples")
    print("  3. May need to use: Class weights during training")
    print("  4. Evaluation metrics:")
    print("     - Accuracy alone will be misleading")
    print("     - Use F1-score, Precision, Recall per class")
    print("     - Use confusion matrix for detailed analysis")
    
    # ============================================================================
    # 4. Categorical Encoding
    # ============================================================================
    print("\n" + "="*80)
    print("Question 1.4: Categorical Variable Encoding")
    print("="*80)
    
    categorical_cols = train_df.select_dtypes(include=['object', 'str']).columns.tolist()
    print(f"\nIdentified categorical columns: {categorical_cols}")
    
    print("\nEncoding Strategy: ONE-HOT ENCODING")
    print("-" * 80)
    
    for col in categorical_cols:
        unique_values = train_df[col].dropna().unique()
        print(f"\n{col}:")
        print(f"  Unique categories: {len(unique_values)}")
        print(f"  Categories: {sorted(unique_values)}")
    
    print("\n\nJUSTIFICATION for One-Hot Encoding:")
    print("-" * 80)
    print("1. NO ORDINAL RELATIONSHIP:")
    print("   - neighbourhood_group: Bronx, Brooklyn, Manhattan, Queens, Staten Island")
    print("     -> No inherent ordering among NYC boroughs")
    print("   - room_type: Entire home/apt, Private room, Shared room")
    print("     -> No numerical relationship between room types")
    
    
    print("\n2. NEURAL NETWORK COMPATIBILITY:")
    print("   - Neural networks work well with binary features")
    print("   - Each binary feature can be learned independently")
    
    print("\n3. INTERPRETABILITY:")
    print("   - Clear feature importance: each borough/room type has its own weight")
    print("   - Easy to understand model decisions")
    
    print("\nAlternatives NOT chosen:")
    print("  Label Encoding - Implies false ordering")
    print("  Target Encoding - Risk of data leakage, overfitting to training set")
    
    # ============================================================================
    # 5. Feature Normalization
    # ============================================================================
    print("\n" + "="*80)
    print("Question 1.5: Numerical Feature Normalization")
    print("="*80)
    
    numerical_cols = ['minimum_nights', 'amenity_score', 'number_of_reviews', 'availability_365']
    
    print("\nNormalization Method: STANDARDIZATION (Z-score normalization)")
    print("-" * 80)
    print("Formula: z = (x - mu) / sigma")
    print("  where mu = mean, sigma = standard deviation")
    
    
    print("\n\nJUSTIFICATION for StandardScaler:")
    print("-" * 80)
    print("1. DIFFERENT SCALES PROBLEM:")
    print("   - minimum_nights: range ~[1, 1250]")
    print("   - amenity_score: range ~[0, 100]")
    print("   - number_of_reviews: range ~[0, 629]")
    print("   - availability_365: range ~[0, 365]")
    print("   -> Without scaling, features with larger ranges dominate the learning")
    
    print("\n2. STANDARDIZATION vs MIN-MAX SCALING:")
    print("   + StandardScaler chosen because:")
    print("     - Less sensitive to outliers")
    print("     - Preserves the shape of the original distribution")
    print("     - Handles new data better (test set values can exceed [0,1] range)")
    
    print("\n4. CONSISTENCY ACROSS TRAIN/TEST:")
    print("   - Scaler fitted ONLY on training data")
    print("   - Same transformation applied to test data")
    
    # Now perform the actual preprocessing
    print("\n" + "="*80)
    print("PERFORMING DATA PREPROCESSING")
    print("="*80)
    
    # Create and fit pipeline
    preprocessor = PreprocessingPipeline()
    X_train, y_train = preprocessor.fit_transform(train_df)
    
    print("\nAfter Normalization - Feature Statistics:")
    print("-" * 80)
    print(X_train[numerical_cols].describe())
    print("\nNote: Mean ~= 0, Std ~= 1 for all numerical features (standardized)")
    
    # ============================================================================
    # 6. Feature-Target Relationships
    # ============================================================================
    print("\n" + "="*80)
    print("Question 1.6: Feature-Target Relationship Analysis")
    print("="*80)
    
    print("\nA. NUMERICAL FEATURES vs PRICE CLASS:")
    print("-" * 80)
    
    # Calculate statistics per class for numerical features
    for feature in numerical_cols:
        print(f"\n{feature}:")
        print("  " + "-" * 70)
        class_stats = train_df.groupby('price_class')[feature].agg(['mean', 'median', 'std'])
        for class_label in sorted(train_df['price_class'].unique()):
            class_name = ['Budget', 'Moderate', 'Premium', 'Luxury'][class_label]
            stats = class_stats.loc[class_label]
            print(f"  Class {class_label} ({class_name:8s}): Mean={stats['mean']:7.2f}, "
                  f"Median={stats['median']:7.2f}, Std={stats['std']:7.2f}")
    
    # ============================================================================
    # VISUALIZATIONS: Numerical Features vs Target
    # ============================================================================
    print("\n\nGENERATING VISUALIZATIONS...")
    print("-" * 80)
    
    class_labels = {0: 'Budget', 1: 'Moderate', 2: 'Premium', 3: 'Luxury'}
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
    
    # Create violin plots for distribution shape visualization
    print("\n1. VIOLIN PLOTS: Distribution Shape of Numerical Features by Price Class")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Distribution Shape of Numerical Features by Price Class', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    for idx, feature in enumerate(numerical_cols):
        ax = axes[idx // 2, idx % 2]
        
        # Create violin plot with hue parameter to avoid deprecation warning
        sns.violinplot(data=train_df, x='price_class', y=feature, ax=ax,
                      hue='price_class', palette=colors, inner='quartile', legend=False)
        
        ax.set_title(f'{feature.replace("_", " ").title()}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Price Class', fontsize=10)
        ax.set_ylabel(feature.replace("_", " ").title(), fontsize=10)
        
        # Fix tick labels properly by setting both ticks and labels
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(['Budget\n(0)', 'Moderate\n(1)', 'Premium\n(2)', 'Luxury\n(3)'])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(10)  # Display for 2 seconds
    print("   [DISPLAYED] Violin plots showing distribution shapes")
    plt.close()
    
    print("\n\nKEY OBSERVATIONS:")
    print("  1. amenity_score shows STRONG positive correlation with price_class")
    print("     - Budget listings: Lower amenity scores")
    print("     - Luxury listings: Higher amenity scores")
    print("     -> This is the MOST INFLUENTIAL numerical feature")
    
    print("\n  2. minimum_nights shows some variation across classes")
    print("     - May have non-linear relationship with price")
    
    print("\n  3. number_of_reviews varies but less predictive")
    print("     - Popular listings exist across all price ranges")
    
    print("\n  4. availability_365 shows moderate correlation")
    print("     - May indicate listing strategy")
    
    print("\n\nB. CATEGORICAL FEATURES vs PRICE CLASS:")
    print("-" * 80)
    
    # Analyze neighbourhood_group
    print("\nneighbourhood_group distribution by price_class:")
    print("  " + "-" * 70)
    neighbourhood_price = pd.crosstab(train_df['neighbourhood_group'], 
                                      train_df['price_class'], 
                                      normalize='index') * 100
    print(neighbourhood_price.round(2))
    
    print("\n  KEY OBSERVATIONS:")
    print("  - Manhattan has higher proportion of Premium/Luxury listings")
    print("  - Brooklyn and Queens have more Budget/Moderate listings")
    print("  - neighbourhood_group is a STRONG PREDICTOR")
    
    # Analyze room_type
    print("\nroom_type distribution by price_class:")
    print("  " + "-" * 70)
    room_price = pd.crosstab(train_df['room_type'], 
                             train_df['price_class'], 
                             normalize='index') * 100
    print(room_price.round(2))
    
    print("\n  KEY OBSERVATIONS:")
    print("  - Entire home/apt: Higher proportion of Premium/Luxury")
    print("  - Shared rooms: Mostly Budget/Moderate")
    print("  - room_type is a STRONG PREDICTOR")
    
    # ============================================================================
    # VISUALIZATIONS: Categorical Features vs Target
    # ============================================================================
    print("\n2. BAR CHARTS: Raw Counts for Categorical Features by Price Class")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('Categorical Features - Raw Counts by Price Class', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: Neighbourhood Group counts with grouped bars
    neighbourhood_counts = pd.crosstab(train_df['neighbourhood_group'], 
                                      train_df['price_class'])
    
    x_pos_neigh = np.arange(len(neighbourhood_counts.index))
    width = 0.2
    
    for i, class_val in enumerate(sorted(train_df['price_class'].unique())):
        counts = neighbourhood_counts[class_val].values
        ax1.bar(x_pos_neigh + i * width, counts, width,
               label=class_labels[class_val], color=colors[class_val], alpha=0.8,
               edgecolor='black', linewidth=0.5)
    
    ax1.set_title('Neighbourhood Group Raw Counts', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Neighbourhood Group', fontsize=11)
    ax1.set_ylabel('Count', fontsize=11)
    ax1.set_xticks(x_pos_neigh + width * 1.5)
    ax1.set_xticklabels(neighbourhood_counts.index, rotation=45, ha='right')
    ax1.legend(title='Price Class', loc='upper right')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Plot 2: Room Type counts with grouped bars
    room_counts = pd.crosstab(train_df['room_type'], 
                             train_df['price_class'])
    
    x_pos_room = np.arange(len(room_counts.index))
    
    for i, class_val in enumerate(sorted(train_df['price_class'].unique())):
        counts = room_counts[class_val].values
        ax2.bar(x_pos_room + i * width, counts, width,
               label=class_labels[class_val], color=colors[class_val], alpha=0.8,
               edgecolor='black', linewidth=0.5)
    
    ax2.set_title('Room Type Raw Counts', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Room Type', fontsize=11)
    ax2.set_ylabel('Count', fontsize=11)
    ax2.set_xticks(x_pos_room + width * 1.5)
    ax2.set_xticklabels(room_counts.index, rotation=45, ha='right')
    ax2.legend(title='Price Class', loc='upper right')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(10)  # Display for 2 seconds
    print("   [DISPLAYED] Bar charts showing raw counts for categorical features")
    plt.close()
    
    # ============================================================================
    # 7. Correlation Analysis (AFTER PREPROCESSING - includes ALL features)
    # ============================================================================
    print("\n" + "="*80)
    print("Question 1.7: Correlation Matrix Analysis")
    print("="*80)
    print("\nNOTE: Correlation analysis performed on PREPROCESSED data")
    print("      Includes ALL features: 4 numerical (scaled) + 8 one-hot encoded + target")
    
    # Combine X_train with y_train for correlation analysis
    X_train_with_target = X_train.copy()
    X_train_with_target['price_class'] = y_train.values
    
    # Calculate correlation matrix for ALL features including target
    correlation_data = X_train_with_target.corr()
    
    print("\n\nFull Correlation Matrix (All 12 Features + Target):")
    print("-" * 80)
    print("Matrix size: {} x {}".format(correlation_data.shape[0], correlation_data.shape[1]))
    print("\nTop portion of correlation matrix:")
    print(correlation_data.iloc[:6, :6].round(3))
    print("\n... (showing first 6x6 block of full 13x13 matrix)")
    
    print("\n\nHIGHLY CORRELATED FEATURE PAIRS (|correlation| > 0.3):")
    print("-" * 80)
    
    # Find high correlations (excluding diagonal and duplicates)
    high_corr_pairs = []
    for i in range(len(correlation_data.columns)):
        for j in range(i+1, len(correlation_data.columns)):
            corr_value = correlation_data.iloc[i, j]
            if abs(corr_value) > 0.3:  # Threshold for "high" correlation
                high_corr_pairs.append((correlation_data.columns[i], 
                                       correlation_data.columns[j], 
                                       corr_value))
    
    high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    
    if high_corr_pairs:
        print(f"Found {len(high_corr_pairs)} pairs with |correlation| > 0.3")
        print("\nTop 15 correlations:")
        for feat1, feat2, corr in high_corr_pairs[:15]:
            correlation_strength = "Strong" if abs(corr) > 0.5 else "Moderate"
            correlation_type = "positive" if corr > 0 else "negative"
            print(f"  {feat1:40s} <-> {feat2:40s}: {corr:6.3f} ({correlation_strength} {correlation_type})")
        if len(high_corr_pairs) > 15:
            print(f"\n  ... and {len(high_corr_pairs) - 15} more pairs")
    else:
        print("  No high correlations found (all < 0.3)")
    
    print("\n\nCorrelation with TARGET (price_class) - ALL 12 FEATURES:")
    print("-" * 80)
    target_correlations = correlation_data['price_class'].drop('price_class').sort_values(ascending=False)
    for i, (feature, corr) in enumerate(target_correlations.items(), 1):
        print(f"  {i:2d}. {feature:45s}: {corr:6.3f}")
    
    print("\n\nKEY INSIGHTS:")
    print("  1. amenity_score has the HIGHEST correlation with price_class")
    print("     -> Most important predictor among ALL features (numerical + categorical)")
    
    print("\n  2. Categorical features (one-hot encoded) show significant correlations:")
    print("     -> neighbourhood_group and room_type features are important predictors")
    print("     -> Manhattan, Entire home/apt show positive correlation (premium)")
    print("     -> Shared room shows negative correlation (budget)")
    
    print("\n  3. Expected negative correlations between one-hot encoded features:")
    print("     -> Normal behavior: if neighbourhood_group_Manhattan=1, others must be 0")
    print("     -> These are NOT multicollinearity issues")
    print("     -> Result of one-hot encoding, not problematic")
    
    print("\n  4. Low multicollinearity among ORIGINAL features:")
    print("     -> Numerical features are relatively independent")
    print("     -> Each original feature provides unique information")
    print("     -> No need for feature removal")
    
    # ============================================================================
    # VISUALIZATION: Correlation Matrix Heatmap (ALL FEATURES)
    # ============================================================================
    print("\n\n3. CORRELATION MATRIX HEATMAP: All Features + Target")
    
    fig, ax = plt.subplots(figsize=(18, 16))
    
    # Create heatmap for full correlation matrix with annotations
    mask = np.triu(np.ones_like(correlation_data, dtype=bool), k=1)
    sns.heatmap(correlation_data, annot=True, fmt='.2f', cmap='coolwarm',
               center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
               vmin=-1, vmax=1, ax=ax, mask=mask, annot_kws={"size": 8})
    
    ax.set_title('Correlation Matrix: All 12 Features + Target (13x13 - Lower Triangle)',
                fontsize=16, fontweight='bold', pad=20)
    
    # Rotate labels for better readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(10)  # Display for 10 seconds (more time to read values)
    print("   [DISPLAYED] Full correlation matrix heatmap (13x13) with values")
    print("   Note: Values shown with 2 decimal places")
    plt.close()
    
    print("\n" + "="*80)
    print("ALL VISUALIZATIONS DISPLAYED")
    print("="*80)
    print("\nGenerated Visualizations:")
    print("  1. Violin Plots - Distribution shape of numerical features by price class")
    print("  2. Bar Charts - Raw counts for categorical features by price class")
    print("  3. Correlation Heatmap - FULL feature correlation matrix (13x13)")
    print("     Includes: 4 numerical + 8 one-hot encoded + 1 target")
    
    # ============================================================================
    # 8. Feature Importance Summary
    # ============================================================================
    print("\n" + "="*80)
    print("Question 1.8: Most Influential Features for Prediction")
    print("="*80)
    
    print("\nBased on comprehensive analysis above, the expected feature importance ranking:")
    print("-" * 80)
    
    print("\nTIER 1 - HIGHLY INFLUENTIAL (Strong Predictors):")
    print("  1. amenity_score")
    print("     - Highest correlation with target (r = {:.3f})".format(target_correlations['amenity_score']))
    print("     - Clear differentiation across price classes")
    print("     - Logical relationship: better amenities -> higher price")
    
    print("\n  2. neighbourhood_group (one-hot encoded)")
    print("     - Strong geographic price variations")
    print("     - Manhattan associated with premium listings")
    print("     - Borough determines market segment")
    
    print("\n  3. room_type (one-hot encoded)")
    print("     - Entire homes command premium prices")
    print("     - Shared rooms mostly budget category")
    print("     - Clear price differentiation by type")
    
    print("\nTIER 2 - MODERATELY INFLUENTIAL:")
    print("  4. availability_365")
    print("     - Moderate correlation with price")
    print("     - Reflects listing strategy")
    
    print("\n  5. minimum_nights")
    print("     - Some variation across price classes")
    print("     - May indicate rental strategy")
    
    print("\nTIER 3 - LESS INFLUENTIAL:")
    print("  6. number_of_reviews")
    print("     - Weak correlation with price")
    print("     - Popularity != price category")
    print("     - More about listing age/visibility")
    
    print("\n\nSUSPICIOUSLY DOMINANT FEATURES:")
    print("-" * 80)
    print("WARNING: amenity_score may be suspiciously predictive")
    print("\nConcerns:")
    print("  1. Very high correlation with target (r = {:.3f})".format(target_correlations['amenity_score']))
    print("  2. Could be derived from price information (data leakage risk)")
    print("  3. May make the classification problem 'too easy'")
    
    print("\nRecommendation:")
    print("  - Train models WITH and WITHOUT amenity_score")
    print("  - Compare performance to assess true predictive power")
    print("  - If performance drops minimally without it -> confirms other features are informative")
    print("  - If performance drops drastically -> may indicate feature is too dominant")
    print("  - Check if amenity_score was computed using price data (data leakage)")
    
    print("\n\nNO OTHER UNUSUALLY PREDICTIVE FEATURES DETECTED:")
    print("  - Categorical features show expected patterns")
    print("  - Other numerical features have moderate, explainable correlations")
    print("  - No signs of data leakage in other features")
    
    # ============================================================================
    # Save processed data
    # ============================================================================
    print("\n" + "="*80)
    print("SAVING PREPROCESSING PIPELINE AND PROCESSED DATA")
    print("="*80)
    
    preprocessor.save('preprocessing_pipeline.pkl')
    
    # Process test data
    try:
        test_df = pd.read_csv('test.csv')
        X_test, y_test = preprocessor.transform(test_df)
        
        # Save all processed data
        X_train.to_csv('X_train_processed.csv', index=False)
        y_train.to_csv('y_train.csv', index=False)
        X_test.to_csv('X_test_processed.csv', index=False)
        if y_test is not None:
            y_test.to_csv('y_test.csv', index=False)
        
        print("\nFiles created:")
        print("  [+] preprocessing_pipeline.pkl - Fitted preprocessing pipeline")
        print("  [+] X_train_processed.csv - Transformed training features ({:,} x {})".format(X_train.shape[0], X_train.shape[1]))
        print("  [+] y_train.csv - Training labels ({:,})".format(len(y_train)))
        print("  [+] X_test_processed.csv - Transformed test features ({:,} x {})".format(X_test.shape[0], X_test.shape[1]))
        if y_test is not None:
            print("  [+] y_test.csv - Test labels ({:,})".format(len(y_test)))
        
        print("\n" + "="*80)
        print("DATA PREPROCESSING COMPLETE - READY FOR MODEL TRAINING")
        print("="*80)
        
        print("\nFinal Dataset Summary:")
        print(f"  Training samples: {X_train.shape[0]:,}")
        print(f"  Test samples: {X_test.shape[0]:,}")
        print(f"  Total features after encoding: {X_train.shape[1]}")
        print(f"    - Numerical (scaled): 4")
        print(f"    - One-hot encoded: 8")
        print(f"  Target classes: 4 (0=Budget, 1=Moderate, 2=Premium, 3=Luxury)")
        
        return preprocessor, X_train, y_train, X_test, y_test
        
    except FileNotFoundError:
        print("\nTest data not found. Only training data processed.")
        X_train.to_csv('X_train_processed.csv', index=False)
        y_train.to_csv('y_train.csv', index=False)
        return preprocessor, X_train, y_train, None, None


if __name__ == "__main__":
    result = main()
    if len(result) == 5:
        preprocessor, X_train, y_train, X_test, y_test = result
    else:
        preprocessor, X_train, y_train = result[:3]
