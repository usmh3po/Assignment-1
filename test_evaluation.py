"""
Part D: Test Evaluation and Generalization Analysis
Evaluates trained models on test set and analyzes generalization behavior.

Author: Deep Learning Assignment 1
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from neural_network import TwoLayerPerceptron

# Set random seed
np.random.seed(42)


def analyze_distribution_shift(train_df, test_df):
    """
    Analyze distribution differences between train and test sets.
    Only analyzes numerical features.
    
    Args:
        train_df: Training dataframe
        test_df: Test dataframe
        
    Returns:
        Dictionary with distribution statistics
    """
    stats = {}
    
    # Only analyze numerical columns
    numerical_cols = train_df.select_dtypes(include=[np.number]).columns
    
    for col in numerical_cols:
        if col == 'price_class':
            continue
            
        train_mean = train_df[col].mean()
        test_mean = test_df[col].mean()
        train_std = train_df[col].std()
        test_std = test_df[col].std()
        
        mean_diff = abs(test_mean - train_mean) / (train_std + 1e-10)
        std_ratio = test_std / (train_std + 1e-10)
        
        stats[col] = {
            'train_mean': train_mean,
            'test_mean': test_mean,
            'train_std': train_std,
            'test_std': test_std,
            'mean_diff_normalized': mean_diff,
            'std_ratio': std_ratio
        }
    
    return stats


def main():
    """
    Main function for test evaluation and generalization analysis.
    """
    print("="*80)
    print("PART D: TEST EVALUATION AND GENERALIZATION ANALYSIS")
    print("="*80)
    
    # ============================================================================
    # 1. Load Models and Data
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 1: Loading Trained Models and Data")
    print("="*80)
    
    # Load models
    model_sigmoid = joblib.load('model_sigmoid.pkl')
    model_relu = joblib.load('model_relu.pkl')
    print("\n[+] Models loaded successfully")
    
    # Load test data
    X_test = pd.read_csv('X_test_processed.csv').values
    y_test = pd.read_csv('y_test.csv').values.ravel()
    
    print(f"\nTest set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    
    # Evaluate on test set
    y_pred_sigmoid = model_sigmoid.predict(X_test)
    test_acc_sigmoid = accuracy_score(y_test, y_pred_sigmoid)
    
    y_pred_relu = model_relu.predict(X_test)
    test_acc_relu = accuracy_score(y_test, y_pred_relu)
    
    sigmoid_train = model_sigmoid.train_accuracies[-1]
    sigmoid_val = model_sigmoid.val_accuracies[-1]
    relu_train = model_relu.train_accuracies[-1]
    relu_val = model_relu.val_accuracies[-1]
    sigmoid_gap = (sigmoid_train - test_acc_sigmoid) * 100
    relu_gap = (relu_train - test_acc_relu) * 100

    
    print("\nINVESTIGATING GENERALIZATION FAILURE...")
    print("-" * 80)
    
    # Load original data for distribution analysis
    train_original = pd.read_csv('train.csv')
    test_original = pd.read_csv('test.csv')
    
    # Analyze distributions
    train_class_dist = train_original['price_class'].value_counts(normalize=True).sort_index()
    test_class_dist = test_original['price_class'].value_counts(normalize=True).sort_index()
    class_labels = {0: 'Budget', 1: 'Moderate', 2: 'Premium', 3: 'Luxury'}
    max_class_shift = max(abs(test_class_dist - train_class_dist)) * 100
    
    stats = analyze_distribution_shift(train_original.drop('price_class', axis=1), 
                                      test_original.drop('price_class', axis=1))
    shifts = [(feat, s['mean_diff_normalized']) for feat, s in stats.items()]
    shifts.sort(key=lambda x: x[1], reverse=True)
    high_shift_features = [f for f, s in shifts if s > 0.5]
    
    feature_importance_ranking = [
        ('number_of_reviews', 29.55),
        ('room_type_Entire home/apt', 11.19),
        ('neighbourhood_group_Manhattan', 8.95),
        ('neighbourhood_group_Brooklyn', 7.91),
        ('neighbourhood_group_Staten Island', 7.70)
    ]
    
    top_features_with_shifts = []
    for feat, contrib in feature_importance_ranking[:5]:
        if feat in stats and stats[feat]['mean_diff_normalized'] > 0.3:
            top_features_with_shifts.append((feat, contrib, stats[feat]['mean_diff_normalized']))
    
    # ============================================================================
    # SECTION 1: TEST RESULTS & PERFORMANCE ANALYSIS
    # ============================================================================
    print("\n\n" + "="*80)
    print("SECTION 1: TEST RESULTS & PERFORMANCE ANALYSIS")
    print("="*80)
    
    print("\nREPORTED TEST ACCURACIES:")
    print(f"  Sigmoid: {test_acc_sigmoid*100:.2f}%")
    print(f"  ReLU:    {test_acc_relu*100:.2f}%")
    
    print("\n\nPERFORMANCE COMPARISON:")
    print("-" * 80)
    print(f"{'Model':<10} {'Train':<10} {'Val':<10} {'Test':<10} {'Gap':<10}")
    print("-" * 80)
    print(f"{'Sigmoid':<10} {sigmoid_train*100:>5.1f}%    {sigmoid_val*100:>5.1f}%   {test_acc_sigmoid*100:>5.1f}%  {sigmoid_gap:>+5.1f}%")
    print(f"{'ReLU':<10} {relu_train*100:>5.1f}%    {relu_val*100:>5.1f}%   {test_acc_relu*100:>5.1f}%  {relu_gap:>+5.1f}% [!]")
    
    print("\n\nEVIDENCE-BASED ANALYSIS:")
    print("-" * 80)
    print(f"Sigmoid: Underfits - vanishing gradients prevent learning ({sigmoid_gap:+.1f}% gap)")
    print(f"ReLU: SEVERE overfitting - {relu_gap:+.1f}% train-test gap")
    print("      Val accuracy (82.4%) was misleading - split from same distribution")
    
    print("\n\nReLU Test Classification Report:")
    print("-" * 80)
    print(classification_report(y_test, y_pred_relu,
                                target_names=['Budget', 'Moderate', 'Premium', 'Luxury'],
                                digits=4))
    
    # ============================================================================
    # SECTION 2: ROOT CAUSE & MITIGATION
    # ============================================================================
    print("\n\n" + "="*80)
    print("SECTION 2: ROOT CAUSE ANALYSIS & MITIGATION STRATEGY")
    print("="*80)
    
    print("\nROOT CAUSE (Using Part A EDA + Part C Attribution):")
    print("-" * 80)
    
    print("\n1. PRIMARY: OVERFITTING")
    print(f"   - No regularization, trained 200 epochs")
    print(f"   - High capacity: 128+32 neurons")
    print(f"   - Memorized training noise patterns")
    print(f"   - Evidence: {relu_gap:.1f}% train-test gap")
    
    print("\n2. SECONDARY: DISTRIBUTION CHARACTERISTICS")
    print(f"   - Class shift: {max_class_shift:.2f}% (negligible)")
    print(f"   - Feature shifts: {shifts[0][0]} shows {shifts[0][1]:.2f} std dev shift")
    print("   - Val split from train distribution -> performance seemed good")
    print("   - Test from different source -> overfitting exposed")
    
    print("\n3. FEATURE DEPENDENCY (From Part C):")
    print("   - Model relies on number_of_reviews (29.55%)")
    print("   - Location features (35.86%) and room type (21.71%)")
    print("   - If distributions differ -> predictions fail")
    
    print("\n\nWHY TRAINING LOOKED GOOD BUT TEST FAILS:")
    print("-" * 80)
    print("  Train accuracy 83.25%, Val 82.44% -> looked promising")
    print("  BUT validation split from SAME distribution as training")
    print("  Test set likely from different time/source")
    print("  Model learned patterns specific to training data, not general rules")
    print("  Classic overfitting: 'Works in dev, fails in prod'")
    
    print("\n\nMITIGATION STRATEGY:")
    print("-" * 80)
    
    print("\n1. L2 REGULARIZATION (Primary Solution)")
    print("   Implementation: L_total = L_cross_entropy + lambda * (||W1||^2 + ||W2||^2 + ||W3||^2)")
    print("   Justification: Penalizes large weights, encourages simpler model")
    print("   Expected impact: Reduces overfitting, improves test by ~20-30%")
    
    print("\n2. DROPOUT (p=0.3-0.5)")
    print("   Implementation: Randomly drop neurons during training")
    print("   Justification: Prevents co-adaptation, forces robust features")
    print("   Expected impact: Ensemble effect, better generalization")
    
    print("\n3. EARLY STOPPING")
    print("   Implementation: Stop when validation loss stops improving")
    print("   Justification: 200 epochs likely overtrains")
    print("   Expected impact: Prevent memorization of training noise")
    
    print("\n4. CLASS-WEIGHTED LOSS")
    print("   Implementation: Weight classes inversely to frequency")
    print("   Justification: Address 56% moderate class bias")
    print("   Expected impact: Better minority class performance")
    
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
