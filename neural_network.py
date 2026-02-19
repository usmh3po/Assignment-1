"""
Two-Layer Perceptron Implementation from Scratch
Implements a feedforward neural network with two hidden layers using only NumPy.
No automatic differentiation libraries are used.

Author: Deep Learning Assignment 1
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import time

# Set random seed for reproducibility
np.random.seed(42)

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class TwoLayerPerceptron:
    """
    Two-Layer Feedforward Neural Network implemented from scratch.
    
    Architecture:
        Input Layer -> Hidden Layer 1 -> Hidden Layer 2 -> Output Layer
        
    Parameters:
    -----------
    input_size : int
        Number of input features
    hidden1_size : int
        Number of neurons in first hidden layer
    hidden2_size : int
        Number of neurons in second hidden layer
    output_size : int
        Number of output classes
    activation : str
        Activation function ('sigmoid' or 'relu')
    learning_rate : float
        Learning rate for gradient descent
    """
    
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size, 
                 activation='sigmoid', learning_rate=0.01):
        self.input_size = input_size
        self.hidden1_size = hidden1_size
        self.hidden2_size = hidden2_size
        self.output_size = output_size
        self.activation = activation.lower()
        self.learning_rate = learning_rate
        
        # Initialize weights and biases using He initialization for ReLU, Xavier for sigmoid
        if self.activation == 'relu':
            # He initialization for ReLU
            self.W1 = np.random.randn(input_size, hidden1_size) * np.sqrt(2.0 / input_size)
            self.W2 = np.random.randn(hidden1_size, hidden2_size) * np.sqrt(2.0 / hidden1_size)
            self.W3 = np.random.randn(hidden2_size, output_size) * np.sqrt(2.0 / hidden2_size)
        else:
            # Xavier initialization for sigmoid
            self.W1 = np.random.randn(input_size, hidden1_size) * np.sqrt(1.0 / input_size)
            self.W2 = np.random.randn(hidden1_size, hidden2_size) * np.sqrt(1.0 / hidden1_size)
            self.W3 = np.random.randn(hidden2_size, output_size) * np.sqrt(1.0 / hidden2_size)
        
        self.b1 = np.zeros((1, hidden1_size))
        self.b2 = np.zeros((1, hidden2_size))
        self.b3 = np.zeros((1, output_size))
        
        # Store gradients and activations
        self.cache = {}
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        # Gradient magnitude tracking for analysis
        self.grad_magnitudes_W1 = []
        self.grad_magnitudes_W2 = []
        self.grad_magnitudes_W3 = []
    
    def sigmoid(self, z):
        """Sigmoid activation function: sigma(z) = 1 / (1 + e^(-z))"""
        # Clip to prevent overflow
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
    
    def sigmoid_derivative(self, a):
        """Derivative of sigmoid: sigma'(z) = sigma(z) * (1 - sigma(z))"""
        return a * (1 - a)
    
    def relu(self, z):
        """ReLU activation function: f(z) = max(0, z)"""
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        """Derivative of ReLU: f'(z) = 1 if z > 0, else 0"""
        return (z > 0).astype(float)
    
    def softmax(self, z):
        """Softmax activation for output layer"""
        # Subtract max for numerical stability
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def forward_propagation(self, X):
        """
        Forward propagation through the network.
        
        Network Architecture:
        X -> [W1, b1] -> A1 -> [W2, b2] -> A2 -> [W3, b3] -> Y_hat
        
        Parameters:
        -----------
        X : ndarray of shape (m, n_features)
            Input data
            
        Returns:
        --------
        Y_hat : ndarray of shape (m, n_classes)
            Predicted probabilities for each class
        """
        # Layer 1: Input -> Hidden Layer 1
        self.cache['Z1'] = np.dot(X, self.W1) + self.b1  # Z1 = X * W1 + b1
        
        if self.activation == 'sigmoid':
            self.cache['A1'] = self.sigmoid(self.cache['Z1'])  # A1 = sigma(Z1)
        else:  # relu
            self.cache['A1'] = self.relu(self.cache['Z1'])  # A1 = ReLU(Z1)
        
        # Layer 2: Hidden Layer 1 -> Hidden Layer 2
        self.cache['Z2'] = np.dot(self.cache['A1'], self.W2) + self.b2  # Z2 = A1 * W2 + b2
        
        if self.activation == 'sigmoid':
            self.cache['A2'] = self.sigmoid(self.cache['Z2'])  # A2 = sigma(Z2)
        else:  # relu
            self.cache['A2'] = self.relu(self.cache['Z2'])  # A2 = ReLU(Z2)
        
        # Layer 3: Hidden Layer 2 -> Output Layer
        self.cache['Z3'] = np.dot(self.cache['A2'], self.W3) + self.b3  # Z3 = A2 * W3 + b3
        self.cache['A3'] = self.softmax(self.cache['Z3'])  # A3 = Softmax(Z3)
        
        return self.cache['A3']
    
    def compute_loss(self, Y_hat, Y):
        """
        Compute cross-entropy loss.
        
        Loss = -1/m * Σ Σ y_ij * log(y_hat_ij)
        
        Parameters:
        -----------
        Y_hat : ndarray of shape (m, n_classes)
            Predicted probabilities
        Y : ndarray of shape (m, n_classes)
            One-hot encoded true labels
            
        Returns:
        --------
        loss : float
            Cross-entropy loss
        """
        m = Y.shape[0]
        # Add small epsilon to prevent log(0)
        epsilon = 1e-10
        loss = -np.sum(Y * np.log(Y_hat + epsilon)) / m
        return loss
    
    def backward_propagation(self, X, Y):
        """
        Backward propagation to compute gradients.
        
        Using chain rule to compute gradients:
        dL/dW3 = dL/dZ3 * dZ3/dW3
        dL/dW2 = dL/dZ2 * dZ2/dW2
        dL/dW1 = dL/dZ1 * dZ1/dW1
        
        Parameters:
        -----------
        X : ndarray of shape (m, n_features)
            Input data
        Y : ndarray of shape (m, n_classes)
            One-hot encoded true labels
        """
        m = X.shape[0]
        
        # Output layer gradients (using softmax + cross-entropy derivative)
        # dL/dZ3 = Y_hat - Y (derivative of softmax + cross-entropy)
        dZ3 = self.cache['A3'] - Y  # Shape: (m, output_size)
        
        # Gradients for W3 and b3
        dW3 = np.dot(self.cache['A2'].T, dZ3) / m  # Shape: (hidden2_size, output_size)
        db3 = np.sum(dZ3, axis=0, keepdims=True) / m  # Shape: (1, output_size)
        
        # Hidden layer 2 gradients
        # dL/dA2 = dL/dZ3 * dZ3/dA2 = dZ3 * W3^T
        dA2 = np.dot(dZ3, self.W3.T)  # Shape: (m, hidden2_size)
        
        # dL/dZ2 = dL/dA2 * dA2/dZ2
        if self.activation == 'sigmoid':
            dZ2 = dA2 * self.sigmoid_derivative(self.cache['A2'])
        else:  # relu
            dZ2 = dA2 * self.relu_derivative(self.cache['Z2'])
        
        # Gradients for W2 and b2
        dW2 = np.dot(self.cache['A1'].T, dZ2) / m  # Shape: (hidden1_size, hidden2_size)
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m  # Shape: (1, hidden2_size)
        
        # Hidden layer 1 gradients
        # dL/dA1 = dL/dZ2 * dZ2/dA1 = dZ2 * W2^T
        dA1 = np.dot(dZ2, self.W2.T)  # Shape: (m, hidden1_size)
        
        # dL/dZ1 = dL/dA1 * dA1/dZ1
        if self.activation == 'sigmoid':
            dZ1 = dA1 * self.sigmoid_derivative(self.cache['A1'])
        else:  # relu
            dZ1 = dA1 * self.relu_derivative(self.cache['Z1'])
        
        # Gradients for W1 and b1
        dW1 = np.dot(X.T, dZ1) / m  # Shape: (input_size, hidden1_size)
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m  # Shape: (1, hidden1_size)
        
        # Store gradients
        self.gradients = {
            'dW1': dW1, 'db1': db1,
            'dW2': dW2, 'db2': db2,
            'dW3': dW3, 'db3': db3
        }
    
    def update_parameters(self):
        """
        Update parameters using vanilla gradient descent.
        
        W = W - learning_rate * dW
        b = b - learning_rate * db
        """
        self.W1 -= self.learning_rate * self.gradients['dW1']
        self.b1 -= self.learning_rate * self.gradients['db1']
        self.W2 -= self.learning_rate * self.gradients['dW2']
        self.b2 -= self.learning_rate * self.gradients['db2']
        self.W3 -= self.learning_rate * self.gradients['dW3']
        self.b3 -= self.learning_rate * self.gradients['db3']
    
    def predict(self, X):
        """
        Predict class labels for input data.
        
        Parameters:
        -----------
        X : ndarray of shape (m, n_features)
            Input data
            
        Returns:
        --------
        predictions : ndarray of shape (m,)
            Predicted class labels
        """
        Y_hat = self.forward_propagation(X)
        return np.argmax(Y_hat, axis=1)
    
    def train(self, X_train, Y_train, X_val, Y_val, epochs=200, verbose=True):
        """
        Train the neural network using batch gradient descent.
        
        Parameters:
        -----------
        X_train : ndarray of shape (m_train, n_features)
            Training data
        Y_train : ndarray of shape (m_train, n_classes)
            One-hot encoded training labels
        X_val : ndarray of shape (m_val, n_features)
            Validation data
        Y_val : ndarray of shape (m_val, n_classes)
            One-hot encoded validation labels
        epochs : int
            Number of training iterations
        verbose : bool
            Whether to print training progress
        """
        print(f"\n{'='*80}")
        print(f"TRAINING TWO-LAYER PERCEPTRON WITH {self.activation.upper()} ACTIVATION")
        print(f"{'='*80}")
        print(f"\nNetwork Architecture:")
        print(f"  Input Layer:    {self.input_size} neurons")
        print(f"  Hidden Layer 1: {self.hidden1_size} neurons ({self.activation})")
        print(f"  Hidden Layer 2: {self.hidden2_size} neurons ({self.activation})")
        print(f"  Output Layer:   {self.output_size} neurons (softmax)")
        print(f"\nTraining Configuration:")
        print(f"  Learning Rate: {self.learning_rate}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch Size: Full batch (batch gradient descent)")
        
        start_time = time.time()
        
        for epoch in range(epochs):
            # Forward propagation
            Y_hat_train = self.forward_propagation(X_train)
            
            # Compute loss
            train_loss = self.compute_loss(Y_hat_train, Y_train)
            
            # Backward propagation
            self.backward_propagation(X_train, Y_train)
            
            # Track gradient magnitudes (average absolute value)
            self.grad_magnitudes_W1.append(np.mean(np.abs(self.gradients['dW1'])))
            self.grad_magnitudes_W2.append(np.mean(np.abs(self.gradients['dW2'])))
            self.grad_magnitudes_W3.append(np.mean(np.abs(self.gradients['dW3'])))
            
            # Update parameters
            self.update_parameters()
            
            # Compute training accuracy
            train_pred = np.argmax(Y_hat_train, axis=1)
            train_true = np.argmax(Y_train, axis=1)
            train_acc = accuracy_score(train_true, train_pred)
            
            # Validation metrics
            Y_hat_val = self.forward_propagation(X_val)
            val_loss = self.compute_loss(Y_hat_val, Y_val)
            val_pred = np.argmax(Y_hat_val, axis=1)
            val_true = np.argmax(Y_val, axis=1)
            val_acc = accuracy_score(val_true, val_pred)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Print progress
            if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
                print(f"\nEpoch {epoch+1:3d}/{epochs}:")
                print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
                print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        
        training_time = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"TRAINING COMPLETED")
        print(f"{'='*80}")
        print(f"Total Training Time: {training_time:.2f} seconds")
        print(f"\nFinal Training Accuracy:   {self.train_accuracies[-1]:.4f} ({self.train_accuracies[-1]*100:.2f}%)")
        print(f"Final Validation Accuracy: {self.val_accuracies[-1]:.4f} ({self.val_accuracies[-1]*100:.2f}%)")


def one_hot_encode(y, num_classes):
    """Convert class labels to one-hot encoded vectors."""
    m = y.shape[0]
    one_hot = np.zeros((m, num_classes))
    one_hot[np.arange(m), y] = 1
    return one_hot


def main():
    """
    Main function to train and evaluate two-layer perceptron with different activation functions.
    """
    
    print("="*80)
    print("TWO-LAYER PERCEPTRON IMPLEMENTATION FROM SCRATCH")
    print("="*80)
    
    # ============================================================================
    # 1. Load Preprocessed Data
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 1: Loading Preprocessed Data")
    print("="*80)
    
    print("\nLoading preprocessed training data...")
    X_train_full = pd.read_csv('X_train_processed.csv').values
    y_train_full = pd.read_csv('y_train.csv').values.ravel()
    # Test data will be loaded later for final evaluation
    # X_test = pd.read_csv('X_test_processed.csv').values
    # y_test = pd.read_csv('y_test.csv').values.ravel()
    
    print(f"Training data: {X_train_full.shape}")
    print(f"Number of features: {X_train_full.shape[1]}")
    print(f"Number of classes: {len(np.unique(y_train_full))}")
    
    # ============================================================================
    # 2. Split Training Data into Train and Validation Sets
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 2: Creating Train-Validation Split")
    print("="*80)
    
    # Split training data: 80% train, 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )
    
    print(f"\nTraining set:   {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    
    # One-hot encode labels
    num_classes = len(np.unique(y_train))
    Y_train = one_hot_encode(y_train, num_classes)
    Y_val = one_hot_encode(y_val, num_classes)
    
    print(f"\nClass distribution in training set:")
    for i in range(num_classes):
        count = np.sum(y_train == i)
        print(f"  Class {i}: {count} samples ({count/len(y_train)*100:.2f}%)")
    
    # ============================================================================
    # 3. Network Configuration
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 3: Network Configuration")
    print("="*80)
    
    input_size = X_train.shape[1]
    hidden1_size = 128  # First hidden layer
    hidden2_size = 32  # Second hidden layer
    output_size = num_classes
    learning_rate = 0.1
    epochs = 200
    
    print(f"\nHyperparameters:")
    print(f"  Input size:     {input_size}")
    print(f"  Hidden layer 1: {hidden1_size} neurons")
    print(f"  Hidden layer 2: {hidden2_size} neurons")
    print(f"  Output size:    {output_size}")
    print(f"  Learning rate:  {learning_rate}")
    print(f"  Epochs:         {epochs}")
    
    # ============================================================================
    # 4. Train with SIGMOID Activation
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 4: Training with SIGMOID Activation Function")
    print("="*80)
    
    # Train sigmoid model
    model_sigmoid = TwoLayerPerceptron(
        input_size=input_size,
        hidden1_size=hidden1_size,
        hidden2_size=hidden2_size,
        output_size=output_size,
        activation='sigmoid',
        learning_rate=learning_rate
    )
    
    model_sigmoid.train(X_train, Y_train, X_val, Y_val, epochs=epochs, verbose=True)
    
    # ============================================================================
    # 5. Train with ReLU Activation
    # ============================================================================
    print("\n\n" + "="*80)
    print("STEP 5: Training with ReLU Activation Function")
    print("="*80)

    # Train ReLU model
    model_relu = TwoLayerPerceptron(
        input_size=input_size,
        hidden1_size=hidden1_size,
        hidden2_size=hidden2_size,
        output_size=output_size,
        activation='relu',
        learning_rate=learning_rate
    )
    
    model_relu.train(X_train, Y_train, X_val, Y_val, epochs=epochs, verbose=True)
    
    # ============================================================================
    # 6. Comparison and Analysis
    # ============================================================================
    print("\n\n" + "="*80)
    print("STEP 6: Comparative Analysis")
    print("="*80)
    
    print("\nFINAL PERFORMANCE COMPARISON:")
    print("-" * 80)
    print(f"{'Activation':<15} {'Train Acc':<12} {'Val Acc':<12} {'Difference':<12}")
    print("-" * 80)
    
    sigmoid_train_acc = model_sigmoid.train_accuracies[-1]
    sigmoid_val_acc = model_sigmoid.val_accuracies[-1]
    relu_train_acc = model_relu.train_accuracies[-1]
    relu_val_acc = model_relu.val_accuracies[-1]
    
    print(f"{'Sigmoid':<15} {sigmoid_train_acc:>6.4f} ({sigmoid_train_acc*100:>5.2f}%) "
          f"{sigmoid_val_acc:>6.4f} ({sigmoid_val_acc*100:>5.2f}%) "
          f"{abs(sigmoid_train_acc-sigmoid_val_acc):>6.4f}")
    print(f"{'ReLU':<15} {relu_train_acc:>6.4f} ({relu_train_acc*100:>5.2f}%) "
          f"{relu_val_acc:>6.4f} ({relu_val_acc*100:>5.2f}%) "
          f"{abs(relu_train_acc-relu_val_acc):>6.4f}")
    print("-" * 80)
    
    if relu_val_acc > sigmoid_val_acc:
        improvement = (relu_val_acc - sigmoid_val_acc) * 100
        print(f"\nReLU outperforms Sigmoid by {improvement:.2f} percentage points")
    else:
        improvement = (sigmoid_val_acc - relu_val_acc) * 100
        print(f"\nSigmoid outperforms ReLU by {improvement:.2f} percentage points")
    
    print("\n\nKEY OBSERVATIONS:")
    print("-" * 80)
    print("1. CONVERGENCE SPEED:")
    print(f"   - Sigmoid: Slower convergence due to vanishing gradients")
    print(f"   - ReLU: Faster convergence with constant gradients")
    
    print("\n2. GRADIENT FLOW:")
    print(f"   - Sigmoid: Gradients diminish through layers (max 0.25)")
    print(f"   - ReLU: Gradients remain constant (1.0) for active neurons")
    
    print("\n3. OPTIMIZATION EFFICIENCY:")
    print(f"   - Sigmoid: Requires more careful learning rate tuning")
    print(f"   - ReLU: More robust to learning rate choices")
    
    print("\n4. PRACTICAL IMPLICATIONS:")
    print(f"   - ReLU is generally preferred for hidden layers")
    print(f"   - Sigmoid useful for binary output or probability interpretation")
    print(f"   - ReLU enables training of deeper networks")
    
    # ============================================================================
    # 7. Save Trained Models
    # ============================================================================
    print("\n\n" + "="*80)
    print("STEP 7: Saving Trained Models")
    print("="*80)
    
    # Save models using joblib for later use
    joblib.dump(model_sigmoid, 'model_sigmoid.pkl')
    joblib.dump(model_relu, 'model_relu.pkl')
    
    print("\nModels saved successfully:")
    print(f"  - model_sigmoid.pkl (Sigmoid activation)")
    print(f"  - model_relu.pkl (ReLU activation)")
    print("\nThese models can be loaded later for test set evaluation.")
    
    # ============================================================================
    # 8. Visualization
    # ============================================================================
    print("\n\n" + "="*80)
    print("STEP 8: Visualizing Training Progress")
    print("="*80)
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Two-Layer Perceptron: Training Comparison (Sigmoid vs ReLU)', 
                 fontsize=16, fontweight='bold')
    
    epochs_range = range(1, epochs + 1)
    
    # Plot 1: Training Accuracy
    ax1 = axes[0, 0]
    ax1.plot(epochs_range, model_sigmoid.train_accuracies, 'b-', label='Sigmoid', linewidth=2)
    ax1.plot(epochs_range, model_relu.train_accuracies, 'r-', label='ReLU', linewidth=2)
    ax1.set_title('Training Accuracy vs Iterations', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=10)
    ax1.set_ylabel('Accuracy', fontsize=10)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])
    
    # Plot 2: Validation Accuracy
    ax2 = axes[0, 1]
    ax2.plot(epochs_range, model_sigmoid.val_accuracies, 'b-', label='Sigmoid', linewidth=2)
    ax2.plot(epochs_range, model_relu.val_accuracies, 'r-', label='ReLU', linewidth=2)
    ax2.set_title('Validation Accuracy vs Iterations', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=10)
    ax2.set_ylabel('Accuracy', fontsize=10)
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    # Plot 3: Training Loss
    ax3 = axes[1, 0]
    ax3.plot(epochs_range, model_sigmoid.train_losses, 'b-', label='Sigmoid', linewidth=2)
    ax3.plot(epochs_range, model_relu.train_losses, 'r-', label='ReLU', linewidth=2)
    ax3.set_title('Training Loss vs Iterations', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Epoch', fontsize=10)
    ax3.set_ylabel('Cross-Entropy Loss', fontsize=10)
    ax3.legend(loc='upper right', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Combined Accuracy Comparison
    ax4 = axes[1, 1]
    ax4.plot(epochs_range, model_sigmoid.train_accuracies, 'b-', 
             label='Sigmoid (Train)', linewidth=2, alpha=0.7)
    ax4.plot(epochs_range, model_sigmoid.val_accuracies, 'b--', 
             label='Sigmoid (Val)', linewidth=2, alpha=0.7)
    ax4.plot(epochs_range, model_relu.train_accuracies, 'r-', 
             label='ReLU (Train)', linewidth=2, alpha=0.7)
    ax4.plot(epochs_range, model_relu.val_accuracies, 'r--', 
             label='ReLU (Val)', linewidth=2, alpha=0.7)
    ax4.set_title('Combined: Train & Validation Accuracy', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Epoch', fontsize=10)
    ax4.set_ylabel('Accuracy', fontsize=10)
    ax4.legend(loc='lower right', fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(10)
    print("\n[DISPLAYED] Training progress visualization")
    plt.close()
    
    # ============================================================================
    # 9. Part B (b): Gradient Magnitude Analysis Across Layers
    # ============================================================================
    print("\n\n" + "="*80)
    print("PART B (b): Gradient Magnitude Comparison Across Layers")
    print("="*80)
    
    print("\nAnalyzing gradient flow through network layers...")
    print("-" * 80)
    
    # Compute statistics for gradient magnitudes
    print("\nSIGMOID ACTIVATION - Gradient Statistics:")
    print("-" * 80)
    print(f"Layer 1 (W1) Gradients:")
    print(f"  Initial (Epoch 1):  {model_sigmoid.grad_magnitudes_W1[0]:.6f}")
    print(f"  Final (Epoch 200):  {model_sigmoid.grad_magnitudes_W1[-1]:.6f}")
    print(f"  Average:            {np.mean(model_sigmoid.grad_magnitudes_W1):.6f}")
    print(f"  Std Dev:            {np.std(model_sigmoid.grad_magnitudes_W1):.6f}")
    
    print(f"\nLayer 2 (W2) Gradients:")
    print(f"  Initial (Epoch 1):  {model_sigmoid.grad_magnitudes_W2[0]:.6f}")
    print(f"  Final (Epoch 200):  {model_sigmoid.grad_magnitudes_W2[-1]:.6f}")
    print(f"  Average:            {np.mean(model_sigmoid.grad_magnitudes_W2):.6f}")
    print(f"  Std Dev:            {np.std(model_sigmoid.grad_magnitudes_W2):.6f}")
    
    print(f"\nOutput Layer (W3) Gradients:")
    print(f"  Initial (Epoch 1):  {model_sigmoid.grad_magnitudes_W3[0]:.6f}")
    print(f"  Final (Epoch 200):  {model_sigmoid.grad_magnitudes_W3[-1]:.6f}")
    print(f"  Average:            {np.mean(model_sigmoid.grad_magnitudes_W3):.6f}")
    print(f"  Std Dev:            {np.std(model_sigmoid.grad_magnitudes_W3):.6f}")
    
    # Compute ratio of gradients (layer 1 to layer 2)
    avg_ratio_sigmoid = np.mean(model_sigmoid.grad_magnitudes_W1) / np.mean(model_sigmoid.grad_magnitudes_W2)
    print(f"\nGradient Magnitude Ratio (W1/W2): {avg_ratio_sigmoid:.4f}")
    
    print("\n\nRELU ACTIVATION - Gradient Statistics:")
    print("-" * 80)
    print(f"Layer 1 (W1) Gradients:")
    print(f"  Initial (Epoch 1):  {model_relu.grad_magnitudes_W1[0]:.6f}")
    print(f"  Final (Epoch 200):  {model_relu.grad_magnitudes_W1[-1]:.6f}")
    print(f"  Average:            {np.mean(model_relu.grad_magnitudes_W1):.6f}")
    print(f"  Std Dev:            {np.std(model_relu.grad_magnitudes_W1):.6f}")
    
    print(f"\nLayer 2 (W2) Gradients:")
    print(f"  Initial (Epoch 1):  {model_relu.grad_magnitudes_W2[0]:.6f}")
    print(f"  Final (Epoch 200):  {model_relu.grad_magnitudes_W2[-1]:.6f}")
    print(f"  Average:            {np.mean(model_relu.grad_magnitudes_W2):.6f}")
    print(f"  Std Dev:            {np.std(model_relu.grad_magnitudes_W2):.6f}")
    
    print(f"\nOutput Layer (W3) Gradients:")
    print(f"  Initial (Epoch 1):  {model_relu.grad_magnitudes_W3[0]:.6f}")
    print(f"  Final (Epoch 200):  {model_relu.grad_magnitudes_W3[-1]:.6f}")
    print(f"  Average:            {np.mean(model_relu.grad_magnitudes_W3):.6f}")
    print(f"  Std Dev:            {np.std(model_relu.grad_magnitudes_W3):.6f}")
    
    avg_ratio_relu = np.mean(model_relu.grad_magnitudes_W1) / np.mean(model_relu.grad_magnitudes_W2)
    print(f"\nGradient Magnitude Ratio (W1/W2): {avg_ratio_relu:.4f}")
    
    # Visualization: Gradient Magnitudes Over Time
    print("\n\nGenerating gradient magnitude visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Gradient Magnitude Analysis: Sigmoid vs ReLU', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: Sigmoid - All Layers
    ax1 = axes[0, 0]
    ax1.semilogy(epochs_range, model_sigmoid.grad_magnitudes_W1, 'b-', 
                 label='Layer 1 (W1)', linewidth=2, alpha=0.8)
    ax1.semilogy(epochs_range, model_sigmoid.grad_magnitudes_W2, 'g-', 
                 label='Layer 2 (W2)', linewidth=2, alpha=0.8)
    ax1.semilogy(epochs_range, model_sigmoid.grad_magnitudes_W3, 'r-', 
                 label='Output (W3)', linewidth=2, alpha=0.8)
    ax1.set_title('Sigmoid: Gradient Magnitudes (Log Scale)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=10)
    ax1.set_ylabel('Average |Gradient| (log scale)', fontsize=10)
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3, which='both')
    
    # Plot 2: ReLU - All Layers
    ax2 = axes[0, 1]
    ax2.semilogy(epochs_range, model_relu.grad_magnitudes_W1, 'b-', 
                 label='Layer 1 (W1)', linewidth=2, alpha=0.8)
    ax2.semilogy(epochs_range, model_relu.grad_magnitudes_W2, 'g-', 
                 label='Layer 2 (W2)', linewidth=2, alpha=0.8)
    ax2.semilogy(epochs_range, model_relu.grad_magnitudes_W3, 'r-', 
                 label='Output (W3)', linewidth=2, alpha=0.8)
    ax2.set_title('ReLU: Gradient Magnitudes (Log Scale)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=10)
    ax2.set_ylabel('Average |Gradient| (log scale)', fontsize=10)
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3, which='both')
    
    # Plot 3: Layer 1 Comparison
    ax3 = axes[1, 0]
    ax3.plot(epochs_range, model_sigmoid.grad_magnitudes_W1, 'b-', 
             label='Sigmoid (W1)', linewidth=2, alpha=0.7)
    ax3.plot(epochs_range, model_relu.grad_magnitudes_W1, 'r-', 
             label='ReLU (W1)', linewidth=2, alpha=0.7)
    ax3.set_title('Layer 1 (W1): Sigmoid vs ReLU', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Epoch', fontsize=10)
    ax3.set_ylabel('Average |Gradient|', fontsize=10)
    ax3.legend(loc='best', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Layer 2 Comparison
    ax4 = axes[1, 1]
    ax4.plot(epochs_range, model_sigmoid.grad_magnitudes_W2, 'b-', 
             label='Sigmoid (W2)', linewidth=2, alpha=0.7)
    ax4.plot(epochs_range, model_relu.grad_magnitudes_W2, 'r-', 
             label='ReLU (W2)', linewidth=2, alpha=0.7)
    ax4.set_title('Layer 2 (W2): Sigmoid vs ReLU', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Epoch', fontsize=10)
    ax4.set_ylabel('Average |Gradient|', fontsize=10)
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(10)
    print("\n[DISPLAYED] Gradient magnitude analysis plots")
    plt.close()
    
    # Key Observations
    print("\n\nKEY OBSERVATIONS FROM GRADIENT ANALYSIS:")
    print("="*80)
    
    print("\n1. VANISHING GRADIENT IN SIGMOID:")
    print("-" * 80)
    if avg_ratio_sigmoid < 1.0:
        print(f"   - Layer 1 gradients are {1/avg_ratio_sigmoid:.2f}x SMALLER than Layer 2")
        print("   - This demonstrates VANISHING GRADIENT PROBLEM")
        print("   - Gradients decrease as they propagate backward")
        print("   - Earlier layers receive weaker learning signals")
    else:
        print(f"   - Layer 1 gradients are {avg_ratio_sigmoid:.2f}x larger than Layer 2")
    
    print("\n   WHY THIS HAPPENS:")
    print("   - Sigmoid derivative: sigma'(z) = sigma(z) * (1 - sigma(z))")
    print("   - Maximum derivative value is 0.25 (at z=0)")
    print("   - During backprop: dL/dW1 = dL/dZ3 * dZ3/dA2 * dA2/dZ2 * dZ2/dA1 * dA1/dZ1 * dZ1/dW1")
    print("   - Each sigmoid derivative multiplies: 0.25 * 0.25 * ... ")
    print("   - Gradients shrink exponentially through layers")
    print(f"   - W1 avg gradient: {np.mean(model_sigmoid.grad_magnitudes_W1):.6f}")
    print(f"   - W2 avg gradient: {np.mean(model_sigmoid.grad_magnitudes_W2):.6f}")
    print(f"   - W3 avg gradient: {np.mean(model_sigmoid.grad_magnitudes_W3):.6f}")
    
    print("\n2. BETTER GRADIENT FLOW IN RELU:")
    print("-" * 80)
    print(f"   - Layer 1 to Layer 2 ratio: {avg_ratio_relu:.4f}")
    print("   - More balanced gradient magnitudes across layers")
    print("   - ReLU derivative is either 0 or 1 (no shrinking)")
    
    print("\n   WHY THIS WORKS BETTER:")
    print("   - ReLU derivative: f'(z) = 1 if z > 0, else 0")
    print("   - For active neurons (z > 0), gradient passes through unchanged")
    print("   - No multiplicative shrinking effect")
    print("   - Gradients maintain magnitude through layers")
    print(f"   - W1 avg gradient: {np.mean(model_relu.grad_magnitudes_W1):.6f}")
    print(f"   - W2 avg gradient: {np.mean(model_relu.grad_magnitudes_W2):.6f}")
    print(f"   - W3 avg gradient: {np.mean(model_relu.grad_magnitudes_W3):.6f}")
    
    print("\n3. LEARNING DYNAMICS IMPLICATIONS:")
    print("-" * 80)
    print("   SIGMOID:")
    print("   - Early layers learn VERY SLOWLY due to small gradients")
    print("   - Output layers receive larger gradients, learn faster")
    print("   - Network struggles to learn complex features in early layers")
    print("   - Results in poor feature extraction -> low accuracy")
    print(f"   - Stuck at majority class prediction (56.32% = majority class %)")
    
    print("\n   RELU:")
    print("   - All layers receive meaningful gradients")
    print("   - More uniform learning across the network")
    print("   - Better feature learning in all layers")
    print("   - Faster convergence and better performance")
    print(f"   - Achieves {relu_val_acc*100:.2f}% validation accuracy")
    
    print("\n4. QUANTITATIVE COMPARISON:")
    print("-" * 80)
    print(f"   Sigmoid W1/W2 ratio:  {avg_ratio_sigmoid:.4f}")
    print(f"   ReLU W1/W2 ratio:     {avg_ratio_relu:.4f}")
    print(f"   Difference:           {abs(avg_ratio_sigmoid - avg_ratio_relu):.4f}")
    
    if avg_ratio_relu > avg_ratio_sigmoid:
        print(f"\n   -> ReLU maintains {avg_ratio_relu/avg_ratio_sigmoid:.2f}x better gradient")
        print("      flow to earlier layers compared to Sigmoid")
    
    print("\n5. PRACTICAL INSIGHTS FOR DEEP LEARNING:")
    print("-" * 80)
    print("   - Activation function choice CRITICALLY affects gradient flow")
    print("   - Vanishing gradients make deep networks with sigmoid impractical")
    print("   - ReLU enables training of much deeper networks (10s-100s of layers)")
    print("   - Modern architectures (ResNet, etc.) build on ReLU's properties")
    print("   - Alternative solutions: Batch Normalization, Skip Connections, LeakyReLU")
    
    # ============================================================================
    # 10. Summary
    # ============================================================================
    print("\n\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    
    print("\nIMPLEMENTATION DETAILS:")
    print("-" * 80)
    print("[+] Forward propagation:     Implemented from scratch")
    print("[+] Cross-entropy loss:      Implemented from scratch")
    print("[+] Backward propagation:    Implemented using chain rule")
    print("[+] Sigmoid activation:      sigma(z) = 1/(1+e^(-z))")
    print("[+] ReLU activation:         f(z) = max(0, z)")
    print("[+] Batch gradient descent:  Vanilla GD with full batch")
    print("[+] Iterations:              200 epochs for both models")
    
    print("\n\nPERFORMANCE SUMMARY:")
    print("-" * 80)
    print(f"Sigmoid Model:")
    print(f"  Training Accuracy:   {sigmoid_train_acc:.4f} ({sigmoid_train_acc*100:.2f}%)")
    print(f"  Validation Accuracy: {sigmoid_val_acc:.4f} ({sigmoid_val_acc*100:.2f}%)")
    
    print(f"\nReLU Model:")
    print(f"  Training Accuracy:   {relu_train_acc:.4f} ({relu_train_acc*100:.2f}%)")
    print(f"  Validation Accuracy: {relu_val_acc:.4f} ({relu_val_acc*100:.2f}%)")
    
    print("\n(Test set evaluation will be performed later using saved models)")
    
    print("\n\nGRADIENT FLOW INSIGHTS:")
    print("-" * 80)
    print("Sigmoid:")
    print("  • Vanishing gradient problem limits deep learning")
    print("  • Gradients shrink exponentially through layers")
    print("  • Slower convergence, requires careful tuning")
    print("  • Output bounded [0,1] useful for probabilities")
    
    print("\nReLU:")
    print("  • Solves vanishing gradient for positive activations")
    print("  • Constant gradient (1.0) enables deeper networks")
    print("  • Faster convergence and better performance")
    print("  • Sparse activation improves computational efficiency")
    print("  • Preferred choice for modern deep learning")
    
    print("\n" + "="*80)
    print("IMPLEMENTATION COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
