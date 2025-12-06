"""
Bayesian Optimization for Hyperparameter Tuning
================================================
This script uses the bayesian-optimization package to fine-tune:
- Mini-batch size B ∈ [16, 1024]
- Activation function ∈ {ReLU, Sigmoid, Tanh}

For image classification on EMNIST digits dataset.

Reference: https://github.com/bayesian-optimization/BayesianOptimization
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
from bayes_opt import BayesianOptimization
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================================
# Data Loading and Preprocessing
# ============================================================================

def load_and_preprocess_data():
    """Load EMNIST data and preprocess it (digits only: classes 0-9)."""
    print("Loading data...")
    
    # Load federated training data
    train_data = np.load('train_data.npy', allow_pickle=True)
    test_data = np.load('test_data.npy', allow_pickle=True)
    
    # Aggregate all client data for training (filter for digits only: 0-9)
    all_train_images = []
    all_train_labels = []
    
    for client_id in range(len(train_data)):
        images = np.array(train_data[client_id]['images'])
        labels = np.array(train_data[client_id]['labels'])
        
        # Filter for digits only (labels 0-9)
        digit_mask = labels < 10
        images = images[digit_mask]
        labels = labels[digit_mask]
        
        if len(images) > 0:
            all_train_images.append(images)
            all_train_labels.append(labels)
    
    train_X = np.concatenate(all_train_images, axis=0)
    train_y = np.concatenate(all_train_labels, axis=0)
    
    # Extract test data (filter for digits only)
    test_X = np.array(test_data[0]['images'])
    test_y = np.array(test_data[0]['labels'])
    
    # Filter test data for digits only
    digit_mask = test_y < 10
    test_X = test_X[digit_mask]
    test_y = test_y[digit_mask]
    
    print(f"Total training samples (digits only): {train_X.shape[0]}")
    print(f"Total test samples (digits only): {test_X.shape[0]}")
    print(f"Image shape: {train_X.shape[1:]}")
    print(f"Number of classes: {len(np.unique(train_y))}")
    
    # Data is already normalized to [0, 1]
    # Ensure float32 type
    train_X = train_X.astype(np.float32)
    test_X = test_X.astype(np.float32)
    
    # Invert images (original has white background with dark digits)
    # Convert to dark background with light digits for better learning
    train_X = 1.0 - train_X
    test_X = 1.0 - test_X
    
    # Split training data into 80% train and 20% validation
    train_X, val_X, train_y, val_y = train_test_split(
        train_X, train_y, test_size=0.2, random_state=SEED, stratify=train_y
    )
    
    print(f"Training set: {train_X.shape[0]} samples")
    print(f"Validation set: {val_X.shape[0]} samples")
    print(f"Test set: {test_X.shape[0]} samples")
    
    return train_X, train_y, val_X, val_y, test_X, test_y


# ============================================================================
# Neural Network Model
# ============================================================================

class NeuralNetwork(nn.Module):
    """
    Simple feedforward neural network for digit classification.
    """
    def __init__(self, input_size, hidden_size, num_classes, activation='relu'):
        super(NeuralNetwork, self).__init__()
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, num_classes)
        
        # Set activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = self.flatten(x)
        x = self.activation(self.fc1(x))
        x = self.dropout(x)
        x = self.activation(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


# ============================================================================
# Training and Evaluation Functions
# ============================================================================

def train_model(model, train_loader, criterion, optimizer, device):
    """Train model for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())
    
    f1 = f1_score(all_labels, all_preds, average='macro')
    return total_loss / len(train_loader), f1


def evaluate_model(model, data_loader, device):
    """Evaluate model and return macro F1 score."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
    
    f1 = f1_score(all_labels, all_preds, average='macro')
    return f1


# ============================================================================
# Activation Function Encoding
# ============================================================================

# Map continuous value to discrete activation function
# activation_id: 0 -> relu, 1 -> sigmoid, 2 -> tanh
ACTIVATION_MAP = {0: 'relu', 1: 'sigmoid', 2: 'tanh'}

def decode_activation(activation_continuous):
    """
    Convert continuous activation parameter to discrete activation name.
    activation_continuous ∈ [0, 2] -> {relu, sigmoid, tanh}
    """
    # Round to nearest integer
    activation_id = int(round(activation_continuous))
    # Clamp to valid range
    activation_id = max(0, min(2, activation_id))
    return ACTIVATION_MAP[activation_id]


# ============================================================================
# Black-Box Function for Bayesian Optimization
# ============================================================================

class BlackBoxFunction:
    """
    Black-box function that trains a neural network with given hyperparameters
    and returns the validation F1 score.
    """
    
    def __init__(self, train_X, train_y, val_X, val_y, num_epochs=15):
        self.train_X = train_X
        self.train_y = train_y
        self.val_X = val_X
        self.val_y = val_y
        self.num_epochs = num_epochs
        self.evaluation_count = 0
    
    def __call__(self, batch_size, activation_id):
        """
        Evaluate the model with given hyperparameters.
        
        Args:
            batch_size: Continuous value in [16, 1024], will be converted to int
            activation_id: Continuous value in [0, 2], will be mapped to activation
        
        Returns:
            Validation F1 score (to be maximized)
        """
        self.evaluation_count += 1
        
        # Convert parameters
        batch_size = int(round(batch_size))
        activation = decode_activation(activation_id)
        
        print(f"\n  Evaluation {self.evaluation_count}: batch_size={batch_size}, activation={activation}")
        
        # Prepare data loaders
        train_dataset = TensorDataset(
            torch.FloatTensor(self.train_X).unsqueeze(1),
            torch.LongTensor(self.train_y)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(self.val_X).unsqueeze(1),
            torch.LongTensor(self.val_y)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Calculate input size
        input_size = self.train_X.shape[1] * self.train_X.shape[2]
        num_classes = len(np.unique(self.train_y))
        hidden_size = 256
        
        # Initialize model
        model = NeuralNetwork(input_size, hidden_size, num_classes, activation).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        
        # Training loop
        for epoch in range(self.num_epochs):
            train_loss, train_f1 = train_model(model, train_loader, criterion, optimizer, device)
        
        # Final validation F1
        val_f1 = evaluate_model(model, val_loader, device)
        print(f"  -> Validation F1: {val_f1:.4f}")
        
        return val_f1


# ============================================================================
# Train Final Model
# ============================================================================

def train_final_model(batch_size, activation, train_X, train_y, val_X, val_y, 
                      test_X, test_y, num_epochs=50):
    """
    Train the final model with selected hyperparameters.
    Use combined training and validation data.
    Returns training F1 history and test F1 score.
    """
    print("\n" + "="*60)
    print("Training Final Model with Best Hyperparameters")
    print("="*60)
    print(f"Batch Size: {batch_size}")
    print(f"Activation: {activation}")
    print(f"Epochs: {num_epochs}")
    
    # Combine training and validation data
    full_train_X = np.concatenate([train_X, val_X], axis=0)
    full_train_y = np.concatenate([train_y, val_y], axis=0)
    
    # Prepare data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(full_train_X).unsqueeze(1),
        torch.LongTensor(full_train_y)
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(test_X).unsqueeze(1),
        torch.LongTensor(test_y)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Calculate input size
    input_size = full_train_X.shape[1] * full_train_X.shape[2]
    num_classes = len(np.unique(full_train_y))
    hidden_size = 256
    
    # Initialize model
    model = NeuralNetwork(input_size, hidden_size, num_classes, activation).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    
    # Training loop with history tracking
    train_f1_history = []
    
    for epoch in range(num_epochs):
        train_loss, train_f1 = train_model(model, train_loader, criterion, optimizer, device)
        train_f1_history.append(train_f1)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Train F1: {train_f1:.4f}")
    
    # Evaluate on test data
    test_f1 = evaluate_model(model, test_loader, device)
    
    print(f"\nFinal Test F1 Score: {test_f1:.4f}")
    
    return train_f1_history, test_f1


def plot_training_history(train_f1_history, save_path='bo_training_history.png'):
    """Plot training F1 score vs epochs."""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_f1_history) + 1)
    
    plt.plot(epochs, train_f1_history, 'b-', linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training F1 Score (Macro)', fontsize=12)
    plt.title('Bayesian Optimization: Final Model Training F1 Score vs Epochs', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history plot saved to {save_path}")


# ============================================================================
# Main Execution
# ============================================================================

def main():
    # Load and preprocess data
    train_X, train_y, val_X, val_y, test_X, test_y = load_and_preprocess_data()
    
    # Create the black-box function
    black_box = BlackBoxFunction(
        train_X=train_X,
        train_y=train_y,
        val_X=val_X,
        val_y=val_y,
        num_epochs=15  # Epochs per evaluation
    )
    
    # Define the parameter bounds for Bayesian Optimization
    # batch_size: [16, 1024]
    # activation_id: [0, 2] -> maps to {relu, sigmoid, tanh}
    pbounds = {
        'batch_size': (16, 1024),
        'activation_id': (0, 2)
    }
    
    print("\n" + "="*60)
    print("Starting Bayesian Optimization")
    print("="*60)
    print(f"Parameter bounds:")
    print(f"  - batch_size: [16, 1024]")
    print(f"  - activation_id: [0, 2] -> {{relu, sigmoid, tanh}}")
    
    # Initialize Bayesian Optimization
    optimizer = BayesianOptimization(
        f=black_box,
        pbounds=pbounds,
        random_state=SEED,
        verbose=2  # Print progress
    )
    
    # Run optimization
    # init_points: random exploration
    # n_iter: bayesian optimization iterations
    optimizer.maximize(
        init_points=5,   # Initial random exploration
        n_iter=15        # Bayesian optimization iterations
    )
    
    # Get the best result
    best_params = optimizer.max['params']
    best_batch_size = int(round(best_params['batch_size']))
    best_activation = decode_activation(best_params['activation_id'])
    best_val_f1 = optimizer.max['target']
    
    print("\n" + "="*60)
    print("Bayesian Optimization Complete!")
    print("="*60)
    print(f"\nBest Hyperparameters Found:")
    print(f"  Batch Size: {best_batch_size}")
    print(f"  Activation: {best_activation}")
    print(f"  Validation F1 Score: {best_val_f1:.4f}")
    
    # Print all iterations
    print("\n--- All Evaluations ---")
    print(f"{'Iter':<6}{'Batch Size':<12}{'Activation':<12}{'Val F1':<10}")
    print("-" * 40)
    for i, res in enumerate(optimizer.res):
        bs = int(round(res['params']['batch_size']))
        act = decode_activation(res['params']['activation_id'])
        f1 = res['target']
        print(f"{i+1:<6}{bs:<12}{act:<12}{f1:.4f}")
    
    # Train final model with best hyperparameters
    train_f1_history, test_f1 = train_final_model(
        batch_size=best_batch_size,
        activation=best_activation,
        train_X=train_X,
        train_y=train_y,
        val_X=val_X,
        val_y=val_y,
        test_X=test_X,
        test_y=test_y,
        num_epochs=50
    )
    
    # Plot training history
    plot_training_history(train_f1_history, save_path='bo_training_history.png')
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY - Bayesian Optimization Results")
    print("="*60)
    print(f"Best Hyperparameters Found:")
    print(f"  - Mini-batch Size: {best_batch_size}")
    print(f"  - Activation Function: {best_activation.upper()}")
    print(f"  - Validation F1 Score: {best_val_f1:.4f}")
    print(f"\nFinal Model Test F1 Score: {test_f1:.4f}")
    print("="*60)
    
    # ========================================================================
    # Comparison with Genetic Algorithm
    # ========================================================================
    print("\n" + "="*60)
    print("COMPARISON: Genetic Algorithm vs Bayesian Optimization")
    print("="*60)
    
    print("""
┌─────────────────────────────────────────────────────────────────┐
│                    Method Comparison                            │
├─────────────────────────────────────────────────────────────────┤
│ Aspect              │ Genetic Algorithm  │ Bayesian Optimization│
├─────────────────────┼────────────────────┼──────────────────────┤
│ Search Strategy     │ Population-based   │ Model-based          │
│                     │ evolutionary       │ probabilistic        │
├─────────────────────┼────────────────────┼──────────────────────┤
│ Sample Efficiency   │ Lower (evaluates   │ Higher (uses         │
│                     │ many candidates)   │ surrogate model)     │
├─────────────────────┼────────────────────┼──────────────────────┤
│ Parallelization     │ Easy (evaluate     │ Harder (sequential   │
│                     │ population in      │ by nature)           │
│                     │ parallel)          │                      │
├─────────────────────┼────────────────────┼──────────────────────┤
│ Categorical Params  │ Native support     │ Requires encoding    │
├─────────────────────┼────────────────────┼──────────────────────┤
│ Exploration vs      │ Controlled by      │ Automatic via        │
│ Exploitation        │ mutation/crossover │ acquisition function │
├─────────────────────┼────────────────────┼──────────────────────┤
│ Implementation      │ From scratch       │ Uses library         │
│                     │ (more control)     │ (less code)          │
└─────────────────────┴────────────────────┴──────────────────────┘

Pros of Genetic Algorithm:
  1. Naturally handles discrete/categorical parameters
  2. Can easily parallelize fitness evaluations
  3. Maintains population diversity for broader search
  4. Simple to understand and implement
  5. No assumptions about objective function smoothness

Cons of Genetic Algorithm:
  1. Requires more function evaluations
  2. Many hyperparameters (population size, mutation rate, etc.)
  3. May converge prematurely to local optima
  4. Less sample efficient

Pros of Bayesian Optimization:
  1. Sample efficient - uses probabilistic model
  2. Balances exploration/exploitation automatically
  3. Works well with expensive black-box functions
  4. Provides uncertainty estimates
  5. Fewer evaluations needed to find good solutions

Cons of Bayesian Optimization:
  1. Requires encoding for categorical parameters
  2. Harder to parallelize
  3. Overhead of fitting Gaussian Process
  4. May struggle with high-dimensional spaces
  5. Depends on kernel choice for GP
""")
    
    return best_batch_size, best_activation, test_f1


if __name__ == "__main__":
    main()

