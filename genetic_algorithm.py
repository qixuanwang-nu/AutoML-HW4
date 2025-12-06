"""
Genetic Algorithm for Hyperparameter Tuning
============================================
This script implements a Genetic Algorithm to fine-tune:
- Mini-batch size B ∈ [16, 1024]
- Activation function ∈ {ReLU, Sigmoid, Tanh}

For image classification on EMNIST digits dataset.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
import random
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)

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


def train_and_evaluate(batch_size, activation, train_X, train_y, val_X, val_y, 
                       num_epochs=15, verbose=False):
    """
    Train a model with given hyperparameters and return validation F1 score.
    """
    # Prepare data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(train_X).unsqueeze(1),  # Add channel dimension
        torch.LongTensor(train_y)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(val_X).unsqueeze(1),
        torch.LongTensor(val_y)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Calculate input size
    input_size = train_X.shape[1] * train_X.shape[2]
    num_classes = len(np.unique(train_y))
    hidden_size = 256
    
    # Initialize model
    model = NeuralNetwork(input_size, hidden_size, num_classes, activation).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    
    # Training loop
    for epoch in range(num_epochs):
        train_loss, train_f1 = train_model(model, train_loader, criterion, optimizer, device)
        if verbose and (epoch + 1) % 5 == 0:
            val_f1 = evaluate_model(model, val_loader, device)
            print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, "
                  f"Train F1: {train_f1:.4f}, Val F1: {val_f1:.4f}")
    
    # Final validation F1
    val_f1 = evaluate_model(model, val_loader, device)
    return val_f1


# ============================================================================
# Genetic Algorithm Implementation
# ============================================================================

# Activation function encoding
ACTIVATION_MAP = {0: 'relu', 1: 'sigmoid', 2: 'tanh'}
ACTIVATION_REVERSE_MAP = {'relu': 0, 'sigmoid': 1, 'tanh': 2}

class Individual:
    """
    Represents an individual in the genetic algorithm population.
    Chromosome: [batch_size (int), activation_id (int)]
    """
    def __init__(self, batch_size=None, activation_id=None, age=0):
        if batch_size is None:
            # Random initialization using log scale for better coverage
            # This gives better coverage across the [16, 1024] range
            log_min, log_max = np.log(16), np.log(1024)
            self.batch_size = int(np.exp(random.uniform(log_min, log_max)))
        else:
            self.batch_size = batch_size
        
        if activation_id is None:
            self.activation_id = random.randint(0, 2)
        else:
            self.activation_id = activation_id
        
        self.age = age
        self.fitness = None
    
    @property
    def activation(self):
        return ACTIVATION_MAP[self.activation_id]
    
    def __repr__(self):
        return f"Individual(batch_size={self.batch_size}, activation={self.activation}, fitness={self.fitness:.4f if self.fitness else 'N/A'}, age={self.age})"


class GeneticAlgorithm:
    """
    Genetic Algorithm for hyperparameter optimization.
    
    Features:
    - Roulette wheel selection
    - One-point crossover
    - Age-based selection
    """
    
    def __init__(self, population_size=10, max_generations=15, 
                 crossover_rate=0.8, mutation_rate=0.2, max_age=5,
                 train_X=None, train_y=None, val_X=None, val_y=None):
        self.population_size = population_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.max_age = max_age
        
        # Data for fitness evaluation
        self.train_X = train_X
        self.train_y = train_y
        self.val_X = val_X
        self.val_y = val_y
        
        # History tracking
        self.avg_fitness_history = []
        self.max_fitness_history = []
        self.best_individual = None
        
        # Initialize population
        self.population = self._initialize_population()
    
    def _initialize_population(self):
        """Initialize random population."""
        population = []
        for _ in range(self.population_size):
            individual = Individual()
            population.append(individual)
        return population
    
    def _evaluate_fitness(self, individual):
        """Evaluate fitness (validation F1 score) for an individual."""
        if individual.fitness is not None:
            return individual.fitness
        
        f1 = train_and_evaluate(
            batch_size=individual.batch_size,
            activation=individual.activation,
            train_X=self.train_X,
            train_y=self.train_y,
            val_X=self.val_X,
            val_y=self.val_y,
            num_epochs=10,  # Reduced epochs for faster evaluation
            verbose=False
        )
        individual.fitness = f1
        return f1
    
    def _evaluate_population(self):
        """Evaluate fitness for all individuals in population."""
        for individual in self.population:
            self._evaluate_fitness(individual)
    
    def _roulette_selection(self):
        """
        Roulette wheel selection based on fitness scores.
        Returns two selected parents.
        """
        # Get fitness values (ensure positive)
        fitness_values = np.array([ind.fitness for ind in self.population])
        min_fitness = fitness_values.min()
        
        # Shift to make all values positive
        shifted_fitness = fitness_values - min_fitness + 1e-6
        
        # Calculate selection probabilities
        total_fitness = shifted_fitness.sum()
        probabilities = shifted_fitness / total_fitness
        
        # Select two parents
        indices = np.random.choice(
            len(self.population), 
            size=2, 
            replace=False, 
            p=probabilities
        )
        
        return self.population[indices[0]], self.population[indices[1]]
    
    def _one_point_crossover(self, parent1, parent2):
        """
        One-point crossover between two parents.
        Since we have only 2 genes, crossover point is between them.
        """
        if random.random() > self.crossover_rate:
            # No crossover, return copies of parents
            child1 = Individual(parent1.batch_size, parent1.activation_id, age=0)
            child2 = Individual(parent2.batch_size, parent2.activation_id, age=0)
        else:
            # Crossover: swap activation functions
            child1 = Individual(parent1.batch_size, parent2.activation_id, age=0)
            child2 = Individual(parent2.batch_size, parent1.activation_id, age=0)
        
        return child1, child2
    
    def _mutate(self, individual):
        """
        Apply mutation to an individual.
        Randomly modify batch_size or activation with mutation probability.
        """
        mutated = False
        
        # Mutate batch size using log-scale perturbation
        if random.random() < self.mutation_rate:
            # Use multiplicative noise for better exploration
            factor = np.exp(np.random.normal(0, 0.5))  # ~0.6x to ~1.6x
            new_batch_size = int(individual.batch_size * factor)
            # Clamp to valid range
            individual.batch_size = max(16, min(1024, new_batch_size))
            mutated = True
        
        # Mutate activation
        if random.random() < self.mutation_rate:
            # Change to a different activation
            current = individual.activation_id
            new_activation = random.choice([a for a in range(3) if a != current])
            individual.activation_id = new_activation
            mutated = True
        
        # Reset fitness after mutation
        if mutated:
            individual.fitness = None
        
        return individual
    
    def _age_based_selection(self, combined_population):
        """
        Age-based selection: Remove individuals that exceed max age.
        Select top individuals based on fitness from remaining.
        """
        # Increment age for existing individuals
        for ind in combined_population:
            if ind.fitness is not None:  # Already evaluated
                ind.age += 1
        
        # Remove individuals exceeding max age
        valid_population = [ind for ind in combined_population if ind.age <= self.max_age]
        
        # If too few valid individuals, keep all
        if len(valid_population) < self.population_size:
            valid_population = combined_population
        
        # Sort by fitness and select top individuals
        valid_population.sort(key=lambda x: x.fitness if x.fitness else 0, reverse=True)
        
        return valid_population[:self.population_size]
    
    def evolve(self):
        """Run the genetic algorithm evolution."""
        print("\n" + "="*60)
        print("Starting Genetic Algorithm Evolution")
        print("="*60)
        
        for generation in range(self.max_generations):
            print(f"\n--- Generation {generation + 1}/{self.max_generations} ---")
            
            # Evaluate fitness for all individuals
            self._evaluate_population()
            
            # Record statistics
            fitness_values = [ind.fitness for ind in self.population]
            avg_fitness = np.mean(fitness_values)
            max_fitness = np.max(fitness_values)
            self.avg_fitness_history.append(avg_fitness)
            self.max_fitness_history.append(max_fitness)
            
            # Track best individual
            best_in_gen = max(self.population, key=lambda x: x.fitness)
            if self.best_individual is None or best_in_gen.fitness > self.best_individual.fitness:
                self.best_individual = Individual(
                    best_in_gen.batch_size, 
                    best_in_gen.activation_id, 
                    best_in_gen.age
                )
                self.best_individual.fitness = best_in_gen.fitness
            
            # Show population diversity
            batch_sizes = [ind.batch_size for ind in self.population]
            activations = [ind.activation for ind in self.population]
            print(f"Avg Fitness: {avg_fitness:.4f}, Max Fitness: {max_fitness:.4f}")
            print(f"Best: batch_size={best_in_gen.batch_size}, activation={best_in_gen.activation}")
            print(f"Population batch sizes: min={min(batch_sizes)}, max={max(batch_sizes)}, "
                  f"activations={set(activations)}")
            
            # Create offspring through selection, crossover, and mutation
            offspring = []
            while len(offspring) < self.population_size:
                # Selection
                parent1, parent2 = self._roulette_selection()
                
                # Crossover
                child1, child2 = self._one_point_crossover(parent1, parent2)
                
                # Mutation
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)
                
                offspring.extend([child1, child2])
            
            # Combine parents and offspring
            combined = self.population + offspring[:self.population_size]
            
            # Age-based selection
            self.population = self._age_based_selection(combined)
        
        # Final evaluation
        self._evaluate_population()
        fitness_values = [ind.fitness for ind in self.population]
        self.avg_fitness_history.append(np.mean(fitness_values))
        self.max_fitness_history.append(np.max(fitness_values))
        
        print("\n" + "="*60)
        print("Evolution Complete!")
        print("="*60)
        print(f"\nBest Individual Found:")
        print(f"  Batch Size: {self.best_individual.batch_size}")
        print(f"  Activation: {self.best_individual.activation}")
        print(f"  Validation F1 Score: {self.best_individual.fitness:.4f}")
        
        return self.best_individual


def plot_fitness_history(avg_fitness, max_fitness, save_path='ga_fitness_history.png'):
    """Plot the fitness history over generations."""
    plt.figure(figsize=(10, 6))
    generations = range(1, len(avg_fitness) + 1)
    
    plt.plot(generations, avg_fitness, 'b-o', label='Average Fitness', linewidth=2, markersize=6)
    plt.plot(generations, max_fitness, 'r-s', label='Highest Fitness', linewidth=2, markersize=6)
    
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Fitness (Validation F1 Score)', fontsize=12)
    plt.title('Genetic Algorithm: Fitness vs Generation', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Fitness history plot saved to {save_path}")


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


def plot_training_history(train_f1_history, save_path='ga_training_history.png'):
    """Plot training F1 score vs epochs."""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_f1_history) + 1)
    
    plt.plot(epochs, train_f1_history, 'g-', linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training F1 Score (Macro)', fontsize=12)
    plt.title('Final Model: Training F1 Score vs Epochs', fontsize=14)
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
    
    # Initialize and run Genetic Algorithm
    ga = GeneticAlgorithm(
        population_size=12,      # Population size
        max_generations=15,      # Number of generations
        crossover_rate=0.7,      # Crossover probability
        mutation_rate=0.3,       # Mutation probability
        max_age=5,               # Maximum age for age-based selection
        train_X=train_X,
        train_y=train_y,
        val_X=val_X,
        val_y=val_y
    )
    
    # Run evolution
    best_individual = ga.evolve()
    
    # Plot fitness history
    plot_fitness_history(
        ga.avg_fitness_history, 
        ga.max_fitness_history,
        save_path='ga_fitness_history.png'
    )
    
    # Train final model with best hyperparameters
    train_f1_history, test_f1 = train_final_model(
        batch_size=best_individual.batch_size,
        activation=best_individual.activation,
        train_X=train_X,
        train_y=train_y,
        val_X=val_X,
        val_y=val_y,
        test_X=test_X,
        test_y=test_y,
        num_epochs=50
    )
    
    # Plot training history
    plot_training_history(train_f1_history, save_path='ga_training_history.png')
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY - Genetic Algorithm Results")
    print("="*60)
    print(f"Best Hyperparameters Found:")
    print(f"  - Mini-batch Size: {best_individual.batch_size}")
    print(f"  - Activation Function: {best_individual.activation.upper()}")
    print(f"  - Validation F1 Score: {best_individual.fitness:.4f}")
    print(f"\nFinal Model Test F1 Score: {test_f1:.4f}")
    print("="*60)


if __name__ == "__main__":
    main()

