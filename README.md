# Hyperparameter Tuning for Image Classification

This project implements two hyperparameter tuning algorithms for image classification on the Federated EMNIST dataset (digits only, 10 classes).

## Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Dataset

The dataset files should be in the same directory:
- `train_data.npy` - Federated training data
- `test_data.npy` - Test data

## How to Run

### Part 1: Genetic Algorithm

```bash
python genetic_algorithm.py
```

**Output files:**
- `ga_fitness_history.png` - Average and highest fitness vs generation
- `ga_training_history.png` - Training F1 score vs epochs

### Part 2: Bayesian Optimization

```bash
python bayesian_optimization.py
```

**Output files:**
- `bo_training_history.png` - Training F1 score vs epochs

---

# Part 1: Genetic Algorithm Results

## Algorithm Implementation

The Genetic Algorithm was implemented from scratch with the following components:

- **Selection:** Roulette wheel selection (probability proportional to fitness)
- **Crossover:** One-point crossover between parent chromosomes
- **Mutation:** Log-scale perturbation for batch size, random selection for activation
- **Age-based Selection:** Individuals exceeding max age are removed

**Parameters:**
- Population size: 12
- Generations: 15
- Crossover rate: 0.7
- Mutation rate: 0.3
- Max age: 5

## Fitness vs Generation Plot

![GA Fitness History](ga_fitness_history.png)

The plot shows the evolution of fitness scores over 15 generations:
- **Blue line:** Average fitness of the population
- **Red line:** Highest fitness in each generation

The algorithm improved from ~0.915 average fitness in generation 1 to ~0.938 by generation 7, demonstrating the evolutionary improvement process.

## Best Hyperparameters Found

| Parameter | Value |
|-----------|-------|
| **Mini-batch Size** | 23 |
| **Activation Function** | ReLU |
| **Validation F1 Score** | 0.9641 |

## Training F1 Score vs Epochs

![GA Training History](ga_training_history.png)

The final model was trained on combined training and validation data for 50 epochs. The training F1 score increased rapidly in the first 10 epochs and converged to ~0.99 by epoch 30.

## Test F1 Score

| Metric | Value |
|--------|-------|
| **Test F1 Score (Macro)** | **0.9736** |

---

# Part 2: Bayesian Optimization Results

## Algorithm Implementation

Bayesian Optimization was implemented using the [bayesian-optimization](https://github.com/bayesian-optimization/BayesianOptimization) package. The black-box function returns the validation F1 score after training a model with the specified hyperparameters.

**Parameters:**
- Initial random points: 5
- Bayesian optimization iterations: 15
- Total evaluations: 20

**Parameter encoding:**
- `batch_size`: Continuous [16, 1024] → rounded to integer
- `activation_id`: Continuous [0, 2] → mapped to {relu, sigmoid, tanh}

## Progress Output

```
|   iter    |  target   | batch_size | activation |
---------------------------------------------------
|  1        |  0.9070   |    394     |   tanh     |
|  2        |  0.0206   |    754     |   sigmoid  |
|  3        |  0.9590   |    173     |   relu     |
|  4        |  0.9506   |     75     |   tanh     |
|  5        |  0.1036   |    622     |   sigmoid  |
|  6        |  0.6061   |    174     |   sigmoid  |
|  7        |  0.9590   |    172     |   relu     |
|  8        |  0.9427   |     78     |   tanh     |
|  9        |  0.9688   |     71     |   relu     |
| 10        |  0.9502   |     67     |   tanh     |
| 11        |  0.9697   |     63     |   relu     |
| 12        |  0.9488   |     60     |   tanh     |
| 13        |  0.9698   |     55     |   relu     |  ← Best
| 14        |  0.9515   |     52     |   tanh     |
| 15        |  0.9670   |     47     |   relu     |
| 16        |  0.9501   |     43     |   tanh     |
| 17        |  0.9639   |     39     |   relu     |
| 18        |  0.9526   |     36     |   tanh     |
| 19        |  0.9672   |     32     |   relu     |
| 20        |  0.9508   |     28     |   tanh     |
===================================================
```

## Best Hyperparameters Found

| Parameter | Value |
|-----------|-------|
| **Mini-batch Size** | 55 |
| **Activation Function** | ReLU |
| **Validation F1 Score** | 0.9698 |

## Training F1 Score vs Epochs

![BO Training History](bo_training_history.png)

The final model trained for 50 epochs shows rapid convergence, reaching ~0.97 F1 by epoch 10 and ~0.995 by epoch 50.

## Test F1 Score

| Metric | Value |
|--------|-------|
| **Test F1 Score (Macro)** | **0.9853** |

---

# Comparison: Genetic Algorithm vs Bayesian Optimization

## Results Summary

| Metric | Genetic Algorithm | Bayesian Optimization |
|--------|-------------------|----------------------|
| Best Batch Size | 23 | 55 |
| Best Activation | ReLU | ReLU |
| Validation F1 | 0.9641 | 0.9698 |
| **Test F1** | **0.9736** | **0.9853** |
| Total Evaluations | ~180 | 20 |

## Discussion

### Genetic Algorithm

**Pros:**
1. **Native categorical support:** Handles discrete parameters (activation functions) naturally without encoding
2. **Parallelizable:** Population members can be evaluated simultaneously
3. **Global search:** Maintains diversity through population, reducing risk of local optima
4. **No assumptions:** Works without assumptions about objective function smoothness
5. **Interpretable:** Evolution process is intuitive to understand

**Cons:**
1. **Sample inefficient:** Requires many function evaluations (~180 in our case)
2. **Many hyperparameters:** Population size, mutation rate, crossover rate, max age all need tuning
3. **Premature convergence:** May converge too quickly if diversity is not maintained
4. **Computationally expensive:** Each generation requires evaluating entire population

### Bayesian Optimization

**Pros:**
1. **Sample efficient:** Found better solution with only 20 evaluations vs ~180
2. **Principled exploration:** Gaussian Process provides uncertainty estimates for intelligent exploration
3. **Automatic trade-off:** Acquisition function balances exploration and exploitation
4. **Fewer hyperparameters:** Mainly just number of iterations to configure
5. **Well-suited for expensive functions:** Ideal when each evaluation is costly

**Cons:**
1. **Categorical encoding required:** Activation function needed continuous encoding
2. **Sequential nature:** Difficult to parallelize as each step depends on previous results
3. **GP overhead:** Fitting Gaussian Process adds computational cost
4. **Scalability:** Struggles with high-dimensional parameter spaces
5. **Kernel sensitivity:** Performance depends on appropriate kernel choice

### Conclusion

Both methods found **ReLU** as the optimal activation function, confirming its effectiveness for this classification task. Bayesian Optimization achieved slightly better performance (0.9853 vs 0.9736 test F1) with significantly fewer evaluations (20 vs ~180), demonstrating its sample efficiency. However, Genetic Algorithm offers advantages in parallelization and native handling of categorical parameters. For expensive black-box optimization with few parameters, Bayesian Optimization is preferred; for problems with many categorical variables or when parallelization is critical, Genetic Algorithm may be more suitable.

