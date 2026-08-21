# Neural Network Implementation for XOR Gate

A from-scratch implementation of a **multi-layer neural network** that learns the XOR function using **forward propagation, sigmoid activation, squared-error loss, backpropagation, and iterative weight and bias updates**.

The project was built to understand what actually happens inside a neural network during training rather than relying on a high-level machine learning framework.

---

## 🧠 The XOR Problem

The XOR (Exclusive OR) function produces `1` when the two inputs are different and `0` when they are the same.

| Input 1 | Input 2 | Expected Output |
|:-------:|:-------:|:----------------:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

XOR is an important example in neural networks because its outputs are **not linearly separable**. A simple single-layer perceptron cannot solve it, so a hidden layer with nonlinear activation is required.

---

## 🏗️ Neural Network Architecture

The network consists of:

- **Input layer** — receives the two binary inputs
- **Hidden layer** — transforms the inputs into nonlinear representations
- **Output layer** — produces the final XOR prediction
- **Sigmoid activation** — introduces non-linearity into the network

![Neural Network Architecture](assets/architecture.png)

The network performs the following transformation:

```text
Input
  ↓
Hidden Layer
  ↓
Output Layer
  ↓
Prediction
```

---

## 🔄 Forward Propagation

Forward propagation is the process of passing the input through the network to generate a prediction.

![Forward Propagation](assets/forward.png)

### 1. Calculate Hidden Activations

The weighted sum for the hidden layer is calculated as:

```text
zh = W₁X + b₁
```

The sigmoid activation function is then applied:

```text
ah = σ(zh)
```

where:

```text
σ(x) = 1 / (1 + e⁻ˣ)
```

### 2. Calculate Output

The hidden activations are passed to the output layer:

```text
zo = W₂ah + b₂
```

The final prediction is:

```text
ŷ = σ(zo)
```

The sigmoid function produces a value between `0` and `1`, which can be interpreted as the network's prediction for the XOR output.

---

## 📉 Loss Function

After making a prediction, the network needs to determine **how wrong it is**.

For this project, squared-error loss is used:

![Loss Function](assets/loss.png)

```text
L = ½(y - ŷ)²
```

where:

- `y` = expected XOR output
- `ŷ` = predicted output

A lower loss means that the prediction is closer to the expected result.

The loss is differentiable, which allows its gradients to be calculated during backpropagation.

---

## ⬅️ Backpropagation

Once the loss has been calculated, the network works backwards to determine how each parameter contributed to the error.

![Backpropagation](assets/back.png)

The general process is:

```text
Output Error
     ↓
Calculate Output Gradient
     ↓
Propagate Error Backwards
     ↓
Calculate Hidden Gradients
     ↓
Calculate Weight & Bias Gradients
     ↓
Update Parameters
```

The implementation manually calculates these gradients using NumPy rather than relying on automatic differentiation.

---

## 🔧 Updating the Weights

The calculated gradients are used to update the network parameters.

The update follows the basic gradient-descent rule:

```text
W ← W - η × dW
b ← b - η × db
```

where:

- `W` = weight
- `b` = bias
- `dW` = gradient of the weight
- `db` = gradient of the bias
- `η` = learning rate

The learning rate used in this implementation is:

```text
learning_rate = 0.1
```

---

## 🔁 Training Process

The entire learning process is repeated for many cycles:

```text
Initialize Weights & Biases
          ↓
    Forward Propagation
          ↓
       Calculate Loss
          ↓
     Backpropagation
          ↓
   Update Parameters
          ↓
        Repeat
```

The implementation runs for:

```text
100,000 training cycles
```

During training, the weights and biases gradually change as the network attempts to minimize the loss.

### Parameter Updates

The following visualization shows how the network parameters change during training.

![Neural Network Training - Parameter Updates](assets/action1.png)

The updated parameters continue changing until the network reaches a set of parameters that produces accurate XOR predictions.

![Neural Network Training - Parameter Progression](assets/action2.png)

---

## 📊 Training Results

The training process successfully reduces the loss over time.

| Epoch | Average Loss |
|------:|-------------:|
| 0 | 0.126233 |
| 10,000 | 0.059048 |
| 30,000 | 0.001685 |
| 60,000 | 0.000570 |
| 80,000 | 0.000388 |
| 90,000 | 0.000333 |

The loss falls from `0.126233` at the beginning of training to `0.000333` by epoch `90,000`.

This shows that the network is progressively learning the XOR mapping.

---

## 🎯 Final Predictions

After training, the network produces predictions close to the expected XOR outputs.

```text
Input       Prediction
----------------------
[0, 0]      0.020
[1, 0]      0.977
[0, 1]      0.973
[1, 1]      0.027
```

Using `0.5` as the classification threshold:

```text
[0, 0] → 0
[1, 0] → 1
[0, 1] → 1
[1, 1] → 0
```

Therefore, the trained network successfully learns the XOR function.

![Final Predictions](assets/pass.png)

---

## 💻 Implementation

The neural network is implemented from scratch using Python and NumPy.

The core implementation includes:

- XOR dataset
- Sigmoid activation function
- Sigmoid derivative
- Weight and bias initialization
- Forward propagation
- Squared-error loss
- Backpropagation
- Gradient calculation
- Weight and bias updates
- Training loop
- Training progress logging
- Final predictions

No high-level neural-network library is used for the actual learning process.

---

## 🛠️ Technologies Used

- **Python**
- **NumPy**

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Enter the project directory

```bash
cd YOUR_REPOSITORY
```

### 3. Install NumPy

```bash
pip install numpy
```

### 4. Run the program

```bash
python your_file.py
```

The program will display training information and the final predictions.

---

## 📁 Project Structure

```text
.
├── README.md
├── your_file.py
└── assets/
    ├── architecture.png
    ├── forward.png
    ├── loss.png
    ├── back.png
    ├── action1.png
    ├── action2.png
    └── pass.png
```

---

## 📚 Concepts Demonstrated

This project was created to understand the fundamental mechanics behind neural networks.

### Neural Network Fundamentals

- Neurons
- Weights
- Biases
- Activation functions
- Hidden layers
- Forward propagation

### Learning

- Loss functions
- Gradients
- Backpropagation
- Gradient descent
- Parameter updates
- Convergence

### Mathematical Operations

- Matrix multiplication
- Derivatives
- Sigmoid function
- Gradient calculation

---

## 🔮 Possible Improvements

Some possible extensions to the project are:

- Visualize the loss curve
- Visualize the decision boundary
- Add different activation functions
- Experiment with different learning rates
- Implement other loss functions
- Add configurable network architectures
- Train the network on larger datasets
- Create an interactive visualization of forward and backward propagation

---

## 📌 Key Takeaway

Although XOR is a very small problem, this project demonstrates the fundamental learning cycle used by much larger neural networks:

```text
Make a prediction
       ↓
Measure the error
       ↓
Calculate gradients
       ↓
Update parameters
       ↓
Repeat
```

Understanding this process provides a foundation for understanding more complex neural networks and modern deep-learning systems.

---

## 📄 License

This project is intended for educational and experimentation purposes.
