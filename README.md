# Neural Network from Scratch

My study notes on building a neural network with only **NumPy**: no PyTorch, no TensorFlow. Everything is in one notebook, with a short explanation before each piece of code.

📓 **[Open the notebook](NN_from_scratch_refined.ipynb)**

```
FORWARD    X → Dense → ReLU → Dense → Softmax → Cross-entropy → Loss
BACKWARD   the same path in reverse, to get the gradient of every weight
UPDATE     the optimizer adjusts the weights, then repeat
```

## What's inside

| Part | Topics |
| :--- | :--- |
| **1. Forward pass** | neurons, layers, batches, broadcasting, ReLU, softmax |
| **2. Loss** | categorical cross-entropy, accuracy |
| **3. Calculus** | derivatives, partial derivatives, gradients, chain rule |
| **4. Backpropagation** | one neuron → a full layer → every class, softmax + cross-entropy shortcut |
| **5. Training** | the complete training loop, learning rate, loss landscape |
| **6. Optimizers** | learning rate decay, momentum, AdaGrad, RMSProp, Adam |
| **7. Generalization** | overfitting, data splits, k-fold, data leakage, L1/L2, dropout |
| **8. Cheat sheet** | all formulas, common mistakes, self-test questions |

**Short on time?** Read section 5.3 (the training loop) and Part 8 (the cheat sheet).

## Results

The task is to classify 2D points from three intertwined spirals (300 training points).

**Optimizers:** same network (2 → 64 → 3), same data, same starting weights, 10,000 epochs.

| Optimizer | Training accuracy | Training loss |
| :--- | :---: | :---: |
| SGD + decay | 72.0% | 0.731 |
| AdaGrad | 86.7% | 0.343 |
| RMSProp | 87.0% | 0.291 |
| SGD + momentum | 91.0% | 0.185 |
| **Adam** | **96.0%** | **0.082** |

**Regularization:** all trained with Adam, tested on 300 new points.

| Network | Train accuracy | Test accuracy | Test loss |
| :--- | :---: | :---: | :---: |
| 64 neurons, no regularization | 95.0% | 82.0% | 0.827 |
| 64 neurons, L2 | 95.0% | 80.7% | 0.550 |
| 64 neurons, L2 + 10× training data | 89.1% | 87.7% | 0.301 |
| 64 neurons, dropout 10% | 75.7% | 66.0% | 0.679 |
| 512 neurons, no dropout | 98.0% | 87.7% | 0.611 |
| 512 neurons, dropout 10% | 95.0% | 85.3% | 0.573 |

**Main takeaways**

- Adam reached the lowest training loss of the five optimizers.
- For the 64-neuron network, more training data improved test accuracy the most.
- L2 lowered the test loss, but not the number of wrong answers.
- Dropout hurt the small network (underfitting). It needs neurons to spare.

These numbers come from single runs with a fixed seed, so small differences aren't meaningful.

## Run it

```bash
git clone https://github.com/exploreanand/neural_network_from_scratch.git
cd neural_network_from_scratch

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install numpy matplotlib nnfs jupyter
jupyter notebook NN_from_scratch_refined.ipynb
```

Run the cells **from top to bottom**: some classes are redefined later with extra features. A full run takes a few minutes on a CPU, and no GPU is needed. All outputs are already saved, so you can also just read it.

## Built with

- [NumPy](https://numpy.org/): all the network code
- [Matplotlib](https://matplotlib.org/): plots
- [nnfs](https://pypi.org/project/nnfs/): the spiral dataset and repeatable random seeds
