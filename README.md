# LeNet-Inspired CNN Implementation with PyTorch

This repository contains my practical implementation of the main ideas behind the LeNet-5 convolutional neural network.

I created this project while studying the paper:

> **Gradient-Based Learning Applied to Document Recognition**  
> Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haffner

Instead of only reading the paper, I wanted to implement its core concepts step by step and observe how convolution, pooling, forward propagation, backpropagation, and gradient descent work in practice.

---

## Project Goal

The main goal of this project was to turn the concepts I learned from the paper into a working image-classification model.

Through this project, I wanted to:

- Understand convolutional neural networks through implementation
- Build a LeNet-inspired architecture using PyTorch
- Train the model on handwritten digit images
- Follow tensor dimensions through every layer
- Understand how feature extraction works
- Implement forward propagation
- Calculate classification loss
- Apply backpropagation
- Update model parameters using gradient descent
- Evaluate the model on unseen test data

---

## Dataset

The model was trained and evaluated using the **MNIST handwritten digit dataset**.

MNIST contains grayscale images of handwritten digits from `0` to `9`.

- Training images: `60,000`
- Test images: `10,000`
- Number of classes: `10`
- Image size: `28 × 28`
- Number of input channels: `1`

The dataset is downloaded automatically through `torchvision`.

---

## Model Architecture

The implemented model follows a LeNet-inspired architecture:

```text
Input
1 × 28 × 28

↓ Convolution
Conv2d: 1 → 6
Kernel size: 5 × 5

↓ Activation
Tanh

↓ Pooling
Average Pooling: 2 × 2

↓ Convolution
Conv2d: 6 → 16
Kernel size: 5 × 5

↓ Activation
Tanh

↓ Pooling
Average Pooling: 2 × 2

↓ Flatten
16 × 4 × 4 = 256 features

↓ Fully Connected
256 → 120

↓ Activation
Tanh

↓ Fully Connected
120 → 84

↓ Activation
Tanh

↓ Output Layer
84 → 10
```

The output layer produces ten scores, one for each digit class from `0` to `9`.

---

## Tensor Shapes

During the implementation, I followed the shape of the data through the complete network:

```text
Input:
[64, 1, 28, 28]

After Conv1:
[64, 6, 24, 24]

After Pool1:
[64, 6, 12, 12]

After Conv2:
[64, 16, 8, 8]

After Pool2:
[64, 16, 4, 4]

After Flatten:
[64, 256]

After FC1:
[64, 120]

After FC2:
[64, 84]

Final Output:
[64, 10]
```

Here, `64` is the batch size.

---

## Training Configuration

The first version of the model was trained using the following configuration:

| Parameter | Value |
|---|---:|
| Dataset | MNIST |
| Batch size | 64 |
| Epochs | 5 |
| Optimizer | SGD |
| Learning rate | 0.01 |
| Loss function | CrossEntropyLoss |
| Activation function | Tanh |
| Pooling | Average Pooling |
| Training device | CPU |

---

## Training Process

For every batch, the following steps were performed:

```text
Input images
↓
Forward propagation
↓
Calculate Cross-Entropy Loss
↓
Clear previous gradients
↓
Backpropagation
↓
Update weights using SGD
```

The main training sequence was:

```python
optimizer.zero_grad()

outputs = model(images)

loss = criterion(outputs, labels)

loss.backward()

optimizer.step()
```

The optimizer updates the model parameters according to the gradients calculated during backpropagation.

---

## Results

The first training run produced the following results:

```text
Epoch 1/5  Loss: 1702.5024
Epoch 2/5  Loss: 564.0549
Epoch 3/5  Loss: 375.7987
Epoch 4/5  Loss: 309.8216
Epoch 5/5  Loss: 267.5303

Test Accuracy: 92.75%
Test Error Rate: 7.25%
```

The training loss decreased significantly over the five epochs, which shows that the model was learning and that gradient descent was updating the parameters in a useful direction.

The final model correctly classified approximately **92.75%** of the unseen MNIST test images.

> The reported epoch loss is the sum of the batch losses.  
> A future version of the project will report average epoch loss for easier comparison.

---

## What I Learned

Through this project, I learned how to:

- Load image datasets using `torchvision`
- Convert images into tensors
- Use `DataLoader` to create batches
- Understand input and output channels
- Calculate convolution output dimensions
- Understand convolution kernels and feature maps
- Apply average pooling
- Flatten multidimensional feature maps
- Connect convolutional layers to fully connected layers
- Build a custom model using `nn.Module`
- Define the model's `forward` method
- Produce class scores for classification
- Use `CrossEntropyLoss`
- Calculate gradients using `loss.backward()`
- Inspect gradients stored in model parameters
- Update weights using an optimizer
- Use `optimizer.zero_grad()`
- Train a neural network over multiple epochs
- Switch between training and evaluation modes
- Disable gradients during evaluation
- Calculate classification accuracy

---

## Errors I Encountered

The implementation process included several mistakes and debugging steps.

These errors became an important part of understanding how the network works.

### Incorrect convolution kernel size

I accidentally used an `8 × 8` kernel instead of a `5 × 5` kernel in the second convolutional layer.

This changed the expected output shape:

```text
Expected:
[64, 16, 8, 8]

Incorrect result:
[64, 16, 5, 5]
```

Inspecting the layer with:

```python
print(conv2)
```

helped identify the problem.

---

### Using an outdated tensor in Jupyter

After correcting a layer, some tensors still contained outputs generated by the previous version of the layer.

I learned that redefining a layer does not automatically update tensors that were already calculated. The forward operations must be executed again.

---

### Incorrect Linear layer input

The flattened convolutional output had the following shape:

```text
[64, 256]
```

Therefore, the first Linear layer needed:

```python
nn.Linear(256, 120)
```

Using an incompatible number of input features causes a matrix multiplication error.

---

### Passing the wrong tensor to the next layer

At one point, I passed `flattened_output` directly to the second fully connected layer:

```python
fc2(flattened_output)
```

However, `fc2` expected `120` input features, while `flattened_output` contained `256`.

The correct flow was:

```python
fc1_output = fc1(flattened_output)
fc2_output = fc2(fc1_output)
```

This helped me understand that the output of each layer must match the expected input of the next layer.

---

### Missing the `forward` method

When I first created the `LeNet` class, PyTorch returned:

```text
NotImplementedError:
Module [LeNet] is missing the required "forward" function
```

The problem was caused by the `forward` method either being missing or incorrectly indented outside the class.

---

### Incorrect model layer definitions

The first convolutional layer was temporarily defined as:

```python
nn.Conv2d(6, 16, 5)
```

instead of:

```python
nn.Conv2d(1, 6, 5)
```

I also missed the second convolutional and pooling layers in one version of the class.

Printing the complete model helped verify its architecture:

```python
print(model)
```

---

### Recreating the optimizer inside the training loop

I initially created the optimizer inside the batch loop.

That would create a new optimizer for every batch.

The optimizer should be created once before training:

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)
```

---

### Forgetting to clear previous gradients

PyTorch accumulates gradients by default.

Therefore, every training step must clear the gradients before calculating new ones:

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

This was one of the most important practical lessons from implementing gradient-based learning.

---

### Restarting the Jupyter kernel

After restarting the Jupyter kernel, variables such as the model, datasets, DataLoaders, loss function, and optimizer no longer existed.

This led to errors such as:

```text
NameError: name 'train_loader' is not defined
```

I learned that restarting the kernel clears the current Python memory and requires the necessary cells to be executed again.

---

## Difference from the Original LeNet-5

This project is inspired by LeNet-5, but it is not an exact reproduction of the original architecture described in the paper.

Important differences include:

- The original LeNet-5 used `32 × 32` input images
- This implementation directly uses `28 × 28` MNIST images
- The original C3 layer used a partial connection scheme
- This implementation uses a fully connected modern convolutional layer
- The original network used trainable subsampling layers
- This implementation uses `AvgPool2d`
- The original output mechanism differed from the modern Linear layer combined with Cross-Entropy Loss
- This implementation uses modern PyTorch components and automatic differentiation

For this reason, the project is described as a **LeNet-inspired implementation** rather than an exact reproduction.

---

## Project Structure

```text
lenet5-paper-implementation/
│
├── lenet_mnist.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── MNIST dataset files
│
└── saved_models/
    └── trained model weights
```

The `data` and trained-model files can be excluded from GitHub using `.gitignore`.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/ermiyashb/lenet5-paper-implementation
```

Enter the project directory:

```bash
cd lenet5-paper-implementation
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## Requirements

The project requires:

```text
torch
torchvision
```

A minimal `requirements.txt` file can contain:

```txt
torch
torchvision
```

---

## Running the Project

Run the training script:

```bash
python lenet_mnist.py
```

The script will:

1. Detect the available device
2. Download MNIST if necessary
3. Create the training and test DataLoaders
4. Build the LeNet-inspired model
5. Train it for five epochs
6. Evaluate it on the test dataset
7. Print the final test accuracy

---

## Future Work

The first version of the project is complete, but I plan to continue working on it.

Possible next steps include:

- Report average training loss instead of total loss
- Record loss and accuracy after every epoch
- Plot the training-loss curve
- Plot test-accuracy changes
- Visualize the filters learned by the first convolutional layer
- Visualize convolutional feature maps
- Create a confusion matrix
- Display incorrectly classified images
- Analyze which digits are most frequently confused
- Compare Tanh and ReLU
- Compare Average Pooling and Max Pooling
- Compare SGD and Adam
- Test different learning rates
- Increase the number of epochs
- Normalize the input images
- Save and load trained model weights
- Add reproducible random seeds
- Separate the model, training, and evaluation code
- Add command-line training arguments
- Build a version closer to the original LeNet-5 paper
- Reduce the current test error rate of `7.25%`

---

## Current Status

The first implementation is complete.

```text
Test Accuracy: 92.75%
Test Error Rate: 7.25%
```

The next goal is to improve the evaluation process, analyze the model's mistakes, and reduce the test error through controlled experiments.

---

## Reference

**Gradient-Based Learning Applied to Document Recognition**

Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haffner.

This project was created as a learning-by-doing implementation inspired by the concepts presented in the paper.

---

## Author

**Ermiya**

This project is part of my practical learning journey in:

- Machine Learning
- Deep Learning
- Computer Vision
- Image Recognition
- Research Paper Implementation
