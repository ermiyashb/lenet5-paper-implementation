# LeNet-5 Paper Implementation with PyTorch

This project is my practical implementation of the main ideas behind the LeNet-5 convolutional neural network.

I started this project while studying the paper:

**Gradient-Based Learning Applied to Document Recognition**  
Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haffner

Instead of only reading the architecture and optimization concepts, I wanted to implement them step by step and observe how convolution, pooling, backpropagation, and gradient descent work in practice.

## Project Goal

The goal of this project was to:

- Understand convolutional neural networks through implementation
- Build a LeNet-inspired architecture from scratch with PyTorch
- Train the model on the MNIST handwritten digit dataset
- Understand tensor shapes across the network
- Apply forward propagation and backpropagation
- Observe how gradients update the model's weights
- Evaluate the trained model on unseen test data

## Architecture

The implemented architecture is:

```text
Input: 1 × 28 × 28

Conv2d: 1 → 6, kernel size 5
Tanh
Average Pooling

Conv2d: 6 → 16, kernel size 5
Tanh
Average Pooling

Flatten: 16 × 4 × 4 = 256

Linear: 256 → 120
Tanh

Linear: 120 → 84
Tanh

Linear: 84 → 10


