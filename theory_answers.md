# Assignment 4 - Theory Answers

## Question 1
The sinusoidal embedding for timestep t is defined as:

PE(t, 2i) = sin( t / 10000^(2i/d) )  
PE(t, 2i+1) = cos( t / 10000^(2i/d) )

where d is the embedding dimension and i is the index of the dimension.

---

## Question 2
For embedding dimension 8, t = 1, max period = 10000:

Embedding vector:
[
sin(1), cos(1),
sin(1/100), cos(1/100),
sin(1/10000^0.5), cos(1/10000^0.5),
sin(1/10000^0.75), cos(1/10000^0.75)
]

---

## Question 3
Positional encoding in transformers and time embeddings in diffusion models both use sinusoidal functions.

Relation:
Both encode a scalar position into a vector representation.

Key difference:
Transformer positional encoding represents position in a sequence,  
Diffusion time embedding represents the noise timestep controlling the diffusion process.

---

## Question 4
Input image size: 64 × 64  
After 3 stride-2 downsampling blocks:
64 → 32 → 16 → 8  

Final spatial resolution = 8 × 8

---

## Question 5
The UNet outputs a prediction of the noise ε at timestep t:

ε_hat = UNet(x_t, t)

The loss is computed as MSE between true noise and predicted noise:
L = ||ε - ε_hat||^2

---

## Question 6

a) y = x^2 + 3x  
Gradient = dy/dx = 2x + 3  
At x = 2 → gradient = 7

b) If requires_grad=False, gradients are not tracked and x.grad will be None.

c) By default, requires_grad=False, so gradients are not tracked.

---

## Question 7

a) w.grad is None because w does not have requires_grad=True.

b) To compute gradients for w:
```python
w = torch.tensor([1.0, 3.0], requires_grad=True)

---

---

## Question 8

This fails because `z = y.detach()` removes `z` from the computational graph.  
As a result, `w` no longer depends on `x`, so calling `backward()` cannot propagate gradients to `x`.

To still use `z` but allow gradients to flow, we should avoid `detach()` and instead clone the tensor:

```python
import torch

x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y.clone()   # keeps connection to the graph
w = z * 2

w.backward()
print("x.grad =", x.grad)

---

## Question 9

x.grad is accumulating. After the first backward call, x.grad stores the gradient from y1 = x * 2, which is 2. After the second backward call, the new gradient from y2 = x * 3 (which is 3) is added to the existing gradient, resulting in x.grad = 5.

This happens because PyTorch accumulates gradients by default instead of overwriting them.

To avoid this issue, we should manually reset the gradients before the next backward pass:

```python
x.grad.zero_()

