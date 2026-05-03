import numpy as np

# 1. Define matrix Q and vector s
Q = np.array([
    [ 0.78, -0.02, -0.12, -0.14],
    [-0.02,  0.86, -0.04,  0.06],
    [-0.12, -0.04,  0.72, -0.08],
    [-0.14,  0.06, -0.08,  0.74]
])

s = np.array([0.76, 0.08, 1.12, 0.68])

# 2. Initialize x0 = 0
x = np.zeros(4)

print(f"Initial x0: {x}\n")

# 3. Iterate 5 times
for k in range(5):
    # Compute the current gradient g = Qx + s
    grad = Q @ x + s
    
    # Compute the optimal step size alpha = (g^T * g) / (g^T * Q * g)
    # This is the closed-form solution for the minimization rule on a quadratic form
    numerator = np.dot(grad, grad)
    denominator = np.dot(grad, np.dot(Q, grad))
    alpha = numerator / denominator
    
    # Update x: x_{k+1} = x_k - alpha * grad
    x_next = x - alpha * grad
    
    # Print the results
    print(f"--- Iteration {k+1} ---")
    print(f"Gradient g_{k}:   {grad}")
    print(f"Step size alpha_{k}: {alpha:.6f}")
    print(f"Updated x_{k+1}:   {x_next}")
    print("-" * 25)
    
    # Move to the next iteration
    x = x_next