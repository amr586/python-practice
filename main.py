import numpy as np
inputs = np.array([
    [0, 0],[0, 1],[1, 0],[1, 1]
])
target = np.array([1, 1, 1, 0]); weights = np.array([-2.0, -2.0]); bias = 3.0
def hard_limit(value):
    return (value >= 0).astype(int)
net = inputs @ weights + bias
predictions = hard_limit(net)
errors = target - predictions
mse_value = np.mean(errors ** 2)
print("Weights:", weights); print("Bias:", bias); print("\nNAND Gate Results:"); i = 0
while i < len(inputs):
    print(
        f"Input: {inputs[i]} | "
        f"Target: {target[i]} | "
        f"Net: {net[i]:.2f} | "
        f"Output: {predictions[i]} | "
        f"Error: {errors[i]}"
    )
    i += 1; print("\nMSE:", mse_value)