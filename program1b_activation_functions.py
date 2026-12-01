# Program 1 (B): Activation functions
# Plot sigmoid, hyperbolic tangent, ReLU and softmax activation functions.

import numpy as np
import matplotlib.pyplot as plt

# FIX: the 'seaborn' style was renamed to 'seaborn-v0_8' in matplotlib 3.6+
plt.style.use('seaborn-v0_8')
plt.figure(figsize=(8, 5))


def sig(x):
    return 1 / (1 + np.exp(-x))


x = np.linspace(-10, 10, 50)
p = sig(x)
plt.xlabel("x")
plt.ylabel("Sigmoid(x)")
plt.title('Sigmoid Function')
plt.plot(x, p)
plt.show()


def HyperbolicTan(t):
    return np.tanh(t)


t = np.linspace(-5, 5, 1000)
plt.plot(t, HyperbolicTan(t))
plt.title('Hyperbolic Tan Activation Function')
plt.show()


def RectifiedLinearUnit(t):
    lst = []
    for i in t:  # FIX: loop over the argument t (the manual looped over the global x)
        if i >= 0:
            lst.append(i)
        else:
            lst.append(0)
    return lst


arr = np.linspace(-5, 5)
plt.plot(arr, RectifiedLinearUnit(arr))
plt.title('Rectified Linear Unit Activation Function')
plt.show()


def softmax(t):
    return np.exp(t) / np.sum(np.exp(t))


t = np.linspace(-5, 5, 200)
plt.plot(t, softmax(t))
plt.title("Softmax Activation Function")
plt.show()
