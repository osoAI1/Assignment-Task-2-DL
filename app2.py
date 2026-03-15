import numpy as np

x = [1, 2, 3, 4]

# initial states
h0 = 0.0
c0 = 0.0

# parameters
Wf, Whf = 0.5, 0.1
Wi, Whi = 0.6, 0.2
Wc, Whc = 0.7, 0.3
Wo, Who = 0.8, 0.4
Wy = 4.0

def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def tanh(x):
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))
for t in range(len(x)):
    xt = x[t]
    print(f"\nTime step {t+1}:")

    ft = sigmoid(Wf * xt + Whf * h0)
    it = sigmoid(Wi * xt + Whi * h0)
    c_tilde =tanh(Wc * xt + Whc * h0)
    ct = ft * c0 + it * c_tilde
    ot = sigmoid(Wo * xt + Who * h0)
    ht = ot * tanh(ct)

    print("ft:", float(ft))
    print("it:", float(it))
    print("c_tilde:", float(c_tilde))
    print("ct:", float(ct))
    print("ot:", float(ot))
    print("ht:", ht)

    h0 = ht
    c0 = ct

y_hat = ht * Wy
print("Predicted output:", float(y_hat))
