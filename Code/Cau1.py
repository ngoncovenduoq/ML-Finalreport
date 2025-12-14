import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

#Chuẩn bị dữ liệu
iris = load_iris()
X = iris.data
y = iris.target

#Lọc 2 lớp: 0 (Setosa) và 1 (Versicolor)
mask = (y == 0) | (y == 1)
X = X[mask]
y = y[mask]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Chuẩn hóa dữ liệu
mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-8
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_loss_and_gradients(X, y, w, b):
    N = X.shape[0]
    z = X.dot(w) + b
    a = sigmoid(z)
    loss = -np.mean(y*np.log(a+1e-8) + (1-y)*np.log(1-a+1e-8))
    dz = a - y
    dw = (1/N)*X.T.dot(dz)
    db = (1/N)*np.sum(dz)
    return loss, dw, db

def accuracy(X, y, w, b):
    a = sigmoid(X.dot(w)+b)
    pred = (a >= 0.5).astype(int)
    return np.mean(pred == y)

def train_batch_gd(X, y, lr=0.1, epochs=100):
    w = np.zeros(X.shape[1])
    b = 0.0
    loss_history = []
    for epoch in range(epochs):
        loss, dw, db = compute_loss_and_gradients(X, y, w, b)
        w -= lr * dw
        b -= lr * db
        loss_history.append(loss)
    return w, b, loss_history

def train_sgd(X, y, lr=0.01, epochs=100):
    w = np.zeros(X.shape[1])
    b = 0.0
    N = X.shape[0]
    loss_history = []
    for epoch in range(epochs):
        indices = np.arange(N)
        np.random.shuffle(indices)
        for i in indices:
            Xi = X[i:i+1]
            yi = y[i:i+1]
            loss_i, dw, db = compute_loss_and_gradients(Xi, yi, w, b)
            w -= lr * dw
            b -= lr * db
        loss_epoch, _, _ = compute_loss_and_gradients(X, y, w, b)
        loss_history.append(loss_epoch)
    return w, b, loss_history

def train_minibatch_gd(X, y, lr=0.01, epochs=100, batch_size=16):
    w = np.zeros(X.shape[1])
    b = 0.0
    N = X.shape[0]
    loss_history = []
    for epoch in range(epochs):
        indices = np.arange(N)
        np.random.shuffle(indices)
        for start in range(0, N, batch_size):
            end = start + batch_size
            batch_idx = indices[start:end]
            Xb = X[batch_idx]
            yb = y[batch_idx]
            loss_b, dw, db = compute_loss_and_gradients(Xb, yb, w, b)
            w -= lr * dw
            b -= lr * db
        loss_epoch, _, _ = compute_loss_and_gradients(X, y, w, b)
        loss_history.append(loss_epoch)
    return w, b, loss_history

def train_momentum(X, y, lr=0.01, epochs=100, beta=0.9):
    w = np.zeros(X.shape[1])
    b = 0.0
    vw = np.zeros_like(w)
    vb = 0.0
    loss_history = []
    for epoch in range(epochs):
        loss, dw, db = compute_loss_and_gradients(X, y, w, b)
        vw = beta * vw + (1-beta)*dw
        vb = beta * vb + (1-beta)*db
        w -= lr * vw
        b -= lr * vb
        loss_history.append(loss)
    return w, b, loss_history

def train_adagrad(X, y, lr=0.1, epochs=100, eps=1e-8):
    w = np.zeros(X.shape[1])
    b = 0.0
    Gw = np.zeros_like(w)
    Gb = 0.0
    loss_history=[]
    for epoch in range(epochs):
        loss, dw, db = compute_loss_and_gradients(X, y, w, b)
        Gw += dw**2
        Gb += db**2
        w -= (lr/(np.sqrt(Gw+eps)))*dw
        b -= (lr/(np.sqrt(Gb+eps)))*db
        loss_history.append(loss)
    return w, b, loss_history

def train_rmsprop(X, y, lr=0.01, epochs=100, beta=0.9, eps=1e-8):
    w = np.zeros(X.shape[1])
    b = 0.0
    sw = np.zeros_like(w)
    sb = 0.0
    loss_history=[]
    for epoch in range(epochs):
        loss, dw, db = compute_loss_and_gradients(X, y, w, b)
        sw = beta*sw+(1-beta)*dw**2
        sb = beta*sb+(1-beta)*db**2
        w -= (lr/(np.sqrt(sw+eps)))*dw
        b -= (lr/(np.sqrt(sb+eps)))*db
        loss_history.append(loss)
    return w, b, loss_history

def train_adam(X, y, lr=0.01, epochs=100, beta1=0.9, beta2=0.999, eps=1e-8):
    w = np.zeros(X.shape[1])
    b = 0.0
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = 0.0
    vb = 0.0
    loss_history=[]
    for t in range(1, epochs+1):
        loss, dw, db = compute_loss_and_gradients(X, y, w, b)
        mw = beta1*mw+(1-beta1)*dw
        vw = beta2*vw+(1-beta2)*(dw**2)
        mb = beta1*mb+(1-beta1)*db
        vb = beta2*vb+(1-beta2)*(db**2)

        mw_corr = mw/(1-beta1**t)
        vw_corr = vw/(1-beta2**t)
        mb_corr = mb/(1-beta1**t)
        vb_corr = vb/(1-beta2**t)

        w -= lr * mw_corr/(np.sqrt(vw_corr)+eps)
        b -= lr * mb_corr/(np.sqrt(vb_corr)+eps)
        loss_history.append(loss)
    return w, b, loss_history

methods = {
    "Batch GD": train_batch_gd,
    "SGD": train_sgd,
    "Mini-Batch GD": train_minibatch_gd,
    "Momentum": train_momentum,
    "Adagrad": train_adagrad,
    "RMSProp": train_rmsprop,
    "Adam": train_adam
}

results = {}
loss_histories = {}
for name, func in methods.items():
    if name == "Mini-Batch GD":
        w, b, loss_hist = func(X_train, y_train, epochs=100, batch_size=16)
    else:
        w, b, loss_hist = func(X_train, y_train, epochs=100)
    train_acc = accuracy(X_train, y_train, w, b)
    test_acc = accuracy(X_test, y_test, w, b)
    results[name] = {
        "final_loss": loss_hist[-1],
        "train_acc": train_acc,
        "test_acc": test_acc
    }
    loss_histories[name] = loss_hist

print("So sánh các phương pháp tối ưu:")
print("Phương pháp       | Loss cuối | Train Acc | Test Acc")
for name, res in results.items():
    print(f"{name:17s} | {res['final_loss']:.4f}    | {res['train_acc']:.4f}     | {res['test_acc']:.4f}")

#Vẽ biểu đồ
plt.figure(figsize=(10, 6))
for name, loss_hist in loss_histories.items():
    plt.plot(loss_hist, label=name)

plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss theo Epoch cho các Phương pháp Tối ưu')
plt.legend()
plt.grid(True)
plt.show()
