import numpy as np

def sigmoid(z):
    z=np.clip(z,-500,500)

    return 1/(1+np.exp(-z))

def forward(X,w,b):
    z=X @ w + b
    p=sigmoid(z)

    return z,p

def log_loss(y,p,eps=1e-15):
    p=np.clip(p,eps,1-eps)
    loss=-(y * np.log(p) + (1-y) * np.log(1-p))

    return float(loss.mean())

def gradient(X,y,p):
    m=X.shape[0]

    error=p-y

    dw= (X.T@error) / m
    db= error.sum() /m
    return dw,db

def train(X,y,lr=0.01,epochs=2000,print_every=200):

    n=X.shape[1]
    w=np.zeros(n)
    b=0.0

    for epoch in range(epochs):

        _,p=forward(X,w,b)
        loss=log_loss(y,p)
        dw,db=gradient(X,y,p)

        w-= lr*dw
        b-= lr*db

        if (epoch%print_every==0):
            print(f"Epoch {epoch} / {epochs} - train loss: {loss:.6f}")

    return w,b

def predict_prob(X,w,b):
    _,pred_prob=forward(X,w,b)

    return pred_prob

def predict(X,w,b,threshold=0.5):
    p=predict_prob(X,w,b)

    return (p>=threshold).astype(int)

def accuracy(y_true,y_pred):
    return float((y_true==y_pred).mean())