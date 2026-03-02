from sklearn.datasets import load_breast_cancer

def load_dataset():
    data=load_breast_cancer()
    X=data.data
    y=data.target

    feature_names=data.feature_names
    target_names=data.target_names

    return X,y,feature_names,target_names