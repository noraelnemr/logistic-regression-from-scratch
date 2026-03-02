import numpy as np
from data_utils import load_dataset

def main():
    X,y,feature_names,target_names=load_dataset()

    print("X shape (sample,feature)", X.shape)
    print("Y shape:", y.shape)

    print("Features", feature_names)
    print("Target Names 0,1", target_names)

    np.set_printoptions(precision=3, suppress=True)
    print("\n First 3 Rows of X (first 5 features):")
    print(X[:3,:5])

    print("\nFirst 20 labels:")
    print(y[:20])

    unique, counts=np.unique(y, return_counts=True)
    print(unique)
    print(counts)

    print("\nClass distribution:")
    total=len(y)

    for cls,cnts in zip(unique, counts):
        name=target_names[cls]
        pct=(cnts/total)*100
        print(f"class  {cls} ({name}): {cnts} samples ({pct:.2f}%)")

    missing=np.isnan(X).sum()
    print("Number of missing values in x:", missing)

if __name__=="__main__":
    main()