from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import pickle as pkl
import numpy as np

mnist_x, mnist_y = fetch_openml('mnist_784', return_X_y=True, as_frame=False)
x_train, x_test, y_train, y_test = train_test_split(mnist_x, mnist_y, test_size=0.15, stratify=mnist_y, random_state=12121995)

with open("./data_split.pkl", "wb") as file:
    data_split_dict = {"mnist_x_train": x_train,\
                       "mnist_y_train": np.array(y_train, dtype=np.float32),\
                       "mnist_x_test": x_test,\
                       "mnist_y_test": np.array(y_test, dtype=np.float32)}
    pkl.dump(data_split_dict, file) 