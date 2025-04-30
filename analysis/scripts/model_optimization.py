import sys
sys.path.append('./src')

import pandas as pd
import numpy as np

from training import model_optimization, train_model

X_train = pd.read_csv("./redoanalysis/redata/training_data/X_train_females_lab.csv")
y_train = pd.read_csv("./redoanalysis/redata/training_data/y_train_females_lab.csv")

best_model = model_optimization(X_train, np.ravel(y_train))

train_model(X_train, np.ravel(y_train), best_model, 'females_lab')


X_train_males = pd.read_csv("./redoanalysis/redata/training_data/X_train_males_lab.csv")
y_train_males = pd.read_csv("./redoanalysis/redata/training_data/y_train_males_lab.csv")

best_model_males = model_optimization(X_train_males, np.ravel(y_train_males))

train_model(X_train_males, np.ravel(y_train_males), best_model_males, 'males_lab')