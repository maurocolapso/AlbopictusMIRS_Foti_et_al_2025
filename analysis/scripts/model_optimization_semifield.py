import sys
sys.path.append('./src')

import pandas as pd
import numpy as np

from training import model_optimization, train_model


models = ['females_semi_highres', 'females_semi_mediumres','females_semi_lowres']

link1 = "./redoanalysis/redata/training_data/X_train_females_semi_highres.csv"
link2 = "./redoanalysis/redata/training_data/X_train_females_semi_mediumres.csv"
link3 = "./redoanalysis/redata/training_data/X_train_females_semi_lowres.csv"


link4 = "./redoanalysis/redata/training_data/y_train_females_semi_highres.csv"
link5 = "./redoanalysis/redata/training_data/y_train_females_semi_mediumres.csv"
link6 = "./redoanalysis/redata/training_data/y_train_females_semi_lowres.csv"

links_X = [link1, link2, link3]
links_y = [link4, link5, link6]

for model, link_x, link_y in zip(models, links_X, links_y):
    print(model, link_x)
    X_train = pd.read_csv(link_x)
    y_train = pd.read_csv(link_y)
    print(y_train.value_counts())
    best_model = model_optimization(X_train, np.ravel(y_train))
    train_model(X_train, np.ravel(y_train), best_model, model)


#males

models = ['males_semi_highres', 'males_semi_mediumres','males_semi_lowres']

link1 = "./redoanalysis/redata/training_data/X_train_males_semi_highres.csv"
link2 = "./redoanalysis/redata/training_data/X_train_males_semi_mediumres.csv"
link3 = "./redoanalysis/redata/training_data/X_train_males_semi_lowres.csv"

link4 = "./redoanalysis/redata/training_data/y_train_males_semi_highres.csv"
link5 = "./redoanalysis/redata/training_data/y_train_males_semi_mediumres.csv"
link6 = "./redoanalysis/redata/training_data/y_train_males_semi_lowres.csv"

links_x = [link1, link2, link3]
links_y = [link4, link5, link6]

for model, link_x, link_y in zip(models, links_x, links_y):
    print(model, link_x)
    X_train = pd.read_csv(link_x)
    y_train = pd.read_csv(link_y)
    print(y_train.value_counts())
    best_model = model_optimization(X_train, np.ravel(y_train))
    train_model(X_train, np.ravel(y_train), best_model, model)

