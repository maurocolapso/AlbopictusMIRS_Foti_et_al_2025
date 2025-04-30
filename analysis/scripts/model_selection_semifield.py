import sys

sys.path.append('./src')

from sklearn.model_selection import train_test_split
import pandas as pd
from training import baseline_gridsearch, dataplotmetl, datasplitting


link1 = 'redoanalysis/redata/processed/semi_females_highres.csv'
link2 = 'redoanalysis/redata/processed/semi_females_midres.csv'
link3 = 'redoanalysis/redata/processed/semi_females_lowres.csv'


resolutions = ['highres', 'mediumres', 'lowres']
links = [link1, link2, link3]

# females
for resolution, link in zip(resolutions, links):
    print(resolution, link)
    X_train, X_test, y_train, y_test = datasplitting(link,'semi')
    print(y_train.value_counts())
    results_scaling = baseline_gridsearch(X_train, y_train,1)
    baseline_table = dataplotmetl(results_scaling)
    name = 'females_semi_'
    filename = 'redoanalysis/reresults/baseline/baseline_' + name + resolution + ".csv"

    baseline_table.to_csv(filename, index=False)
    X_train.to_csv("./redoanalysis/redata/training_data/X_train_" + name + resolution + ".csv", index=False)
    X_test.to_csv("./redoanalysis/redata/training_data/X_test_" + name + resolution + ".csv", index=False)
    y_train.to_csv("./redoanalysis/redata/training_data/y_train_" + name + resolution + ".csv", index=False)
    y_test.to_csv("./redoanalysis/redata/training_data/y_test_" + name + resolution + ".csv", index=False)


# males
link4 = 'redoanalysis/redata/processed/semi_males_highres.csv'
link5 = 'redoanalysis/redata/processed/semi_males_midres.csv'
link6 = 'redoanalysis/redata/processed/semi_males_lowres.csv'

links = [link4, link5, link6]

for resolution, link in zip(resolutions, links):
    print(resolution, link)
    X_train, X_test, y_train, y_test = datasplitting(link,'semi')
    print(y_train.value_counts())
    results_scaling = baseline_gridsearch(X_train, y_train,1)
    baseline_table = dataplotmetl(results_scaling)
    name = 'males_semi_'
    filename = 'redoanalysis/reresults/baseline/baseline_' + name + resolution + ".csv"

    baseline_table.to_csv(filename, index=False)

    X_train.to_csv("./redoanalysis/redata/training_data/X_train_" + name + resolution + ".csv", index=False)
    X_test.to_csv("./redoanalysis/redata/training_data/X_test_" + name + resolution + ".csv", index=False)
    y_train.to_csv("./redoanalysis/redata/training_data/y_train_" + name + resolution + ".csv", index=False)
    y_test.to_csv("./redoanalysis/redata/training_data/y_test_" + name + resolution + ".csv", index=False)

