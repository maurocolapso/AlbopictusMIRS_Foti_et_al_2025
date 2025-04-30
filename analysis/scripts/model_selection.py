import sys

sys.path.append('./src')

from sklearn.model_selection import train_test_split
import pandas as pd
from training import baseline_gridsearch, dataplotmetl, datasplitting

# from this script I need the dayta to to the boxsplot and the splits

link1 = './redoanalysis/redata/processed/females_lab.csv'
link2 = './redoanalysis/redata/processed/males_lab.csv'



X_train, X_test, y_train, y_test = datasplitting(link1,'lab')
results_scaling = baseline_gridsearch(X_train, y_train,1)
baseline_table = dataplotmetl(results_scaling)

name = 'famales_lab'
filename = 'redoanalysis/reresults/baseline/baseline_' + name + ".csv"

baseline_table.to_csv(filename, index=False)

X_train.to_csv("./redoanalysis/redata/training_data/X_train_females_lab.csv", index=False)
X_test.to_csv("./redoanalysis/redata/training_data/X_test_females_lab.csv", index=False)
y_train.to_csv("./redoanalysis/redata/training_data/y_train_females_lab.csv", index=False)
y_test.to_csv("./redoanalysis/redata/training_data/y_test_females_lab.csv", index=False)

X_train, X_test, y_train, y_test = datasplitting(link2,'lab')
results_scaling = baseline_gridsearch(X_train, y_train,1)
baseline_table = dataplotmetl(results_scaling)

name = 'males_lab'
filename = 'redoanalysis/reresults/baseline/baseline_' + name + ".csv"

baseline_table.to_csv(filename, index=False)

X_train.to_csv("./redoanalysis/redata/training_data/X_train_males_lab.csv", index=False)
X_test.to_csv("./redoanalysis/redata/training_data/X_test_males_lab.csv", index=False)
y_train.to_csv("./redoanalysis/redata/training_data/y_train_males_lab.csv", index=False)
y_test.to_csv("./redoanalysis/redata/training_data/y_test_males_lab.csv", index=False)


# # import data
# females_lab = pd.read_csv('./redoanalysis/redata/processed/females_lab.csv')

# # split features and labels
# X = lab_females.loc[:,"1800":"402"]
# y = lab_females.loc[:,"Age groups"]

# # split into train and test
# X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2,
# stratify=y, shuffle=True, random_state=123)

# # do baseline model selection
# results_scaling = baseline_gridsearch(X_train, y_train,1)
# baseline_table = dataplotmelt(results_scaling)

# name = 'lab_females'

# filename = './reresults/baseline/baseline_' + name + ".csv")