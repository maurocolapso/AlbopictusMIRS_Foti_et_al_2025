import matplotlib.pyplot as plt
import seaborn as sn
import pandas as pd
import joblib
from sklearn.metrics import ConfusionMatrixDisplay

import sys
sys.path.append('./src')

from training import test_model

baseline_table = pd.read_csv("./redoanalysis/reresults/baseline/baseline_famales_lab.csv")

X_train = pd.read_csv("./redoanalysis/redata/training_data/X_train_females_lab.csv")
X_test = pd.read_csv("./redoanalysis/redata/training_data/X_test_females_lab.csv")
y_train = pd.read_csv("./redoanalysis/redata/training_data/y_train_females_lab.csv")
y_test = pd.read_csv("./redoanalysis/redata/training_data/y_test_females_lab.csv")

best_model = joblib.load('./redoanalysis/reresults/models/trained_model_females_lab.sav')

y_pred, pipe = test_model(X_hd_train=X_train, X_hd_test=X_test, y_hd_train=np.ravel(y_train), best_model=best_model)

baseline_table_males = pd.read_csv("../redoanalysis/reresults/baseline/baseline_males_lab.csv")

X_train_males = pd.read_csv("./redoanalysis/redata/training_data/X_train_males_lab.csv")
X_test_males = pd.read_csv("./redoanalysis/redata/training_data/X_test_males_lab.csv")
y_train_males = pd.read_csv("./redoanalysis/redata/training_data/y_train_males_lab.csv")
y_test_males = pd.read_csv("./redoanalysis/redata/training_data/y_test_males_lab.csv")

best_model_males = joblib.load('./redoanalysis/reresults/models/trained_model_males_lab.sav')

y_pred_males, pipe = test_model(X_hd_train=X_train_males, X_hd_test=X_test_males, y_hd_train=np.ravel(y_train_males), best_model=best_model_males)


fig, ((ax,ax2),(ax3, ax4)) = plt.subplots(2,2, figsize=(8,7), tight_layout=True)
sn.boxplot(data=baseline_table, x="Model", y="Accuracy", ax=ax, hue='Model')
disp = ConfusionMatrixDisplay.from_predictions(y_pred=y_pred, y_true=y_test, normalize="true", values_format='.2f',
ax=ax3, xticks_rotation=45, cmap=plt.cm.Greys)

sn.boxplot(data=baseline_table_males, x="Model", y="Accuracy", ax=ax2, hue='Model')
disp = ConfusionMatrixDisplay.from_predictions(y_pred=y_pred_males, y_true=y_test_males, normalize="true", values_format='.2f',
ax=ax4, xticks_rotation=45, cmap=plt.cm.Greys)

ax.set_title("A", loc='left', fontweight='bold', fontsize=14)
ax3.set_title("B", loc='left', fontweight='bold', fontsize=14)

ax2.set_title("C", loc='left', fontweight='bold', fontsize=14)
ax4.set_title("D", loc='left', fontweight='bold', fontsize=14)

ax.set_ylim(0,1)
ax2.set_ylim(0,1)

plt.savefig('./redoanalysis/replots/Mattia_Fig1.png', dpi=300, bbox_inches='tight')
