import sys
sys.path.append('./src')

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from plotting import confusion_plot
# females
# semifield

model_females_highres = joblib.load('./redoanalysis/reresults/models/trained_model_females_semi_highres.sav')

model_females_medres = joblib.load('./redoanalysis/reresults/models/trained_model_females_semi_mediumres.sav')

model_females_lowres = joblib.load('./redoanalysis/reresults/models/trained_model_females_semi_lowres.sav')


link1 = "./redoanalysis/redata/training_data/X_test_females_semi_highres.csv"
link2 = "./redoanalysis/redata/training_data/X_test_females_semi_mediumres.csv"
link3 = "./redoanalysis/redata/training_data/X_test_females_semi_lowres.csv"


link4 = "./redoanalysis/redata/training_data/y_test_females_semi_highres.csv"
link5 = "./redoanalysis/redata/training_data/y_test_females_semi_mediumres.csv"
link6 = "./redoanalysis/redata/training_data/y_test_females_semi_lowres.csv"


links_x = [link1, link2, link3]
links_y = [link4, link5, link6]

predictions_semifield_females = {}
models = [model_females_highres, model_females_medres, model_females_lowres]
models_names = ['model_females_highres', 'model_females_medres', 'model_females_lowres']

for link_x, link_y, model, name in zip(links_x, links_y, models, models_names):
    X_test = pd.read_csv(link_x)
    y_test = pd.read_csv(link_y)
    y_pred = model.predict(X_test)
    predictions_semifield_females[name] = y_pred
    print(f'Accuracy of {name} is {100*accuracy_score(y_test, y_pred):.2f}')

# males
model_males_highres = joblib.load('./redoanalysis/reresults/models/trained_model_males_semi_highres.sav')

model_males_medres = joblib.load('./redoanalysis/reresults/models/trained_model_males_semi_mediumres.sav')

model_males_lowres = joblib.load('./redoanalysis/reresults/models/trained_model_males_semi_lowres.sav')


link1 = "./redoanalysis/redata/training_data/X_test_males_semi_highres.csv"
link2 = "./redoanalysis/redata/training_data/X_test_males_semi_mediumres.csv"
link3 = "./redoanalysis/redata/training_data/X_test_males_semi_lowres.csv"


link7 = "./redoanalysis/redata/training_data/y_test_males_semi_highres.csv"
link8 = "./redoanalysis/redata/training_data/y_test_males_semi_mediumres.csv"
link9 = "./redoanalysis/redata/training_data/y_test_males_semi_lowres.csv"


links_x = [link1, link2, link3]
links_y = [link7, link8, link9]

predictions_semifield_males = {}
models = [model_males_highres, model_males_medres, model_males_lowres]
models_names = ['model_males_highres', 'model_males_medres', 'model_males_lowres']

for link_x, link_y, model, name in zip(links_x, links_y, models, models_names):
    X_test = pd.read_csv(link_x)
    y_test = pd.read_csv(link_y)
    y_pred = model.predict(X_test)
    predictions_semifield_males[name] = y_pred
    print(f'Accuracy of {name} is {100*accuracy_score(y_test, y_pred):.2f}')







fig, ((ax, ax2,ax3), (ax4, ax5, ax6)) = plt.subplots(2,3, figsize=(14,7), tight_layout=True)

#plt.subplots_adjust(hspace=0.5)

confusion_plot(y_test = pd.read_csv(link4),y_pred=predictions_semifield_females['model_females_highres'], ax=ax, include_values=True, text_kw={'fontsize':5}, labels=['1-3d', '4-6d', "7-9d", '10-12d', '13-15d', "16-18d","19-21d","22-24d","25-27d","28-30d","31-33d" ])

confusion_plot(y_test = pd.read_csv(link5),y_pred=predictions_semifield_females['model_females_medres'], ax=ax2, labels = ['1-6d', '7-12d', "13-18d","19-24d","25-30d","31-33d"] )

confusion_plot(y_test = pd.read_csv(link6),y_pred=predictions_semifield_females['model_females_lowres'], ax=ax3)

# males
confusion_plot(y_test = pd.read_csv(link7),y_pred=predictions_semifield_males['model_males_highres'], ax=ax4, labels=['1-3d','4-6d','7-9d','10-12d','13-15d'])

confusion_plot(y_test = pd.read_csv(link8),y_pred=predictions_semifield_males['model_males_medres'], ax=ax5, labels=['1-6d', '7-12d', '13-15d'])

confusion_plot(y_test = pd.read_csv(link9),y_pred=predictions_semifield_males['model_males_lowres'], ax=ax6)

letters = ["A", "B", "C", "D", "E", "F"]
for letter, ax in zip(letters, fig.get_axes()):
    ax.set_title(letter, fontsize=14, fontweight='bold', loc='left')


plt.savefig('redoanalysis/replots/Mattia_Fig2.png',dpi=300, bbox_inches='tight')

plt.show()