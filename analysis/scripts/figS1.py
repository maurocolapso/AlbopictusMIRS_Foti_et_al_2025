import sys

sys.path.append('/Users/mauropazmino/Documents/University/Albopictus_project/src')

import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
import numpy as np
from sklearn.preprocessing import StandardScaler


# import data
df_lab = pd.read_csv('/Users/mauropazmino/Documents/University/Albopictus_project/analysis/data/processed/females_lab.csv')
X = df_lab.loc[:,'4000':'402']
y = df_lab.loc[:,'Age']

df_lab_males = pd.read_csv('/Users/mauropazmino/Documents/University/Albopictus_project/analysis/data/processed/males_lab.csv')
X_males = df_lab_males.loc[:,'4000':'402']
y_males = df_lab_males.loc[:,'Age']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.8, stratify=y)

Xm_train, Xm_test, ym_train, ym_test = train_test_split(X_males,y_males, test_size=0.8, stratify=y_males)

# build pipeline and train model
scaler = StandardScaler()
clf2 = SVC(kernel='linear')

pipe = Pipeline([('scaler', scaler), ('clf', clf2)])
pipe_females = pipe.fit(X_train, y_train)
pipe_males = pipe.fit(Xm_train,ym_train)

wavenumbers = np.flip(np.arange(402,4002,2), axis=0)


# top50 coefficients
df_coef_females = pd.DataFrame({'wavenumbers':wavenumbers, 'coefficients':np.abs(pipe_females['clf'].coef_).mean(axis=0)}).sort_values(by='coefficients', ascending=False).iloc[0:50,:]

df_coef_males = pd.DataFrame({'wavenumbers':wavenumbers, 'coefficients':np.abs(pipe_males['clf'].coef_).mean(axis=0)}).sort_values(by='coefficients', ascending=False).iloc[0:50,:]


# Figure S1
fig, (ax, ax2) = plt.subplots(1,2, figsize=(10,3), tight_layout=True, sharex=True, sharey=True)
ax.stem(df_coef_females.iloc[:, 0], df_coef_females.iloc[:, 1], markerfmt=" ", linefmt="C2-", basefmt=" ")

ax2.stem(df_coef_males.iloc[:, 0], df_coef_males.iloc[:, 1], markerfmt=" ", linefmt="C2-", basefmt=" ")



ax.plot(wavenumbers, np.mean(X, axis=0)*0.15, color='k')
ax2.plot(wavenumbers, np.mean(X_males, axis=0)*0.15, color='k')

ax.set_title("A", fontweight='bold', fontsize=14, loc='left')
ax2.set_title("B", fontweight='bold', fontsize=14, loc='left')

ax.set_ylabel("Coefficient values", fontweight='bold')
fig.text(x=0.5,y=0, s="Wavenumber (cm⁻¹)",ha='center', fontweight='bold')

ax.set_xlim(4000, 400)
ax.set_ylim(0,0.06)

ax2.set_xlim(4000, 400)
ax2.set_ylim(0,0.06)

fig.savefig("./analysis/plots/figure_s1.png", dpi=300, bbox_inches='tight')








