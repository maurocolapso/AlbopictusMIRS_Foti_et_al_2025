
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import MinMaxScaler


def baseline_gridsearch(X, y, transform: int):
    """Produces baseline accuracies of
        different machine learning models with
        differenet preprocessing methods.

    Parameters:
    ----------
    X : array-like of shape (n_samples, n_features)
        The data to fit. Can be for example a list, or an array.

    y : array-like of shape (n_samples,).
        The target variable to try to predict in the case of
        supervised learning.

    Returns:
    -------
    gridsearch: object
    """

    if transform == 0:
        raise ValueError("Values need to be 1, 2 or 3")

    if len(y.shape) == 2:
        new_y = np.ravel(y)
    else:
        new_y = y

    seed = np.random.RandomState(0)

    # Set our crossvalidation method
    sss = StratifiedShuffleSplit(n_splits=5, test_size=0.2, random_state=seed)

    param_grid = [
        {
            "clf": [
                LogisticRegression(max_iter=1000),
                RandomForestClassifier(),
                SVC(kernel="linear"),
                KNeighborsClassifier(),
                DecisionTreeClassifier(),
                GradientBoostingClassifier(),
                AdaBoostClassifier(),
                GradientBoostingClassifier(),
                ExtraTreesClassifier(),
            ]
        }
    ]

    if transform == 1:
        # Set our pipeline: scaling and the model
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression())])
        print(f'Scaler is: {pipe.named_steps["scaler"]}')

        # Set the models we want to test
        grid_search = GridSearchCV(
            pipe, param_grid, cv=sss, scoring="accuracy", n_jobs=-1
        )
        final_grid = grid_search.fit(X, new_y)
        print(f"Best accuracy is {(final_grid.best_score_*100):.2f}%")
        print(f"Best model is {final_grid.best_estimator_}")

    if transform == 2:
        pipe = Pipeline([("scaler", MinMaxScaler()),
                         ("clf", LogisticRegression())])

        print(f'Scaler is: {pipe.named_steps["scaler"]}')
        grid_search = GridSearchCV(pipe, param_grid, cv=sss, n_jobs=-1)
        final_grid = grid_search.fit(X, y)
        print(f"Best accuracy is {(final_grid.best_score_*100):.2f}%")
        print(f"Best model is {final_grid.best_estimator_}")

    if transform == 3:
        pipe = Pipeline([("scaler", Normalizer()),
                         ("clf", LogisticRegression())])

        print(f'Scaler is: {pipe.named_steps["scaler"]}')
        grid_search = GridSearchCV(pipe, param_grid, cv=sss, n_jobs=-1)
        final_grid = grid_search.fit(X, y)
        print(f"Best accuracy is {(final_grid.best_score_*100):.2f}%")
        print(f"Best model is {final_grid.best_estimator_}")

    return final_grid


def model_optimization(X,y):
    """
    Parameters:
    -----------
    X : array-like of shape (n_samples, n_features)
        The data to fit. Can be for example a list, or an array.

    y : array-like of shape (n_samples, n_output) \
        or (n_samples,).
        Target relative to X for classification or regression;

    Returns:
    --------
    best_model: estimator
                Estimator that was chosen by the search, \ i.e. estimator which
                gave highest score (or smallest loss if specified) on the left
                out data.
    """
    scaler = StandardScaler()
    model = SVC ()

    pipe = Pipeline(steps=[("scaler", scaler), ("model", model)])


    param_grid = {'model__C': [100, 10, 1.0, 0.1, 0.01], 'model__kernel': ["linear"], 'model__gamma': [0.1, 1, 10]}

    cv_grid = StratifiedKFold(n_splits=10, shuffle=True, random_state=123)

    # define search
    search = GridSearchCV(pipe, param_grid, scoring='accuracy', cv=cv_grid, refit=True,verbose=2, n_jobs=-1)

    # execute search
    result = search.fit(X, y)

    # get the best performing model fit on the whole training set
    best_model = result.best_estimator_

    print(f'Best model parameters{result.best_params_}')

    return best_model


def train_model(X_hd_train, y_hd_train, best_model, name: str):
    best_model.fit(X_hd_train, y_hd_train)
    filename = "./redoanalysis/reresults/models/trained_model_" + name + ".sav"
    joblib.dump(best_model, filename)


def dataplotmetl(x):
    x = pd.DataFrame(x.cv_results_)
    x_plot = pd.melt(x, id_vars = ["param_clf"], value_vars=["split0_test_score",	"split1_test_score","split2_test_score","split3_test_score","split4_test_score"])

    x_plot['param_clf'] = x_plot['param_clf'].astype(str)
    x_plot['param_clf'] = x_plot['param_clf'].str.replace('LogisticRegression(max_iter=1000)',repl='LR', regex=False)
    x_plot['param_clf'] = x_plot['param_clf'].str.replace('RandomForestClassifier()', 'RF',regex=False)
    x_plot['param_clf'] = x_plot['param_clf'].str.replace("SVC(kernel='linear')", 'SVC',regex=False)
    x_plot['param_clf'] = x_plot['param_clf'].str.replace('DecisionTreeClassifier()', 'DT', regex=False)

    x_plot['param_clf'] = x_plot['param_clf'].str.replace('GradientBoostingClassifier()', 'GB', regex=False)

    x_plot['param_clf'] = x_plot['param_clf'].str.replace('ExtraTreesClassifier()', 'ET', regex=False)

    x_plot['param_clf'] = x_plot['param_clf'].str.replace('KNeighborsClassifier()', 'KNN', regex=False)

    x_plot['param_clf'] = x_plot['param_clf'].str.replace('AdaBoostClassifier()', 'AB', regex=False)

    x_plot.rename(columns={"param_clf": "Model", "variable": "Splits", "value": "Accuracy"},inplace=True)

    return x_plot


def datasplitting(link, reared_condition: str):
    data = pd.read_csv(link)
    X = data.loc[:,"1800":"402"]
    if reared_condition == 'lab':
        y = data.loc[:,"Age"]
    else:
        y = data.loc[:,"Age groups"]

    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2,
    stratify=y, shuffle=True, random_state=123)

    return X_train, X_test, y_train, y_test




