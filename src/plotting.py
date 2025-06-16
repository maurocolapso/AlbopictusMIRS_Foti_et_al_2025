from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def confusion_plot(y_test, y_pred, ax=None, **kwargs):
    """create a confusion matrix using predicted values"""

    print(f"Accuracy = {accuracy_score(y_test, y_pred)*100:.2f}%")

    if ax is None:
        fig, ax = plt.subplots(figsize=(3, 3))

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        normalize="true",
        values_format=".2f",
        cmap=plt.cm.Greys,
        ax=ax,
        xticks_rotation=45,
        im_kw={"vmin": 0, "vmax": 1},
        **kwargs,
    )

    if ax is None:
        plt.show()
