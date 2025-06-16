import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def true_plot_variableimportace(wavenumbers, X, variable_importance, ax=None):

    variable_25 = variable_importance.iloc[0:50]
    for row in variable_25.itertuples():
        ax.axvline(x=row[2], color="k", ls="-", alpha=0.3)
    # ax.set_xlabel("Wavenumbers (cm⁻¹)")
    # ax.set_ylabel("Absorbance (a.u.)")
    ax.plot(
        wavenumbers, np.mean(X, axis=0), color="#290000", label="Mean Spectrum", lw=0.5
    )
    ax.set_xlim(1800, 402)


# create wavenumbers and import absorbances to plot
wavenumbers = np.linspace(1800, 402, 700)
df = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/data/lab matrix.dat",
    sep="\t",
)
X = df.loc[:, "1800":"402"]

# import feature importance
lab_feature_males = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/results/lab_feature_males.csv"
)

lab_feature_females = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/results/lab_features_females.csv"
)

semi_features_females_highres = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/results/semi_features_females_highres.csv"
)

semi_features_males_highres = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/results/semi_features_males_highres.csv"
)

semi_features_males_mediumhres = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/results/semi_features_males_mediumres.csv"
)


semi_features_females_mediumhres = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/results/semi_features_females_mediumres.csv"
)

semi_features_females_lowres = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/results/semi_features_females_lowres.csv"
)

semi_features_males_lowres = pd.read_csv(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/results/semi_features_males_lowres.csv"
)


# PLOT
plt.rcParams.update({"font.size": 12})

fig, ((ax, ax2), (ax3, ax4), (ax5, ax6), (ax7, ax8)) = plt.subplots(
    4, 2, figsize=(12, 8), sharey=True
)


plt.subplots_adjust(hspace=0)

females = [ax, ax3, ax5, ax7]
events = [
    lab_feature_females,
    semi_features_females_highres,
    semi_features_females_mediumhres,
    semi_features_females_lowres,
]

titles = [
    "A. Laboratory reared\n(6 different ages)",
    "B. Semi-field reared\n(high-resolution = 11 age-classes)",
    "C. Semi-field reared\n(medium-resolution = 6 age-classes)",
    "D. Semi-field reared\n(low-resolution = 4 age-classes)",
]

for t, title, event in zip(females, titles, events):
    event["norm"] = (event["Coefficients"] - event["Coefficients"].min()) / (
        event["Coefficients"].max() - event["Coefficients"].min()
    )
    t.stem(
        event.iloc[:, 1], event.iloc[:, 3], markerfmt=" ", linefmt="C2-", basefmt=" "
    )
    t.plot(
        wavenumbers,
        2.5 * np.mean(X, axis=0),
        color="#290000",
        label="Mean Spectrum",
        lw=2,
    )
    t.set_xlim(1800, 400)
    t.set_ylim(0, 2)
    t.set_yticks([0, 0.5, 1, 1.5])

    t.annotate(text=title, xy=(1700, 1.3), xytext=(1700, 1.3), fontsize=12)

for i in [ax, ax2, ax3, ax4, ax5, ax6]:
    i.set_xticks([])


titles = [
    "E. Laboratory reared\n(3 different ages)",
    "F. Semi-field reared\n(high-resolution = 5 age-classes)",
    "G. Semi-field reared\n(medium-resolution = 3 age-classes)",
    "H. Semi-field reared\n(low-resolution = 2 age-classes)",
]

males = [ax2, ax4, ax6, ax8]
male_events = [
    lab_feature_males,
    semi_features_males_highres,
    semi_features_males_mediumhres,
    semi_features_males_lowres,
]

for t, title, male_event in zip(males, titles, male_events):
    male_event["norm"] = (
        male_event["Coefficients"] - male_event["Coefficients"].min()
    ) / (male_event["Coefficients"].max() - male_event["Coefficients"].min())
    t.stem(
        male_event.iloc[:, 1],
        male_event.iloc[:, 3],
        markerfmt=" ",
        linefmt="C2-",
        basefmt=" ",
    )
    t.plot(
        wavenumbers,
        2.5 * np.mean(X, axis=0),
        color="#290000",
        label="Mean Spectrum",
        lw=2,
    )
    t.set_xlim(1800, 400)
    t.set_ylim(0, 1.8)
    t.set_yticks([0, 0.5, 1, 1.5])

    t.annotate(text=title, xy=(1700, 1.3), xytext=(1700, 1.3), fontsize=12)

fig.text(0.1, 1, "Ae. albopictus", fontweight="bold", fontsize=14, fontstyle='italic')
fig.text(0.24, 1, "females", fontweight="bold", fontsize=14)



fig.text(0.55, 1, "Ae. albopictus", fontweight="bold", fontsize=14, fontstyle='italic')
fig.text(0.69, 1, "males", fontweight="bold", fontsize=14)

fig.text(0.5, 0.03, "Wavenumber (cm⁻¹)", fontsize=14, fontweight="bold", ha="center")
fig.text(
    0.07,
    0.5,
    "Coefficient values",
    fontsize=14,
    fontweight="bold",
    rotation="vertical",
    ha="center",
    va="center",
)


fig.text(
    x=0.13,
    y=0.89,
    s="C=O stretch",
    rotation=45,
    color="r",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.16,
    y=0.89,
    s="Amide I",
    rotation=45,
    color="orange",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.19,
    y=0.89,
    s="Amide II",
    rotation=45,
    color="orange",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.22,
    y=0.89,
    s="C-H bend",
    rotation=45,
    color="green",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.26,
    y=0.89,
    s="Amide III",
    rotation=45,
    color="orange",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.30,
    y=0.89,
    s="C-O stretch",
    rotation=45,
    color="red",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.40,
    y=0.89,
    s="-(CH$_2$) - rotation",
    rotation=45,
    color="green",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.42,
    y=0.89,
    s="C-O torsion",
    rotation=45,
    color="red",
    fontweight="bold",
    fontsize=10,
)


fig.text(
    x=0.55,
    y=0.89,
    s="C=O stretch",
    rotation=45,
    color="r",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.58,
    y=0.89,
    s="Amide I",
    rotation=45,
    color="orange",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.61,
    y=0.89,
    s="Amide II",
    rotation=45,
    color="orange",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.65,
    y=0.89,
    s="C-H bend",
    rotation=45,
    color="green",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.69,
    y=0.89,
    s="Amide III",
    rotation=45,
    color="orange",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.73,
    y=0.89,
    s="C-O stretch",
    rotation=45,
    color="red",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.83,
    y=0.89,
    s="-(CH$_2$) - rotation",
    rotation=45,
    color="green",
    fontweight="bold",
    fontsize=10,
)

fig.text(
    x=0.85,
    y=0.89,
    s="C-O torsion",
    rotation=45,
    color="red",
    fontweight="bold",
    fontsize=10,
)


for ax in fig.get_axes():
    ax.axvspan(xmin=1800, xmax=1700, alpha=0.1, color="red")
    ax.axvspan(xmin=1700, xmax=1500, alpha=0.1, color="orange")
    ax.axvspan(xmin=1500, xmax=1300, alpha=0.1, color="green")
    ax.axvspan(xmin=1300, xmax=1200, alpha=0.1, color="orange")
    ax.axvspan(xmin=1200, xmax=950, alpha=0.1, color="red")
    ax.axvspan(xmin=750, xmax=700, alpha=0.1, color="green")
    ax.axvspan(xmin=700, xmax=600, alpha=0.1, color="red")

plt.savefig(
    "/Users/mauropazmino/Documents/University/Albopictus_project/analysis/plots/Mattia_Fig3.png",
    dpi=300,
    bbox_inches="tight",
)
