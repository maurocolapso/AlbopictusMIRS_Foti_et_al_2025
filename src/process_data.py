import pandas as pd
import numpy as np


# Labdata sets

def import_labdata(link):
    lab_data = pd.read_csv(link, sep="\t")
    lab_data.rename(columns={"Cat1": "Specie",
                          "Cat2": "Sex",
                          "Cat3": "Age"},
                          inplace=True)
    dlist_lab = ["Specie", "Sex", "Age"]
    labels_lab = lab_data[dlist_lab]
    females_lab = lab_data.loc[(labels_lab["Sex"] == "f")]
    males_lab = lab_data.loc[(labels_lab["Sex"] == "m")]

    return females_lab, males_lab

def import_semidata(link):
    lab_data = pd.read_csv(link, sep="\t")
    lab_data.rename(columns={"Cat1":"Specie",
                              "Cat2":"Sex",
                              "ID":"Age"},
                              inplace=True)
    dlist_lab = ["Specie", "Sex", "Age"]
    labels_lab = lab_data[dlist_lab]
    females_lab = lab_data.loc[(labels_lab["Sex"] == "f")]
    males_lab = lab_data.loc[(labels_lab["Sex"] == "m")]

    return females_lab, males_lab

def transform_with_conditions(df,
                              column_name,
                              condition_choice_map,
                              new_column_name,
                              default_value="ERROR"):

    col = df[column_name]
    
    conditions = []
    choices = []
    
    for values, choice in condition_choice_map:
        condition = col.isin(values)
        conditions.append(condition)
        choices.append(choice)
    
    df_new = df.copy()
        
    df_new[new_column_name] = np.select(conditions, choices, default=default_value)
    return df_new