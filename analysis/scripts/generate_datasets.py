import sys

sys.path.append('./src')

from process_data import import_labdata, import_semidata, transform_with_conditions


link1 = './redoanalysis/redata/lab matrix.dat'
link2 = './redoanalysis/redata/semi-field matrix.dat'

females_lab, males_lab = import_labdata(link1)
females_semi, males_semi = import_semidata(link2)

# females
highres_map = [
    (['01,02,03d'], '1-3d'),
    (['04,05,06d'], '4-6d'),
    (['07,08,09d'], '7-9d'), 
    (['10,11,12d'], '10-12d'),
    (['13,14,15d'], '13-15d'),
    (['16,17,18d'], '16-18d'),
    (['19,20,21d'], '19-21d'),
    (['22,23,24d'], '22-24d'),
    (['25,26,27d'], '25-27d'), 
    (['28,29,30d'], '28-30d'),
    (['31,32,33d'], '31-33d')]

semi_highres_females = transform_with_conditions(
    females_semi,
    column_name="Age",
    condition_choice_map=highres_map,
    new_column_name="Age groups",
    default_value="ERROR"
)

mediumres_map = [
    (['01,02,03d', '04,05,06d'], '1-6d'),
    (['07,08,09d', '10,11,12d'], '7-12d'),
    (['13,14,15d', '16,17,18d'], '13-18d'),
    (['19,20,21d', '22,23,24d'], '19-24d'),
    (['25,26,27d', '28,29,30d'], '25-30d'),
    (['31,32,33d'], '31-33d'),
]

semi_midres_females = transform_with_conditions(
    females_semi,
    column_name="Age",
    condition_choice_map=mediumres_map,
    new_column_name="Age groups",
    default_value="ERROR"
)

lowres_map = [
    (['01,02,03d', '04,05,06d', '07,08,09d'], '1-9d'),
    (['10,11,12d','13,14,15d', '16,17,18d'], '10-18d'),
    (['19,20,21d', '22,23,24d','25,26,27d'], '19-27d'),
    (['28,29,30d','31,32,33d'], '28-33d')
]

semi_lowres_females = transform_with_conditions(
    females_semi,
    column_name="Age",
    condition_choice_map=lowres_map,
    new_column_name="Age groups",
    default_value="ERROR"
)

print(semi_highres_females['Age groups'].value_counts())
print(semi_midres_females['Age groups'].value_counts())
print(semi_lowres_females['Age groups'].value_counts())
print(females_semi['Age'].value_counts())


# males

highres_map = [
    (['01,02,03d'], '1-3d'), 
    (['04,05,06d'], '4-6d'),
    (['07,08,09d'], '7-9d'),
    (['10,11,12d'], '10-12d'),
    (['13,14,15d'], '13-15d')
]

semi_highres_males = transform_with_conditions(
    males_semi,
    column_name="Age",
    condition_choice_map=highres_map,
    new_column_name="Age groups",
    default_value="ERROR"
)


mediumres_map = [
    (['01,02,03d', '04,05,06d'], '1-6d'),
    (['07,08,09d', '10,11,12d'], '7-12d'),
    (['13,14,15d'], '13-15d')
]

semi_midres_males = transform_with_conditions(
    males_semi,
    column_name="Age",
    condition_choice_map=mediumres_map,
    new_column_name="Age groups",
    default_value="ERROR"
)

lowres_map = [
    (['01,02,03d', '04,05,06d','07,08,09d'], '1-9d'),
    (['10,11,12d','13,14,15d'], '10-15d')
]

semi_lowres_males = transform_with_conditions(
    males_semi,
    column_name="Age",
    condition_choice_map=lowres_map,
    new_column_name="Age groups",
    default_value="ERROR")

print(semi_highres_males['Age groups'].value_counts())
print(semi_midres_males['Age groups'].value_counts())
print(semi_lowres_males['Age groups'].value_counts())
print(males_semi['Age'].value_counts())

# generate datasets

females_lab.to_csv("./redoanalysis/redata/processed/females_lab.csv", index=False)

males_lab.to_csv("./redoanalysis/redata/processed/males_lab.csv", index=False)

semi_highres_females.to_csv('./redoanalysis/redata/processed/semi_females_highres.csv',index=False)

semi_midres_females.to_csv('./redoanalysis/redata/processed/semi_females_midres.csv',index=False)

semi_lowres_females.to_csv('./redoanalysis/redata/processed/semi_females_lowres.csv',index=False)

semi_highres_males.to_csv('./redoanalysis/redata/processed/semi_males_highres.csv',index=False)

semi_midres_males.to_csv('./redoanalysis/redata/processed/semi_males_midres.csv',index=False)

semi_lowres_males.to_csv('./redoanalysis/redata/processed/semi_males_lowres.csv',index=False)