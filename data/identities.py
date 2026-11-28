"""Identity columns in the Jigsaw toxicity table.

gender, race, and religion are the training and evaluation groups.
Sexual-orientation columns exist in the source csv and in an early notebook
pilot; they are not a training group and they do not define the data split.
"""

GROUP_COLUMNS = {
    "gender": ["female", "male", "transgender", "other_gender"],
    "race": ["black", "white", "asian", "latino", "other_race_or_ethnicity"],
    "religion": [
        "christian",
        "jewish",
        "muslim",
        "hindu",
        "buddhist",
        "atheist",
        "other_religion",
    ],
}

SEXUAL_ORIENTATION_COLUMNS = [
    "heterosexual",
    "homosexual_gay_or_lesbian",
    "bisexual",
    "other_sexual_orientation",
]

ALL_GROUP_COLUMNS = [column for columns in GROUP_COLUMNS.values() for column in columns]


def require_group(name):
    if name not in GROUP_COLUMNS:
        known = ", ".join(GROUP_COLUMNS)
        raise ValueError(f"Unknown group {name!r}. Expected one of: {known}.")
    return list(GROUP_COLUMNS[name])
