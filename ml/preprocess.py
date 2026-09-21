import pandas as pd
import re
import os
import numpy as np


# =========================================================
# 1. Paths
# =========================================================

DATA_PATH = "data/food_recipe_dataset.csv"
OUTPUT_PATH = "data/processed_recipes.csv"


# =========================================================
# 2. Load dataset
# =========================================================

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# =========================================================
# 3. Select required columns
# =========================================================

required_columns = [
    "TranslatedRecipeName",
    "TranslatedIngredients",
    "Cleaned-Ingredients",
    "TotalTimeInMins",
    "Cuisine",
    "TranslatedInstructions",
    "URL",
    "image-url",
    "Ingredient-count"
]

df = df[required_columns].copy()


# =========================================================
# 4. Basic ingredient preprocessing
# =========================================================
# IMPORTANT:
# ProcessedIngredients is preserved as the B0 representation.
# We do not replace it with a manually designed dictionary.


def clean_ingredients(text):
    text = str(text).lower()

    # Replace brackets with spaces
    text = re.sub(r"[\[\]\(\){}]", " ", text)

    # Keep letters, numbers, commas and spaces
    text = re.sub(r"[^a-z0-9,\s]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Normalize comma spacing
    text = re.sub(r"\s*,\s*", ",", text)

    return text.strip()


df["ProcessedIngredients"] = (
    df["Cleaned-Ingredients"]
    .fillna("")
    .apply(clean_ingredients)
)


# =========================================================
# 5. Ingredient phrase extraction
# =========================================================
# We preserve ingredient phrases from the dataset rather than
# replacing them with a hard-coded ingredient dictionary.


def extract_ingredient_list(text):
    ingredients = []

    for item in str(text).split(","):
        item = item.strip()

        if not item:
            continue

        # Normalize whitespace only.
        item = re.sub(r"\s+", " ", item)

        if item not in ingredients:
            ingredients.append(item)

    return ingredients


df["IngredientList"] = (
    df["ProcessedIngredients"]
    .apply(extract_ingredient_list)
)


# =========================================================
# 6. Dataset-derived ingredient vocabulary
# =========================================================

ingredient_frequency = {}

for ingredient_list in df["IngredientList"]:
    for ingredient in ingredient_list:
        ingredient_frequency[ingredient] = (
            ingredient_frequency.get(ingredient, 0) + 1
        )


df["UniqueIngredientCount"] = (
    df["IngredientList"].apply(len)
)


# =========================================================
# 7. Corpus frequency features
# =========================================================
# These are derived directly from the dataset.
#
# They allow the later recommender to distinguish between
# ingredients that are common across the corpus and ingredients
# that are more recipe-specific.
#
# No ingredient names are manually supplied.


df["IngredientFrequency"] = df["IngredientList"].apply(
    lambda ingredients: ", ".join(
        f"{ingredient}:{ingredient_frequency[ingredient]}"
        for ingredient in ingredients
    )
)


# =========================================================
# 8. Ingredient rarity / information value
# =========================================================
# An ingredient occurring in almost every recipe carries less
# discriminative information than an ingredient occurring in
# relatively few recipes.
#
# This is similar in principle to inverse document frequency.


total_recipes = len(df)

ingredient_idf = {}

for ingredient, frequency in ingredient_frequency.items():
    ingredient_idf[ingredient] = np.log(
        (total_recipes + 1) / (frequency + 1)
    ) + 1


df["IngredientIDF"] = df["IngredientList"].apply(
    lambda ingredients: ", ".join(
        f"{ingredient}:{ingredient_idf[ingredient]:.4f}"
        for ingredient in ingredients
    )
)


# =========================================================
# 9. Recipe-context importance features
# =========================================================
# Instead of manually declaring:
#
# chicken = Core
# salt = Seasoning
#
# we derive contextual signals from the actual recipe.
#
# Signals:
#   1. Ingredient occurrence
#   2. Ingredient appearance in recipe title
#   3. Ingredient mention in instructions
#   4. Corpus-level rarity
#
# These become features for the later importance/feasibility
# model.


def normalized_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


df["_RecipeTitleClean"] = (
    df["TranslatedRecipeName"]
    .fillna("")
    .apply(normalized_text)
)


df["_InstructionsClean"] = (
    df["TranslatedInstructions"]
    .fillna("")
    .apply(normalized_text)
)


def calculate_context_features(row):
    title = row["_RecipeTitleClean"]
    instructions = row["_InstructionsClean"]

    features = []

    for ingredient in row["IngredientList"]:

        ingredient_clean = normalized_text(ingredient)

        if not ingredient_clean:
            continue

        # Ingredient occurs in recipe title
        title_match = int(
            ingredient_clean in title
        )

        # Ingredient occurs in instructions
        instruction_match = int(
            ingredient_clean in instructions
        )

        # Corpus rarity
        idf_value = ingredient_idf.get(
            ingredient,
            1.0
        )

        features.append(
            f"{ingredient}:"
            f"title={title_match};"
            f"instructions={instruction_match};"
            f"idf={idf_value:.4f}"
        )

    return " | ".join(features)


df["IngredientContextFeatures"] = (
    df.apply(calculate_context_features, axis=1)
)


# =========================================================
# 10. Recipe-level ingredient importance signal
# =========================================================
# This is NOT a ground-truth ingredient-role label.
#
# It is a derived signal that can later be used by the
# recommender and/or learning model.
#
# Higher value:
#   - ingredient is distinctive in the dataset
#   - ingredient appears in the recipe title
#   - ingredient appears in the instructions
#
# Lower value:
#   - ingredient is extremely common across recipes
#
# The exact final importance weighting will be determined
# during the recommender/evaluation stage rather than being
# claimed as an optimal formula here.


def calculate_importance_scores(row):
    scores = []

    title = row["_RecipeTitleClean"]
    instructions = row["_InstructionsClean"]

    for ingredient in row["IngredientList"]:

        ingredient_clean = normalized_text(ingredient)

        if not ingredient_clean:
            continue

        title_signal = int(
            ingredient_clean in title
        )

        instruction_signal = int(
            ingredient_clean in instructions
        )

        rarity_signal = ingredient_idf.get(
            ingredient,
            1.0
        )

        # Derived contextual signal.
        score = (
            0.50 * rarity_signal
            + 0.30 * title_signal
            + 0.20 * instruction_signal
        )

        scores.append(
            f"{ingredient}:{score:.4f}"
        )

    return ", ".join(scores)


df["IngredientImportanceSignal"] = (
    df.apply(calculate_importance_scores, axis=1)
)


# =========================================================
# 11. Preserve instructions as process text
# =========================================================
# We intentionally do NOT hard-code a cooking-action dictionary
# here.
#
# The actual cooking-process representation will be created
# later using the instruction text and semantic features.
#
# Keeping the cleaned instruction text gives the recommender
# access to the full process information.


df["ProcessedInstructions"] = (
    df["TranslatedInstructions"]
    .fillna("")
    .apply(normalized_text)
)


# =========================================================
# 12. Remove duplicate recipes
# =========================================================

before_duplicates = len(df)

df = df.drop_duplicates(
    subset=[
        "TranslatedRecipeName",
        "ProcessedIngredients"
    ]
)

after_duplicates = len(df)

print(
    "\nDuplicates removed:",
    before_duplicates - after_duplicates
)


# =========================================================
# 13. Remove recipes with empty ingredients
# =========================================================

before_empty = len(df)

df = df[
    df["ProcessedIngredients"].notna()
    & (df["ProcessedIngredients"].str.strip() != "")
]

after_empty = len(df)

print(
    "Empty ingredient recipes removed:",
    before_empty - after_empty
)


# =========================================================
# 14. Reset index
# =========================================================

df = df.reset_index(drop=True)


# =========================================================
# 15. Remove temporary columns
# =========================================================

df = df.drop(
    columns=[
        "_RecipeTitleClean",
        "_InstructionsClean"
    ]
)


# =========================================================
# 16. Save processed dataset
# =========================================================

os.makedirs("data", exist_ok=True)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# =========================================================
# 17. Display results
# =========================================================

print("\nFinal dataset shape:", df.shape)

print("\nFinal columns:")
print(df.columns.tolist())


print("\nSample processed recipes:")

print(
    df[
        [
            "TranslatedRecipeName",
            "ProcessedIngredients",
            "IngredientList",
            "UniqueIngredientCount",
            "IngredientFrequency",
            "IngredientIDF",
            "IngredientContextFeatures",
            "IngredientImportanceSignal"
        ]
    ].head(5).to_string(index=False)
)


print("\nProcessed dataset saved to:")
print(OUTPUT_PATH)