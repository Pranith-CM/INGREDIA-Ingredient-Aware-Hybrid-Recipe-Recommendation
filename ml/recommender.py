import os
import re
import pickle
import ast

import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

VECTORIZER_PATH = os.path.join(
    MODELS_DIR,
    "tfidf_vectorizer.pkl"
)

KNN_PATH = os.path.join(
    MODELS_DIR,
    "knn_model.pkl"
)

TRAIN_RECIPES_PATH = os.path.join(
    MODELS_DIR,
    "train_recipes.pkl"
)

TRAIN_EMBEDDINGS_PATH = os.path.join(
    MODELS_DIR,
    "train_semantic_embeddings.npy"
)

TRAIN_PROCESS_EMBEDDINGS_PATH = os.path.join(
    MODELS_DIR,
    "train_process_embeddings.npy"
)

SEMANTIC_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "semantic_model_name.txt"
)

PROCESSED_RECIPES_PATH = os.path.join(
    DATA_DIR,
    "processed_recipes.csv"
)

RAW_RECIPES_PATH = os.path.join(
    DATA_DIR,
    "food_recipe_dataset.csv"
)


# =========================================================
# LOAD MODELS + DATASET
# =========================================================

print("Loading recommendation models...")


with open(
    VECTORIZER_PATH,
    "rb"
) as file:

    vectorizer = pickle.load(
        file
    )


with open(
    KNN_PATH,
    "rb"
) as file:

    knn = pickle.load(
        file
    )


with open(
    TRAIN_RECIPES_PATH,
    "rb"
) as file:

    train_recipes = pickle.load(
        file
    )


train_semantic_embeddings = np.load(
    TRAIN_EMBEDDINGS_PATH
)


train_process_embeddings = np.load(
    TRAIN_PROCESS_EMBEDDINGS_PATH
)


with open(
    SEMANTIC_MODEL_PATH,
    "r",
    encoding="utf-8"
) as file:

    semantic_model_name = (
        file.read().strip()
    )


semantic_model = SentenceTransformer(
    semantic_model_name
)


# ---------------------------------------------------------
# Full dataset
#
# IMPORTANT:
#
# train_recipes = 4,750 recipes
# full_recipes  = 5,938 recipes
#
# The full dataset is used for application-level
# filtering and recipe IDs.
# ---------------------------------------------------------

if os.path.exists(
    PROCESSED_RECIPES_PATH
):

    full_recipes = pd.read_csv(
        PROCESSED_RECIPES_PATH
    )

else:

    full_recipes = pd.read_csv(
        RAW_RECIPES_PATH
    )


full_recipes = (
    full_recipes
    .reset_index(drop=True)
)


# =========================================================
# VALIDATION
# =========================================================

if len(train_recipes) != len(
    train_semantic_embeddings
):

    raise ValueError(
        "Mismatch between train recipes "
        "and semantic embeddings."
    )


if len(train_recipes) != len(
    train_process_embeddings
):

    raise ValueError(
        "Mismatch between train recipes "
        "and process embeddings."
    )


if (
    "TranslatedRecipeName"
    not in full_recipes.columns
):

    raise ValueError(
        "Dataset must contain "
        "TranslatedRecipeName."
    )


if (
    "IngredientList"
    not in full_recipes.columns
):

    raise ValueError(
        "Processed dataset must contain "
        "IngredientList."
    )


# =========================================================
# FULL DATASET TF-IDF MATRIX
#
# The vectorizer was trained using the training split,
# but it can transform all 5,938 application recipes.
# =========================================================

if (
    "ProcessedIngredients"
    in full_recipes.columns
):

    full_processed_text = (
        full_recipes[
            "ProcessedIngredients"
        ]
        .fillna("")
        .astype(str)
        .tolist()
    )

else:

    full_processed_text = (
        full_recipes[
            "IngredientList"
        ]
        .fillna("")
        .astype(str)
        .tolist()
    )


full_tfidf_matrix = (
    vectorizer.transform(
        full_processed_text
    )
)


print(
    "Models loaded successfully."
)

print(
    "Semantic model:",
    semantic_model_name
)

print(
    "Full evolution dataset:",
    len(full_recipes),
    "recipes"
)


# =========================================================
# BASIC VALUE CONVERSION
#
# Prevents pandas / NumPy objects from leaking into API
# results.
# =========================================================

def python_value(value):

    if value is None:
        return None

    if isinstance(
        value,
        np.generic
    ):

        return value.item()

    if isinstance(
        value,
        np.ndarray
    ):

        return [
            python_value(item)
            for item in value.tolist()
        ]

    if isinstance(
        value,
        (list, tuple)
    ):

        return [
            python_value(item)
            for item in value
        ]

    if isinstance(
        value,
        dict
    ):

        return {
            str(key):
                python_value(item)
            for key, item in value.items()
        }

    if isinstance(
        value,
        float
    ):

        if np.isnan(value):
            return None

        if np.isinf(value):
            return None

    try:

        if pd.isna(value):
            return None

    except (
        TypeError,
        ValueError
    ):

        pass

    return value


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def clean_ingredient(
    value
):

    if value is None:
        return ""

    value = str(
        value
    ).lower().strip()

    value = re.sub(
        r"[^a-z0-9\s]",
        " ",
        value
    )

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    return value.strip()


def normalize_ingredient_token(
    token
):
    """
    Conservative singular normalization.

    Examples:

        eggs -> egg
        onions -> onion
        tomatoes -> tomato

    But:

        rice -> rice
        rice flour -> rice flour

    The important point is that normalization is performed
    token-by-token while whole ingredient phrases are still
    compared exactly.
    """

    token = clean_ingredient(
        token
    )

    if not token:
        return ""

    protected_endings = (
        "ss",
        "us",
        "is",
        "ous",
        "eous",
        "ics",
    )

    if token.endswith(
        protected_endings
    ):

        return token

    if (
        token.endswith("ies")
        and len(token) > 4
    ):

        return (
            token[:-3]
            + "y"
        )

    if (
        token.endswith("s")
        and len(token) > 3
    ):

        return token[:-1]

    return token


def canonicalize_ingredient_phrase(
    value
):

    value = clean_ingredient(
        value
    )

    if not value:
        return ""

    tokens = []

    for token in value.split():

        normalized = (
            normalize_ingredient_token(
                token
            )
        )

        if normalized:
            tokens.append(
                normalized
            )

    return " ".join(
        tokens
    ).strip()


def prepare_user_ingredients(
    user_ingredients
):

    if isinstance(
        user_ingredients,
        str
    ):

        user_ingredients = [
            item.strip()
            for item
            in user_ingredients.split(",")
        ]

    cleaned = []

    seen = set()

    for ingredient in (
        user_ingredients
        or []
    ):

        original = clean_ingredient(
            ingredient
        )

        canonical = (
            canonicalize_ingredient_phrase(
                original
            )
        )

        if (
            canonical
            and canonical not in seen
        ):

            cleaned.append(
                original
            )

            seen.add(
                canonical
            )

    return cleaned


# =========================================================
# RECIPE INGREDIENT LIST
# =========================================================

def get_recipe_ingredient_list(
    recipe
):

    # -----------------------------------------------------
    # Pandas Series
    # -----------------------------------------------------

    if isinstance(
        recipe,
        pd.Series
    ):

        value = recipe.get(
            "IngredientList",
            []
        )

    # -----------------------------------------------------
    # Dictionary
    # -----------------------------------------------------

    elif isinstance(
        recipe,
        dict
    ):

        value = recipe.get(
            "IngredientList",
            []
        )

    else:

        return []


    # -----------------------------------------------------
    # Already a Python list
    # -----------------------------------------------------

    if isinstance(
        value,
        list
    ):

        result = []

        for item in value:

            cleaned = clean_ingredient(
                item
            )

            if cleaned:
                result.append(
                    cleaned
                )

        return result


    # -----------------------------------------------------
    # Missing value
    # -----------------------------------------------------

    if value is None:

        return []


    try:

        if pd.isna(value):

            return []

    except (
        TypeError,
        ValueError
    ):

        pass


    value = str(
        value
    ).strip()


    if not value:

        return []


    # -----------------------------------------------------
    # Stored Python-list representation
    #
    # Example:
    #
    # ['rice', 'eggs', 'onion']
    # -----------------------------------------------------

    if (
        value.startswith("[")
        and value.endswith("]")
    ):

        try:

            parsed = ast.literal_eval(
                value
            )

            if isinstance(
                parsed,
                list
            ):

                result = []

                for item in parsed:

                    cleaned = (
                        clean_ingredient(
                            item
                        )
                    )

                    if cleaned:
                        result.append(
                            cleaned
                        )

                return result

        except (
            ValueError,
            SyntaxError
        ):

            pass

        value = value[1:-1]


    # -----------------------------------------------------
    # Comma-separated fallback
    # -----------------------------------------------------

    result = []

    for item in value.split(","):

        cleaned = clean_ingredient(
            item
        )

        if cleaned:
            result.append(
                cleaned
            )

    return result


# =========================================================
# STRICT INGREDIENT MATCHING
# =========================================================

def ingredient_direct_match(
    recipe_ingredient,
    user_ingredient
):
    """
    Strict whole-phrase comparison.

    Examples:

        egg  <-> eggs
        onion <-> onions

        rice <-> rice
            YES

        rice <-> rice flour
            NO

        egg <-> egg flour
            NO
    """

    recipe_canonical = (
        canonicalize_ingredient_phrase(
            recipe_ingredient
        )
    )

    user_canonical = (
        canonicalize_ingredient_phrase(
            user_ingredient
        )
    )

    if (
        not recipe_canonical
        or not user_canonical
    ):

        return False

    return (
        recipe_canonical
        == user_canonical
    )


def ingredient_match_quality(
    recipe_ingredient,
    user_ingredient
):
    """
    Soft ingredient overlap signal.

    IMPORTANT:

    This is used only for ranking / analysis.

    It is NEVER used for the hard feasibility filter.
    """

    recipe = (
        canonicalize_ingredient_phrase(
            recipe_ingredient
        )
    )

    user = (
        canonicalize_ingredient_phrase(
            user_ingredient
        )
    )

    if (
        not recipe
        or not user
    ):

        return 0.0


    if recipe == user:

        return 1.0


    recipe_tokens = set(
        recipe.split()
    )

    user_tokens = set(
        user.split()
    )

    overlap = (
        recipe_tokens
        .intersection(
            user_tokens
        )
    )

    if not overlap:

        return 0.0


    requested_coverage = (
        len(overlap)
        / len(user_tokens)
    )

    recipe_specificity = (
        len(overlap)
        / len(recipe_tokens)
    )

    return float(
        requested_coverage
        * recipe_specificity
    )


# =========================================================
# STRICT RECIPE FILTER
# =========================================================

def recipe_contains_all_ingredients(
    recipe,
    user_ingredients
):

    recipe_ingredients = (
        get_recipe_ingredient_list(
            recipe
        )
    )

    if not recipe_ingredients:

        return False


    for user_ingredient in (
        user_ingredients
    ):

        found = any(
            ingredient_direct_match(
                recipe_ingredient,
                user_ingredient
            )
            for recipe_ingredient
            in recipe_ingredients
        )

        if not found:

            return False


    return True


# =========================================================
# MATCHED INGREDIENTS
# =========================================================

def get_matched_ingredients(
    recipe,
    user_ingredients
):

    recipe_ingredients = (
        get_recipe_ingredient_list(
            recipe
        )
    )

    matched = []

    for user_ingredient in (
        user_ingredients
    ):

        match = next(
            (
                recipe_ingredient
                for recipe_ingredient
                in recipe_ingredients
                if ingredient_direct_match(
                    recipe_ingredient,
                    user_ingredient
                )
            ),
            None
        )

        if match is not None:

            matched.append(
                match
            )

    return matched


# =========================================================
# MISSING RECIPE INGREDIENTS
# =========================================================

def get_missing_recipe_ingredients(
    recipe,
    user_ingredients
):

    recipe_ingredients = (
        get_recipe_ingredient_list(
            recipe
        )
    )

    missing = []

    for recipe_ingredient in (
        recipe_ingredients
    ):

        found = any(
            ingredient_direct_match(
                recipe_ingredient,
                user_ingredient
            )
            for user_ingredient
            in user_ingredients
        )

        if not found:

            if (
                recipe_ingredient
                not in missing
            ):

                missing.append(
                    recipe_ingredient
                )

    return missing


# =========================================================
# REQUESTED INGREDIENT COVERAGE
# =========================================================

def calculate_requested_coverage(
    recipe,
    user_ingredients
):

    if not user_ingredients:

        return 0.0

    matched = (
        get_matched_ingredients(
            recipe,
            user_ingredients
        )
    )

    return float(
        len(matched)
        / len(user_ingredients)
    )


# =========================================================
# DATASET-DERIVED INGREDIENT IMPORTANCE
# =========================================================

def parse_importance_signal(
    recipe
):

    if isinstance(
        recipe,
        pd.Series
    ):

        value = recipe.get(
            "IngredientImportanceSignal",
            ""
        )

    elif isinstance(
        recipe,
        dict
    ):

        value = recipe.get(
            "IngredientImportanceSignal",
            ""
        )

    else:

        return {}


    if value is None:

        return {}


    try:

        if pd.isna(value):

            return {}

    except (
        TypeError,
        ValueError
    ):

        pass


    value = str(
        value
    ).strip()


    if not value:

        return {}


    importance = {}


    for item in value.split(","):

        item = item.strip()


        if ":" not in item:

            continue


        ingredient, score = (
            item.rsplit(
                ":",
                1
            )
        )


        ingredient = (
            clean_ingredient(
                ingredient
            )
        )


        try:

            score = float(
                score
            )

        except (
            TypeError,
            ValueError
        ):

            continue


        if ingredient:

            importance[
                ingredient
            ] = score


    return importance


def calculate_query_ingredient_importance(
    recipe,
    user_ingredients
):

    recipe_ingredients = (
        get_recipe_ingredient_list(
            recipe
        )
    )

    if not recipe_ingredients:

        return 0.0


    signal = (
        parse_importance_signal(
            recipe
        )
    )


    matched_scores = []


    for user_ingredient in (
        user_ingredients
    ):

        best = 0.0


        for recipe_ingredient in (
            recipe_ingredients
        ):

            if ingredient_direct_match(
                recipe_ingredient,
                user_ingredient
            ):

                best = max(
                    best,
                    signal.get(
                        recipe_ingredient,
                        0.0
                    )
                )


        matched_scores.append(
            best
        )


    if not matched_scores:

        return 0.0


    all_scores = [
        signal.get(
            ingredient,
            0.0
        )
        for ingredient
        in recipe_ingredients
    ]


    total = sum(
        all_scores
    )


    if total <= 0:

        return float(
            len(matched_scores)
            / max(
                len(recipe_ingredients),
                1
            )
        )


    return float(
        np.clip(
            sum(matched_scores)
            / total,
            0.0,
            1.0
        )
    )


# =========================================================
# FEASIBILITY
# =========================================================

def calculate_feasibility(
    recipe,
    user_ingredients
):

    recipe_ingredients = (
        get_recipe_ingredient_list(
            recipe
        )
    )

    if not recipe_ingredients:

        return 0.0


    matched = 0


    for recipe_ingredient in (
        recipe_ingredients
    ):

        if any(
            ingredient_direct_match(
                recipe_ingredient,
                user_ingredient
            )
            for user_ingredient
            in user_ingredients
        ):

            matched += 1


    score = (
        matched
        / len(recipe_ingredients)
    )


    return float(
        np.clip(
            score,
            0.0,
            1.0
        )
    )


# =========================================================
# NORMALIZATION
# =========================================================

def min_max_normalize(
    scores
):

    scores = np.asarray(
        scores,
        dtype=float
    )


    if len(scores) == 0:

        return scores


    minimum = np.min(
        scores
    )

    maximum = np.max(
        scores
    )


    if (
        maximum - minimum
        < 1e-12
    ):

        return np.ones_like(
            scores
        )


    return (
        scores - minimum
    ) / (
        maximum - minimum
    )


# =========================================================
# TF-IDF SIMILARITY
# =========================================================

def calculate_tfidf_scores(
    user_ingredients,
    candidate_indices
):

    user_text = ", ".join(
        user_ingredients
    )


    user_vector = (
        vectorizer.transform(
            [user_text]
        )
    )


    candidate_matrix = (
        full_tfidf_matrix[
            candidate_indices
        ]
    )


    scores = cosine_similarity(
        user_vector,
        candidate_matrix
    )[0]


    return np.asarray(
        scores,
        dtype=float
    )


# =========================================================
# SEMANTIC INGREDIENT SIMILARITY
# =========================================================

def calculate_semantic_scores(
    user_ingredients,
    candidate_indices
):

    user_text = ", ".join(
        user_ingredients
    )


    user_embedding = (
        semantic_model.encode(
            [user_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]
    )


    recipe_texts = []


    for index in (
        candidate_indices
    ):

        recipe = (
            full_recipes.iloc[
                int(index)
            ]
        )


        recipe_texts.append(
            ", ".join(
                get_recipe_ingredient_list(
                    recipe
                )
            )
        )


    if not recipe_texts:

        return np.array(
            [],
            dtype=float
        )


    embeddings = (
        semantic_model.encode(
            recipe_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
    )


    scores = np.dot(
        embeddings,
        user_embedding
    )


    return np.asarray(
        scores,
        dtype=float
    )


# =========================================================
# COOKING PROCESS SIMILARITY
# =========================================================

def calculate_process_scores(
    user_ingredients,
    candidate_indices
):

    user_text = ", ".join(
        user_ingredients
    )


    user_embedding = (
        semantic_model.encode(
            [user_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]
    )


    instruction_texts = []


    for index in (
        candidate_indices
    ):

        recipe = (
            full_recipes.iloc[
                int(index)
            ]
        )


        instruction = recipe.get(
            "ProcessedInstructions",
            ""
        )


        if (
            instruction is None
            or pd.isna(instruction)
            or not str(
                instruction
            ).strip()
        ):

            instruction = recipe.get(
                "TranslatedInstructions",
                ""
            )


        if (
            instruction is None
            or pd.isna(instruction)
        ):

            instruction = ""


        instruction_texts.append(
            str(
                instruction
            )
        )


    if not instruction_texts:

        return np.array(
            [],
            dtype=float
        )


    embeddings = (
        semantic_model.encode(
            instruction_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
    )


    scores = np.dot(
        embeddings,
        user_embedding
    )


    return np.asarray(
        scores,
        dtype=float
    )


# =========================================================
# INGREDIENT INTELLIGENCE
# =========================================================

def build_ingredient_intelligence(
    recipe,
    user_ingredients
):

    ingredients = (
        get_recipe_ingredient_list(
            recipe
        )
    )


    signal = (
        parse_importance_signal(
            recipe
        )
    )


    values = np.array(
        [
            signal.get(
                ingredient,
                0.0
            )
            for ingredient
            in ingredients
        ],
        dtype=float
    )


    if (
        len(values)
        and np.max(values)
        > np.min(values)
    ):

        normalized = (
            values
            - np.min(values)
        ) / (
            np.max(values)
            - np.min(values)
        )

    else:

        normalized = np.ones(
            len(values),
            dtype=float
        )


    rows = []


    for ingredient, score in zip(
        ingredients,
        normalized
    ):

        available = any(
            ingredient_direct_match(
                ingredient,
                user
            )
            for user in user_ingredients
        )


        if score >= 0.80:

            role = "Core"

        elif score >= 0.55:

            role = "Major"

        elif score >= 0.30:

            role = "Supporting"

        elif score >= 0.12:

            role = "Seasoning"

        else:

            role = "Minor"


        rows.append(
            {
                "ingredient":
                    ingredient,

                "role":
                    role,

                "available":
                    bool(available),

                "importance":
                    round(
                        float(score),
                        4
                    ),
            }
        )


    return rows


# =========================================================
# RECIPE DETAIL BUILDER
# =========================================================

def _build_recipe_detail(
    recipe,
    recipe_id=None,
    user_ingredients=None
):

    if user_ingredients is None:

        user_ingredients = []


    user_ingredients = (
        prepare_user_ingredients(
            user_ingredients
        )
    )


    ingredients = (
        get_recipe_ingredient_list(
            recipe
        )
    )


    matched = (
        get_matched_ingredients(
            recipe,
            user_ingredients
        )
    )


    missing = (
        get_missing_recipe_ingredients(
            recipe,
            user_ingredients
        )
    )


    coverage = (
        calculate_requested_coverage(
            recipe,
            user_ingredients
        )
    )


    feasibility = (
        calculate_feasibility(
            recipe,
            user_ingredients
        )
    )


    # =====================================================
    # TIME
    # =====================================================

    time_value = recipe.get(
        "TotalTimeInMins",
        None
    )


    try:

        if pd.isna(
            time_value
        ):

            time_value = None

    except (
        TypeError,
        ValueError
    ):

        pass


    if time_value is not None:

        try:

            time_value = int(
                time_value
            )

        except (
            TypeError,
            ValueError
        ):

            pass


    # =====================================================
    # INSTRUCTIONS
    #
    # PRIMARY:
    # TranslatedInstructions
    #
    # FALLBACK:
    # ProcessedInstructions
    # =====================================================

    instructions = recipe.get(
        "TranslatedInstructions",
        ""
    )


    if (
        instructions is None
        or pd.isna(instructions)
        or not str(
            instructions
        ).strip()
    ):

        instructions = recipe.get(
            "ProcessedInstructions",
            ""
        )


    if (
        instructions is None
        or pd.isna(instructions)
    ):

        instructions = ""


    instructions = str(
        instructions
    ).strip()


    # =====================================================
    # URL
    # =====================================================

    url = recipe.get(
        "URL",
        ""
    )


    if (
        url is None
        or pd.isna(url)
    ):

        url = ""


    # =====================================================
    # IMAGE
    # =====================================================

    image_url = recipe.get(
        "image-url",
        ""
    )


    if (
        image_url is None
        or pd.isna(image_url)
    ):

        image_url = ""


    # =====================================================
    # INGREDIENT COUNT
    # =====================================================

    ingredient_count = len(
        ingredients
    )


    # =====================================================
    # WHY THIS RECIPE
    # =====================================================

    if user_ingredients:

        if (
            coverage >= 1.0
        ):

            if missing:

                why_this_recipe = (
                    "All requested ingredients "
                    "are present. "
                    f"{len(missing)} additional "
                    "ingredient(s) are needed "
                    "to complete the recipe."
                )

            else:

                why_this_recipe = (
                    "All requested ingredients "
                    "are present and no "
                    "additional recipe ingredients "
                    "are missing."
                )

        else:

            why_this_recipe = (
                "This recipe does not contain "
                "every requested ingredient."
            )

    else:

        why_this_recipe = (
            "Recipe from the complete "
            "recipe collection."
        )


    # =====================================================
    # FINAL OBJECT
    # =====================================================

    result = {

        "id":
            (
                int(recipe_id)
                if recipe_id is not None
                else None
            ),

        "recipe_name":
            str(
                recipe.get(
                    "TranslatedRecipeName",
                    "Untitled Recipe"
                )
            ),

        "cuisine":
            str(
                recipe.get(
                    "Cuisine",
                    "Cuisine not specified"
                )
            ),

        "time":
            time_value,

        "ingredients":
            ingredients,

        "processed_ingredients":
            str(
                recipe.get(
                    "ProcessedIngredients",
                    ""
                )
                or ""
            ),

        "instructions":
            instructions,

        "url":
            str(url),

        "image_url":
            str(image_url),

        "ingredient_count":
            ingredient_count,

        "matched_ingredients":
            matched,

        "missing_ingredients":
            missing,

        "coverage":
            round(
                float(coverage),
                4
            ),

        "feasibility":
            round(
                float(feasibility),
                4
            ),

        "ingredient_intelligence":
            build_ingredient_intelligence(
                recipe,
                user_ingredients
            ),

        "ingredient_roles":
            {},

        "why_this_recipe":
            why_this_recipe,
    }


    return python_value(
        result
    )


# =========================================================
# PUBLIC BUILD RECIPE ANALYSIS
#
# This function intentionally accepts BOTH:
#
#     build_recipe_analysis(42)
#
# and:
#
#     build_recipe_analysis(row, 42)
#
# so the Flask app can safely use either form.
# =========================================================

def build_recipe_analysis(
    recipe_or_id,
    user_ingredients=None,
    recipe_id=None
):

    # -----------------------------------------------------
    # Case 1:
    #
    # build_recipe_analysis(42)
    # -----------------------------------------------------

    if isinstance(
        recipe_or_id,
        (int, np.integer)
    ):

        index = int(
            recipe_or_id
        )


        if (
            index < 0
            or index >= len(
                full_recipes
            )
        ):

            return None


        recipe = (
            full_recipes.iloc[
                index
            ]
        )


        return _build_recipe_detail(
            recipe,
            recipe_id=index,
            user_ingredients=(
                user_ingredients
                or []
            )
        )


    # -----------------------------------------------------
    # Case 2:
    #
    # build_recipe_analysis(row, 42)
    #
    # -----------------------------------------------------

    if isinstance(
        recipe_or_id,
        pd.Series
    ):

        if recipe_id is None:

            try:

                recipe_id = int(
                    recipe_or_id.name
                )

            except (
                TypeError,
                ValueError
            ):

                recipe_id = None


        return _build_recipe_detail(
            recipe_or_id,
            recipe_id=recipe_id,
            user_ingredients=(
                user_ingredients
                or []
            )
        )


    # -----------------------------------------------------
    # Case 3:
    #
    # dictionary
    # -----------------------------------------------------

    if isinstance(
        recipe_or_id,
        dict
    ):

        return _build_recipe_detail(
            recipe_or_id,
            recipe_id=recipe_id,
            user_ingredients=(
                user_ingredients
                or []
            )
        )


    return None


# =========================================================
# RECOMMENDATION SYSTEM
# =========================================================

def recommend_recipes(
    user_ingredients,
    top_n=5
):

    user_ingredients = (
        prepare_user_ingredients(
            user_ingredients
        )
    )


    if not user_ingredients:

        return []


    try:

        top_n = int(
            top_n
        )

    except (
        TypeError,
        ValueError
    ):

        top_n = 5


    top_n = max(
        1,
        min(
            top_n,
            20
        )
    )


    # =====================================================
    # STEP 1
    #
    # HARD INGREDIENT FILTER
    #
    # Scan ALL 5,938 recipes.
    #
    # This is important.
    #
    # We do NOT first ask KNN for 100 and then filter,
    # because a valid strict recipe could be outside the
    # KNN top 100.
    # =====================================================

    feasible_indices = []


    for index in range(
        len(full_recipes)
    ):

        recipe = (
            full_recipes.iloc[
                index
            ]
        )


        if recipe_contains_all_ingredients(
            recipe,
            user_ingredients
        ):

            feasible_indices.append(
                index
            )


    if not feasible_indices:

        return []


    # =====================================================
    # STEP 2
    #
    # TF-IDF SCORE
    # =====================================================

    tfidf_scores_all = (
        calculate_tfidf_scores(
            user_ingredients,
            feasible_indices
        )
    )


    # Highest TF-IDF candidates first.
    tfidf_order = np.argsort(
        tfidf_scores_all
    )[::-1]


    # -----------------------------------------------------
    # Semantic/process models are expensive.
    #
    # The hard filter already considered every recipe.
    # We now use the strongest TF-IDF feasible candidates
    # as the re-ranking pool.
    # -----------------------------------------------------

    ranking_pool_size = min(
        max(
            80,
            top_n * 12
        ),
        len(feasible_indices)
    )


    selected_positions = (
        tfidf_order[
            :ranking_pool_size
        ]
    )


    candidate_indices = [
        feasible_indices[
            int(position)
        ]
        for position
        in selected_positions
    ]


    tfidf_scores = np.asarray(
        [
            tfidf_scores_all[
                int(position)
            ]
            for position
            in selected_positions
        ],
        dtype=float
    )


    # =====================================================
    # STEP 3
    #
    # SEMANTIC INGREDIENT SIMILARITY
    # =====================================================

    semantic_scores = (
        calculate_semantic_scores(
            user_ingredients,
            candidate_indices
        )
    )


    # =====================================================
    # STEP 4
    #
    # COOKING PROCESS SIMILARITY
    # =====================================================

    process_scores = (
        calculate_process_scores(
            user_ingredients,
            candidate_indices
        )
    )


    # =====================================================
    # STEP 5
    #
    # INGREDIENT IMPORTANCE
    # =====================================================

    importance_scores = np.asarray(
        [
            calculate_query_ingredient_importance(
                full_recipes.iloc[
                    int(index)
                ],
                user_ingredients
            )
            for index
            in candidate_indices
        ],
        dtype=float
    )


    # =====================================================
    # STEP 6
    #
    # FEASIBILITY
    # =====================================================

    feasibility_scores = np.asarray(
        [
            calculate_feasibility(
                full_recipes.iloc[
                    int(index)
                ],
                user_ingredients
            )
            for index
            in candidate_indices
        ],
        dtype=float
    )


    # =====================================================
    # STEP 7
    #
    # NORMALIZATION
    # =====================================================

    tfidf_norm = (
        min_max_normalize(
            tfidf_scores
        )
    )


    semantic_norm = (
        min_max_normalize(
            semantic_scores
        )
    )


    importance_norm = (
        min_max_normalize(
            importance_scores
        )
    )


    process_norm = (
        min_max_normalize(
            process_scores
        )
    )


    # Feasibility already has an absolute [0,1] meaning.
    feasibility_norm = np.clip(
        feasibility_scores,
        0.0,
        1.0
    )


    # =====================================================
    # STEP 8
    #
    # FINAL WEIGHTED SCORE
    #
    # TF-IDF                35%
    # Semantic              30%
    # Importance            15%
    # Process               10%
    # Feasibility           10%
    # =====================================================

    combined_scores = (
        0.35 * tfidf_norm
        + 0.30 * semantic_norm
        + 0.15 * importance_norm
        + 0.10 * process_norm
        + 0.10 * feasibility_norm
    )


    # =====================================================
    # STEP 9
    #
    # FINAL RANKING
    # =====================================================

    ranked_positions = (
        np.argsort(
            combined_scores
        )[::-1]
    )


    final_results = []


    for position in (
        ranked_positions[
            :top_n
        ]
    ):

        position = int(
            position
        )


        recipe_id = int(
            candidate_indices[
                position
            ]
        )


        recipe = (
            full_recipes.iloc[
                recipe_id
            ]
        )


        analysis = (
            _build_recipe_detail(
                recipe,
                recipe_id=recipe_id,
                user_ingredients=user_ingredients
            )
        )


        analysis[
            "tfidf_similarity"
        ] = round(
            float(
                tfidf_scores[
                    position
                ]
            ),
            4
        )


        analysis[
            "semantic_similarity"
        ] = round(
            float(
                semantic_scores[
                    position
                ]
            ),
            4
        )


        analysis[
            "importance_score"
        ] = round(
            float(
                importance_norm[
                    position
                ]
            ),
            4
        )


        analysis[
            "process_score"
        ] = round(
            float(
                process_norm[
                    position
                ]
            ),
            4
        )


        analysis[
            "feasibility_score"
        ] = round(
            float(
                feasibility_scores[
                    position
                ]
            ),
            4
        )


        analysis[
            "combined_similarity"
        ] = round(
            float(
                combined_scores[
                    position
                ]
            ),
            4
        )


        final_results.append(
            python_value(
                analysis
            )
        )


    return final_results


# =========================================================
# SINGLE RECIPE LOOKUP
# =========================================================

def get_recipe_by_id(
    recipe_id
):

    try:

        recipe_id = int(
            recipe_id
        )

    except (
        TypeError,
        ValueError
    ):

        return None


    if (
        recipe_id < 0
        or recipe_id >= len(
            full_recipes
        )
    ):

        return None


    recipe = (
        full_recipes.iloc[
            recipe_id
        ]
    )


    result = (
        _build_recipe_detail(
            recipe,
            recipe_id=recipe_id,
            user_ingredients=[]
        )
    )


    return python_value(
        result
    )


# =========================================================
# COMPLETE RECIPE LIBRARY
# =========================================================

def get_all_recipes():

    results = []


    for index in range(
        len(full_recipes)
    ):

        recipe = (
            full_recipes.iloc[
                index
            ]
        )


        ingredients = (
            get_recipe_ingredient_list(
                recipe
            )
        )


        time_value = recipe.get(
            "TotalTimeInMins",
            None
        )


        try:

            if pd.isna(
                time_value
            ):

                time_value = None

        except (
            TypeError,
            ValueError
        ):

            pass


        if time_value is not None:

            try:

                time_value = int(
                    time_value
                )

            except (
                TypeError,
                ValueError
            ):

                pass


        result = {

            "id":
                int(index),

            "recipe_name":
                str(
                    recipe.get(
                        "TranslatedRecipeName",
                        "Untitled Recipe"
                    )
                ),

            "cuisine":
                str(
                    recipe.get(
                        "Cuisine",
                        "Cuisine not specified"
                    )
                ),

            "time":
                time_value,

            "ingredients":
                ingredients,

            "ingredient_count":
                len(ingredients),
        }


        results.append(
            python_value(
                result
            )
        )


    return results


# =========================================================
# RECIPE EVOLUTION / COUNTERFACTUAL ANALYSIS
# =========================================================

def analyze_recipe_evolution(
    user_ingredients
):

    user_ingredients = (
        prepare_user_ingredients(
            user_ingredients
        )
    )


    if not user_ingredients:

        return {

            "current_feasible_count":
                0,

            "one_ingredient_away":
                0,

            "two_ingredients_away":
                0,

            "most_useful_additions":
                [],

            "top_combinations":
                [],

            "evolution_records":
                [],
        }


    user_canonical = {
        canonicalize_ingredient_phrase(
            ingredient
        )
        for ingredient
        in user_ingredients
    }


    current_count = 0
    one_away_count = 0
    two_away_count = 0


    addition_counts = {}
    pair_counts = {}


    evolution_records = []


    for index in range(
        len(full_recipes)
    ):

        recipe = (
            full_recipes.iloc[
                index
            ]
        )


        recipe_ingredients = (
            get_recipe_ingredient_list(
                recipe
            )
        )


        # -------------------------------------------------
        # IMPORTANT:
        #
        # Missing ingredients are calculated using the
        # SAME canonical whole-phrase matching used by
        # recommendation.
        #
        # Therefore:
        #
        # eggs == egg
        #
        # but:
        #
        # rice != rice flour
        # -------------------------------------------------

        missing = []


        for ingredient in (
            recipe_ingredients
        ):

            canonical = (
                canonicalize_ingredient_phrase(
                    ingredient
                )
            )


            if canonical not in (
                user_canonical
            ):

                if ingredient not in missing:

                    missing.append(
                        ingredient
                    )


        distance = len(
            missing
        )


        # -------------------------------------------------
        # CURRENTLY COMPLETE
        # -------------------------------------------------

        if distance == 0:

            current_count += 1


            evolution_records.append(
                {
                    "id":
                        int(index),

                    "recipe_name":
                        str(
                            recipe.get(
                                "TranslatedRecipeName",
                                "Untitled Recipe"
                            )
                        ),

                    "missing_ingredients":
                        [],

                    "distance":
                        0,
                }
            )


        # -------------------------------------------------
        # ONE INGREDIENT AWAY
        # -------------------------------------------------

        elif distance == 1:

            one_away_count += 1


            ingredient = missing[0]


            addition_counts[
                ingredient
            ] = (
                addition_counts.get(
                    ingredient,
                    0
                )
                + 1
            )


            evolution_records.append(
                {
                    "id":
                        int(index),

                    "recipe_name":
                        str(
                            recipe.get(
                                "TranslatedRecipeName",
                                "Untitled Recipe"
                            )
                        ),

                    "missing_ingredients":
                        missing,

                    "distance":
                        1,
                }
            )


        # -------------------------------------------------
        # TWO INGREDIENTS AWAY
        # -------------------------------------------------

        elif distance == 2:

            two_away_count += 1


            pair = tuple(
                sorted(
                    missing
                )
            )


            pair_counts[
                pair
            ] = (
                pair_counts.get(
                    pair,
                    0
                )
                + 1
            )


    # =====================================================
    # MOST USEFUL SINGLE ADDITIONS
    # =====================================================

    most_useful_additions = []


    for ingredient, count in sorted(
        addition_counts.items(),
        key=lambda item: (
            -item[1],
            item[0]
        )
    )[:10]:

        most_useful_additions.append(
            {
                "ingredient":
                    ingredient,

                "recipes_unlocked":
                    int(count),
            }
        )


    # =====================================================
    # TOP TWO-INGREDIENT COMBINATIONS
    # =====================================================

    top_combinations = []


    for pair, count in sorted(
        pair_counts.items(),
        key=lambda item: (
            -item[1],
            item[0]
        )
    )[:10]:

        top_combinations.append(
            {
                "ingredients":
                    list(pair),

                "recipes_unlocked":
                    int(count),
            }
        )


    return python_value(
        {
            "current_feasible_count":
                int(
                    current_count
                ),

            "one_ingredient_away":
                int(
                    one_away_count
                ),

            "two_ingredients_away":
                int(
                    two_away_count
                ),

            "most_useful_additions":
                most_useful_additions,

            "top_combinations":
                top_combinations,

            "evolution_records":
                evolution_records[
                    :100
                ],
        }
    )


# =========================================================
# BACKWARD-COMPATIBLE ALIAS
# =========================================================

analyze_evolution = (
    analyze_recipe_evolution
)


# =========================================================
# LOCAL TEST
# =========================================================

if __name__ == "__main__":

    print(
        "\nTesting Recipe Recommendation System"
    )

    print(
        "=" * 70
    )


    test_ingredients = [
        "rice",
        "egg"
    ]


    print(
        "\nAvailable ingredients:",
        ", ".join(
            test_ingredients
        )
    )


    recommendations = (
        recommend_recipes(
            test_ingredients,
            top_n=5
        )
    )


    print(
        "\nRecommended Recipes:"
    )

    print(
        "-" * 70
    )


    if not recommendations:

        print(
            "No recipes found matching "
            "all requested ingredients."
        )

    else:

        for number, recipe in enumerate(
            recommendations,
            start=1
        ):

            print(
                f"\n{number}. "
                f"{recipe['recipe_name']}"
            )

            print(
                f"ID: "
                f"{recipe['id']}"
            )

            print(
                f"Cuisine: "
                f"{recipe['cuisine']}"
            )

            print(
                f"Time: "
                f"{recipe['time']} mins"
            )

            print(
                f"Matched ingredients: "
                f"{recipe['matched_ingredients']}"
            )

            print(
                f"Missing ingredients: "
                f"{recipe['missing_ingredients']}"
            )

            print(
                f"TF-IDF similarity: "
                f"{recipe['tfidf_similarity']}"
            )

            print(
                f"Semantic similarity: "
                f"{recipe['semantic_similarity']}"
            )

            print(
                f"Ingredient importance: "
                f"{recipe['importance_score']}"
            )

            print(
                f"Process similarity: "
                f"{recipe['process_score']}"
            )

            print(
                f"Feasibility: "
                f"{recipe['feasibility_score']}"
            )

            print(
                f"Combined similarity: "
                f"{recipe['combined_similarity']}"
            )

            print(
                f"Ingredients: "
                f"{recipe['ingredients']}"
            )