import os
import re
import ast
import pickle
from collections import Counter, defaultdict
from difflib import SequenceMatcher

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

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_recipes.csv"
)

VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "tfidf_vectorizer.pkl"
)

SEMANTIC_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "semantic_model_name.txt"
)


# =========================================================
# CONFIGURATION
# =========================================================

TOP_RANKING_POOL = 180

SUBSTITUTION_THRESHOLD = 0.60
SUBSTITUTION_SEMANTIC_THRESHOLD = 0.38

DIRECT_MATCH_WEIGHT = 1.0

RANKING_WEIGHTS = {
    "tfidf": 0.30,
    "semantic": 0.25,
    "importance": 0.15,
    "process": 0.10,
    "feasibility": 0.10,
    "substitution": 0.10,
}


# =========================================================
# LOAD DATA / MODELS
# =========================================================

print("Loading recommendation system...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Processed dataset not found:\n{DATA_PATH}"
    )

if not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError(
        f"TF-IDF vectorizer not found:\n{VECTORIZER_PATH}"
    )

if not os.path.exists(SEMANTIC_MODEL_PATH):
    raise FileNotFoundError(
        f"Semantic model configuration not found:\n"
        f"{SEMANTIC_MODEL_PATH}"
    )


recipes = pd.read_csv(DATA_PATH)

with open(
    VECTORIZER_PATH,
    "rb"
) as file:
    vectorizer = pickle.load(file)


with open(
    SEMANTIC_MODEL_PATH,
    "r",
    encoding="utf-8"
) as file:
    semantic_model_name = file.read().strip()


semantic_model = SentenceTransformer(
    semantic_model_name
)


print(
    f"Loaded {len(recipes)} recipes from complete dataset."
)

print(
    f"Semantic model: {semantic_model_name}"
)


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def clean_ingredient(value):
    """
    Conservative ingredient normalization.

    Important:
    - Keeps multi-word ingredient phrases.
    - Does NOT reduce phrases to arbitrary tokens.
    - Does NOT use an ingredient-specific synonym dictionary.
    """

    if value is None:
        return ""

    value = str(value).lower().strip()

    value = re.sub(
        r"\([^)]*\)",
        " ",
        value
    )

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


def normalize_word(word):
    """
    Generic morphological normalization.

    This handles common singular/plural variations without
    hard-coding ingredient-specific pairs.
    """

    word = word.strip()

    if len(word) <= 3:
        return word

    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"

    if word.endswith("ves") and len(word) > 4:
        return word[:-3] + "f"

    if word.endswith("es") and len(word) > 4:
        return word[:-2]

    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def canonical_ingredient(value):
    """
    Converts an ingredient phrase into a conservative canonical form.
    """

    cleaned = clean_ingredient(value)

    if not cleaned:
        return ""

    words = [
        normalize_word(word)
        for word in cleaned.split()
    ]

    return " ".join(words)


def ingredient_head(value):
    """
    Extracts the main lexical head.

    Examples:

        rice -> rice
        basmati rice -> rice
        wheat brown bread -> bread
        cheddar cheese -> cheese
        rice flour -> flour

    This is algorithmic rather than an ingredient-specific dictionary.
    """

    canonical = canonical_ingredient(value)

    if not canonical:
        return ""

    return canonical.split()[-1]


def prepare_user_ingredients(user_ingredients):
    """
    Accepts:
        ["onion", "rice"]

    or:
        "onion, rice"
    """

    if isinstance(user_ingredients, str):
        user_ingredients = user_ingredients.split(",")

    cleaned = []

    for ingredient in user_ingredients or []:

        ingredient = clean_ingredient(
            ingredient
        )

        if not ingredient:
            continue

        canonical = canonical_ingredient(
            ingredient
        )

        if canonical and canonical not in cleaned:
            cleaned.append(canonical)

    return cleaned


# =========================================================
# RECIPE INGREDIENT PARSING
# =========================================================

def parse_ingredient_value(value):
    """
    Handles:
    - Python-list strings
    - comma-separated strings
    - actual lists
    """

    if value is None:
        return []

    if isinstance(value, list):
        raw_items = value

    elif isinstance(value, tuple):
        raw_items = list(value)

    else:

        if pd.isna(value):
            return []

        text = str(value).strip()

        if not text:
            return []

        raw_items = None

        if (
            text.startswith("[")
            and text.endswith("]")
        ):
            try:
                parsed = ast.literal_eval(text)

                if isinstance(parsed, (list, tuple)):
                    raw_items = list(parsed)

            except Exception:
                raw_items = None

        if raw_items is None:
            raw_items = text.split(",")

    result = []

    for item in raw_items:

        cleaned = clean_ingredient(item)

        if cleaned:
            result.append(cleaned)

    return result


def get_recipe_ingredient_list(recipe):
    """
    Retrieves the best available ingredient representation.
    """

    if "IngredientList" in recipe.index:
        ingredients = parse_ingredient_value(
            recipe["IngredientList"]
        )

        if ingredients:
            return ingredients

    if "ProcessedIngredients" in recipe.index:

        ingredients = parse_ingredient_value(
            recipe["ProcessedIngredients"]
        )

        if ingredients:
            return ingredients

    if "Cleaned-Ingredients" in recipe.index:

        ingredients = parse_ingredient_value(
            recipe["Cleaned-Ingredients"]
        )

        if ingredients:
            return ingredients

    if "TranslatedIngredients" in recipe.index:

        return parse_ingredient_value(
            recipe["TranslatedIngredients"]
        )

    return []


# =========================================================
# PREPARE COMPLETE DATASET
# =========================================================

print("Preparing ingredient index...")

recipe_ingredient_lists = []

for _, recipe in recipes.iterrows():

    recipe_ingredient_lists.append(
        get_recipe_ingredient_list(recipe)
    )


recipes["_runtime_ingredients"] = (
    recipe_ingredient_lists
)


# =========================================================
# DATASET INGREDIENT VOCABULARY
# =========================================================

ingredient_frequency = Counter()

ingredient_recipe_frequency = Counter()

ingredient_recipes = defaultdict(set)

for recipe_index, ingredients in enumerate(
    recipe_ingredient_lists
):

    unique_recipe_ingredients = set()

    for ingredient in ingredients:

        canonical = canonical_ingredient(
            ingredient
        )

        if not canonical:
            continue

        ingredient_frequency[
            canonical
        ] += 1

        unique_recipe_ingredients.add(
            canonical
        )

        ingredient_recipes[
            canonical
        ].add(recipe_index)

    for ingredient in unique_recipe_ingredients:

        ingredient_recipe_frequency[
            ingredient
        ] += 1


# =========================================================
# INGREDIENT CONTEXT PROFILES
# =========================================================

print("Building ingredient context profiles...")

ingredient_context = defaultdict(Counter)

for ingredients in recipe_ingredient_lists:

    canonical_ingredients = list(
        dict.fromkeys(
            canonical_ingredient(item)
            for item in ingredients
            if canonical_ingredient(item)
        )
    )

    for ingredient in canonical_ingredients:

        for other in canonical_ingredients:

            if ingredient == other:
                continue

            ingredient_context[
                ingredient
            ][other] += 1


# =========================================================
# UNIQUE INGREDIENT VOCABULARY
# =========================================================

unique_ingredients = sorted(
    ingredient_frequency.keys()
)

ingredient_to_index = {
    ingredient: index
    for index, ingredient
    in enumerate(unique_ingredients)
}


# =========================================================
# INGREDIENT EMBEDDING CACHE
# =========================================================

print(
    f"Ingredient vocabulary: "
    f"{len(unique_ingredients)} unique phrases."
)

print(
    "Encoding ingredient vocabulary for "
    "contextual substitution..."
)

ingredient_embeddings = semantic_model.encode(
    unique_ingredients,
    batch_size=128,
    show_progress_bar=False,
    convert_to_numpy=True,
    normalize_embeddings=True
)

ingredient_embeddings = np.asarray(
    ingredient_embeddings,
    dtype=np.float32
)


# =========================================================
# UTILITY FUNCTIONS
# =========================================================

def min_max_normalize(values):
    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) == 0:
        return values

    minimum = np.min(values)
    maximum = np.max(values)

    if maximum - minimum < 1e-12:
        return np.ones_like(values)

    return (
        values - minimum
    ) / (
        maximum - minimum
    )


def safe_float(value, default=0.0):

    try:
        value = float(value)

        if np.isnan(value):
            return default

        return value

    except Exception:
        return default


def sequence_similarity(
    first,
    second
):
    return SequenceMatcher(
        None,
        canonical_ingredient(first),
        canonical_ingredient(second)
    ).ratio()


def counter_cosine_similarity(
    first,
    second
):
    """
    Cosine similarity between two sparse
    ingredient-context counters.
    """

    if not first or not second:
        return 0.0

    shared = set(first).intersection(
        second
    )

    if not shared:
        return 0.0

    dot = sum(
        first[item] * second[item]
        for item in shared
    )

    norm_first = np.sqrt(
        sum(
            value * value
            for value in first.values()
        )
    )

    norm_second = np.sqrt(
        sum(
            value * value
            for value in second.values()
        )
    )

    if (
        norm_first <= 0
        or norm_second <= 0
    ):
        return 0.0

    return float(
        dot / (
            norm_first
            * norm_second
        )
    )


# =========================================================
# DIRECT MATCH
# =========================================================

def direct_ingredient_match(
    recipe_ingredient,
    user_ingredient
):
    """
    Exact canonical phrase match.

    rice != rice flour
    rice != rice noodles
    rice == rice
    egg == eggs
    """

    return (
        canonical_ingredient(
            recipe_ingredient
        )
        ==
        canonical_ingredient(
            user_ingredient
        )
    )


# =========================================================
# SUBSTITUTION SCORING
# =========================================================

def calculate_substitution_score(
    user_ingredient,
    candidate_ingredient
):
    """
    Algorithmic contextual substitution score.

    Components:

    50% semantic similarity
    20% lexical similarity
    20% dataset-context similarity
    10% head compatibility

    This allows:

        rice -> basmati rice
        bread -> wheat brown bread
        cheese -> cheddar cheese

    while rejecting unrelated phrase extensions such as:

        rice -> rice flour
        rice -> rice noodles
    """

    user = canonical_ingredient(
        user_ingredient
    )

    candidate = canonical_ingredient(
        candidate_ingredient
    )

    if not user or not candidate:
        return {
            "score": 0.0,
            "semantic": 0.0,
            "lexical": 0.0,
            "context": 0.0,
            "head_compatible": False,
        }

    if user == candidate:

        return {
            "score": 1.0,
            "semantic": 1.0,
            "lexical": 1.0,
            "context": 1.0,
            "head_compatible": True,
        }

    user_index = ingredient_to_index.get(
        user
    )

    candidate_index = ingredient_to_index.get(
        candidate
    )

    semantic_score = 0.0

    if (
        user_index is not None
        and candidate_index is not None
    ):

        semantic_score = float(
            np.dot(
                ingredient_embeddings[user_index],
                ingredient_embeddings[candidate_index]
            )
        )

        semantic_score = float(
            np.clip(
                semantic_score,
                0.0,
                1.0
            )
        )

    lexical_score = sequence_similarity(
        user,
        candidate
    )

    context_score = counter_cosine_similarity(
        ingredient_context.get(user),
        ingredient_context.get(candidate)
    )

    head_compatible = (
        ingredient_head(user)
        ==
        ingredient_head(candidate)
    )

    head_score = (
        1.0
        if head_compatible
        else 0.0
    )

    score = (
        0.50 * semantic_score
        + 0.20 * lexical_score
        + 0.20 * context_score
        + 0.10 * head_score
    )

    return {
        "score": float(
            np.clip(
                score,
                0.0,
                1.0
            )
        ),
        "semantic": semantic_score,
        "lexical": lexical_score,
        "context": context_score,
        "head_compatible": head_compatible,
    }


# =========================================================
# BUILD SUBSTITUTION CANDIDATES
# =========================================================

def build_substitution_candidates(
    user_ingredients
):
    """
    Builds a substitution map only once per query.

    The algorithm first gives preference to ingredients
    sharing the same lexical head, then permits semantic
    alternatives when sufficiently strong.
    """

    substitution_map = {}

    for user_ingredient in user_ingredients:

        user = canonical_ingredient(
            user_ingredient
        )

        if not user:
            continue

        candidates = []

        user_index = ingredient_to_index.get(
            user
        )

        if user_index is None:
            continue

        user_embedding = (
            ingredient_embeddings[
                user_index
            ]
        )

        # -------------------------------------------------
        # Candidate preselection using semantic similarity
        # -------------------------------------------------

        semantic_scores = (
            ingredient_embeddings
            @ user_embedding
        )

        top_count = min(
            80,
            len(unique_ingredients)
        )

        if top_count <= 0:
            continue

        top_indices = np.argpartition(
            -semantic_scores,
            top_count - 1
        )[:top_count]

        for candidate_index in top_indices:

            candidate = unique_ingredients[
                candidate_index
            ]

            if candidate == user:
                continue

            score_data = (
                calculate_substitution_score(
                    user,
                    candidate
                )
            )

            score = score_data[
                "score"
            ]

            semantic = score_data[
                "semantic"
            ]

            head_compatible = score_data[
                "head_compatible"
            ]

            if (
                score >= SUBSTITUTION_THRESHOLD
                and semantic >= SUBSTITUTION_SEMANTIC_THRESHOLD
            ):

                candidates.append(
                    {
                        "ingredient": candidate,
                        "score": score,
                        "semantic": semantic,
                        "lexical": score_data["lexical"],
                        "context": score_data["context"],
                        "head_compatible": head_compatible,
                    }
                )

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        substitution_map[user] = (
            candidates[:12]
        )

    return substitution_map


# =========================================================
# RECIPE FIT ANALYSIS
# =========================================================

def analyze_recipe_fit(
    recipe_ingredients,
    user_ingredients,
    substitution_map
):
    """
    Determines how the user's ingredients map onto
    the recipe.

    Direct matches are always preferred.

    Substitutions are only used when no direct match
    exists for that requested ingredient.
    """

    canonical_recipe = [
        canonical_ingredient(item)
        for item in recipe_ingredients
        if canonical_ingredient(item)
    ]

    matched = []
    substitutions = []
    unresolved = []

    used_recipe_indices = set()

    for user_ingredient in user_ingredients:

        user = canonical_ingredient(
            user_ingredient
        )

        # -------------------------------------------------
        # Direct match first
        # -------------------------------------------------

        direct_index = None

        for index, recipe_ingredient in enumerate(
            canonical_recipe
        ):

            if index in used_recipe_indices:
                continue

            if (
                recipe_ingredient
                == user
            ):
                direct_index = index
                break

        if direct_index is not None:

            used_recipe_indices.add(
                direct_index
            )

            matched.append(
                {
                    "requested": user,
                    "recipe_ingredient":
                        canonical_recipe[
                            direct_index
                        ],
                    "type": "exact",
                    "score": 1.0,
                }
            )

            continue

        # -------------------------------------------------
        # Contextual substitution
        # -------------------------------------------------

        best_substitution = None

        possible_substitutions = (
            substitution_map.get(
                user,
                []
            )
        )

        candidate_lookup = {
            item["ingredient"]: item
            for item in possible_substitutions
        }

        for index, recipe_ingredient in enumerate(
            canonical_recipe
        ):

            if index in used_recipe_indices:
                continue

            candidate = candidate_lookup.get(
                recipe_ingredient
            )

            if candidate is None:
                continue

            if (
                best_substitution is None
                or candidate["score"]
                > best_substitution["score"]
            ):

                best_substitution = {
                    **candidate,
                    "recipe_index": index,
                    "recipe_ingredient":
                        recipe_ingredient,
                }

        if best_substitution is not None:

            used_recipe_indices.add(
                best_substitution[
                    "recipe_index"
                ]
            )

            substitutions.append(
                {
                    "requested": user,
                    "recipe_ingredient":
                        best_substitution[
                            "recipe_ingredient"
                        ],
                    "score":
                        round(
                            best_substitution[
                                "score"
                            ],
                            4
                        ),
                    "semantic":
                        round(
                            best_substitution[
                                "semantic"
                            ],
                            4
                        ),
                    "context":
                        round(
                            best_substitution[
                                "context"
                            ],
                            4
                        ),
                    "lexical":
                        round(
                            best_substitution[
                                "lexical"
                            ],
                            4
                        ),
                    "type": "contextual_substitution",
                }
            )

            continue

        unresolved.append(
            user
        )

    total_requested = len(
        user_ingredients
    )

    represented = (
        len(matched)
        + len(substitutions)
    )

    coverage = (
        represented
        / total_requested
        if total_requested
        else 0.0
    )

    substitution_scores = [
        item["score"]
        for item in substitutions
    ]

    substitution_score = (
        float(
            np.mean(
                substitution_scores
            )
        )
        if substitution_scores
        else 0.0
    )

    return {
        "matched": matched,
        "substitutions": substitutions,
        "unresolved": unresolved,
        "coverage": float(
            coverage
        ),
        "substitution_score": (
            substitution_score
        ),
    }


# =========================================================
# INGREDIENT IMPORTANCE
# =========================================================

def parse_importance_signal(recipe):
    value = recipe.get(
        "IngredientImportanceSignal",
        ""
    )

    if pd.isna(value):
        return {}

    value = str(value).strip()

    if not value:
        return {}

    result = {}

    for item in value.split(","):

        item = item.strip()

        if ":" not in item:
            continue

        ingredient, score = item.rsplit(
            ":",
            1
        )

        ingredient = canonical_ingredient(
            ingredient
        )

        try:
            score = float(score)
        except Exception:
            continue

        if ingredient:
            result[ingredient] = score

    return result


def calculate_importance_score(
    recipe,
    fit
):
    recipe_ingredients = [
        canonical_ingredient(item)
        for item in get_recipe_ingredient_list(
            recipe
        )
    ]

    recipe_ingredients = [
        item
        for item in recipe_ingredients
        if item
    ]

    if not recipe_ingredients:
        return 0.0

    importance = parse_importance_signal(
        recipe
    )

    values = []

    for match in fit["matched"]:

        value = importance.get(
            match["recipe_ingredient"],
            0.0
        )

        if value > 0:
            values.append(value)

    for substitution in fit[
        "substitutions"
    ]:

        value = importance.get(
            substitution["recipe_ingredient"],
            0.0
        )

        if value > 0:
            values.append(
                value
                * substitution["score"]
            )

    if not values:
        return 0.0

    total_dataset_importance = sum(
        max(
            safe_float(
                importance.get(
                    ingredient,
                    0.0
                )
            ),
            0.0
        )
        for ingredient
        in recipe_ingredients
    )

    if total_dataset_importance <= 0:
        return float(
            np.mean(values)
        )

    return float(
        np.clip(
            sum(values)
            / total_dataset_importance,
            0.0,
            1.0
        )
    )


# =========================================================
# FEASIBILITY
# =========================================================

def calculate_feasibility(
    recipe,
    fit
):
    recipe_ingredients = [
        canonical_ingredient(item)
        for item in get_recipe_ingredient_list(
            recipe
        )
    ]

    recipe_ingredients = [
        item
        for item in recipe_ingredients
        if item
    ]

    if not recipe_ingredients:
        return 0.0

    represented_recipe_ingredients = set()

    for match in fit["matched"]:
        represented_recipe_ingredients.add(
            match["recipe_ingredient"]
        )

    for substitution in fit[
        "substitutions"
    ]:
        represented_recipe_ingredients.add(
            substitution[
                "recipe_ingredient"
            ]
        )

    represented_count = len(
        represented_recipe_ingredients
    )

    recipe_coverage = (
        represented_count
        / len(recipe_ingredients)
    )

    requested_coverage = fit[
        "coverage"
    ]

    substitution_penalty = (
        fit["substitution_score"]
        * (
            len(
                fit["substitutions"]
            )
            / max(
                len(
                    fit["matched"]
                )
                + len(
                    fit["substitutions"]
                ),
                1
            )
        )
    )

    feasibility = (
        0.55 * recipe_coverage
        + 0.35 * requested_coverage
        + 0.10 * (
            1.0
            - substitution_penalty
        )
    )

    return float(
        np.clip(
            feasibility,
            0.0,
            1.0
        )
    )


# =========================================================
# SEMANTIC RECIPE SIMILARITY
# =========================================================

def calculate_recipe_semantic_scores(
    user_ingredients,
    recipe_texts
):
    user_text = ", ".join(
        user_ingredients
    )

    user_embedding = semantic_model.encode(
        [user_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    recipe_embeddings = semantic_model.encode(
        recipe_texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.dot(
        recipe_embeddings,
        user_embedding
    )


# =========================================================
# PROCESS SIMILARITY
# =========================================================

def calculate_process_scores(
    user_ingredients,
    instruction_texts
):
    user_text = ", ".join(
        user_ingredients
    )

    user_embedding = semantic_model.encode(
        [user_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    safe_instructions = [
        text if text else "cooking recipe"
        for text in instruction_texts
    ]

    process_embeddings = semantic_model.encode(
        safe_instructions,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.dot(
        process_embeddings,
        user_embedding
    )


# =========================================================
# ROLE ESTIMATION
# =========================================================

def build_ingredient_intelligence(
    recipe,
    fit,
    user_ingredients
):
    recipe_ingredients = [
        canonical_ingredient(item)
        for item in get_recipe_ingredient_list(
            recipe
        )
    ]

    recipe_ingredients = [
        item
        for item in recipe_ingredients
        if item
    ]

    importance = parse_importance_signal(
        recipe
    )

    raw_scores = []

    for ingredient in recipe_ingredients:

        score = safe_float(
            importance.get(
                ingredient,
                0.0
            )
        )

        if score <= 0:

            frequency = (
                ingredient_recipe_frequency.get(
                    ingredient,
                    1
                )
            )

            score = 1.0 / max(
                frequency,
                1
            )

        raw_scores.append(
            score
        )

    if raw_scores:

        percentile_values = np.argsort(
            np.argsort(
                raw_scores
            )
        ) / max(
            len(raw_scores) - 1,
            1
        )

    else:
        percentile_values = []

    available_recipe_ingredients = set()

    for match in fit["matched"]:
        available_recipe_ingredients.add(
            match["recipe_ingredient"]
        )

    for substitution in fit[
        "substitutions"
    ]:
        available_recipe_ingredients.add(
            substitution[
                "recipe_ingredient"
            ]
        )

    result = []

    for index, ingredient in enumerate(
        recipe_ingredients
    ):

        percentile = (
            float(
                percentile_values[index]
            )
            if len(percentile_values)
            else 0.5
        )

        if percentile >= 0.80:
            role = "Core"
        elif percentile >= 0.60:
            role = "Major"
        elif percentile >= 0.35:
            role = "Supporting"
        elif percentile >= 0.15:
            role = "Seasoning"
        else:
            role = "Minor"

        result.append(
            {
                "ingredient": ingredient,
                "role": role,
                "available":
                    ingredient
                    in available_recipe_ingredients,
                "dataset_frequency":
                    int(
                        ingredient_recipe_frequency.get(
                            ingredient,
                            0
                        )
                    ),
            }
        )

    return result


# =========================================================
# EXPLANATION GENERATION
# =========================================================

def build_explanation(
    fit,
    semantic_score,
    process_score,
    feasibility_score,
    recipe
):
    exact_count = len(
        fit["matched"]
    )

    substitution_count = len(
        fit["substitutions"]
    )

    requested_count = (
        exact_count
        + substitution_count
        + len(
            fit["unresolved"]
        )
    )

    if requested_count == 0:
        return "No ingredient evidence was available."

    parts = []

    if exact_count:

        parts.append(
            f"{exact_count} requested "
            f"ingredient"
            f"{'s' if exact_count != 1 else ''} "
            f"matched directly"
        )

    if substitution_count:

        substitution_text = []

        for item in fit[
            "substitutions"
        ][:2]:

            substitution_text.append(
                f"{item['requested']} → "
                f"{item['recipe_ingredient']}"
            )

        parts.append(
            "contextual substitution used: "
            + ", ".join(
                substitution_text
            )
        )

    if semantic_score >= 0.65:

        parts.append(
            "the ingredient profile has "
            "strong semantic alignment"
        )

    elif semantic_score >= 0.45:

        parts.append(
            "the ingredient profile has "
            "meaningful semantic alignment"
        )

    if process_score >= 0.55:

        parts.append(
            "its cooking instructions are "
            "compatible with the ingredient query"
        )

    if feasibility_score >= 0.45:

        parts.append(
            "the available ingredients cover "
            "a substantial portion of the recipe"
        )

    if not parts:

        parts.append(
            "the recipe was retained because "
            "the requested ingredients were "
            "represented in its ingredient profile"
        )

    explanation = (
        "; ".join(parts)
        + "."
    )

    return explanation


def build_counterfactual_analysis(
    fit
):
    """
    Describes the minimal substitutions that
    enabled a recipe to satisfy the query.
    """

    if not fit["substitutions"]:
        return (
            "No substitution was required. "
            "All requested ingredients were represented "
            "by direct ingredient matches."
        )

    mappings = []

    for item in fit[
        "substitutions"
    ]:

        mappings.append(
            f"{item['requested']} "
            f"can be represented by "
            f"{item['recipe_ingredient']}"
        )

    return (
        "Contextual substitution reduced the "
        "ingredient vocabulary mismatch: "
        + "; ".join(
            mappings
        )
        + "."
    )


# =========================================================
# RECOMMEND RECIPES
# =========================================================

def recommend_recipes(
    user_ingredients,
    top_n=5
):
    """
    Main recommendation pipeline.

    Pipeline:

        User ingredients
              ↓
        Normalization
              ↓
        Exact matching
              ↓
        Contextual substitution
              ↓
        Full 5,938-recipe eligibility
              ↓
        TF-IDF candidate ranking
              ↓
        Semantic ranking
              ↓
        Process compatibility
              ↓
        Ingredient importance
              ↓
        Feasibility
              ↓
        Final weighted ranking
              ↓
        Explanation
    """

    user_ingredients = (
        prepare_user_ingredients(
            user_ingredients
        )
    )

    if not user_ingredients:
        return []

    print(
        "\nRecommendation query:",
        ", ".join(user_ingredients)
    )

    # -----------------------------------------------------
    # STEP 1
    # Build substitution candidates
    # -----------------------------------------------------

    substitution_map = (
        build_substitution_candidates(
            user_ingredients
        )
    )

    # -----------------------------------------------------
    # STEP 2
    # Full-dataset eligibility
    # -----------------------------------------------------

    eligible_records = []

    for index, recipe in recipes.iterrows():

        recipe_ingredients = (
            recipe["_runtime_ingredients"]
        )

        if not recipe_ingredients:
            continue

        fit = analyze_recipe_fit(
            recipe_ingredients,
            user_ingredients,
            substitution_map
        )

        if fit["coverage"] < 1.0:
            continue

        eligible_records.append(
            {
                "index": index,
                "recipe": recipe,
                "fit": fit,
            }
        )

    print(
        "Eligible recipes:",
        len(eligible_records)
    )

    if not eligible_records:
        return []

    # -----------------------------------------------------
    # STEP 3
    # TF-IDF over complete dataset
    # -----------------------------------------------------

    user_text = ", ".join(
        user_ingredients
    )

    user_vector = vectorizer.transform(
        [user_text]
    )

    recipe_texts = [
        ", ".join(
            record["recipe"][
                "_runtime_ingredients"
            ]
        )
        for record in eligible_records
    ]

    recipe_vectors = vectorizer.transform(
        recipe_texts
    )

    tfidf_scores = cosine_similarity(
        user_vector,
        recipe_vectors
    )[0]

    # -----------------------------------------------------
    # STEP 4
    # Select ranking pool
    # -----------------------------------------------------

    ranking_pool_size = min(
        TOP_RANKING_POOL,
        len(eligible_records)
    )

    pool_positions = np.argsort(
        -tfidf_scores
    )[:ranking_pool_size]

    pool_records = [
        eligible_records[position]
        for position in pool_positions
    ]

    pool_tfidf = [
        float(
            tfidf_scores[position]
        )
        for position in pool_positions
    ]

    # -----------------------------------------------------
    # STEP 5
    # Semantic similarity
    # -----------------------------------------------------

    semantic_recipe_texts = [
        ", ".join(
            record["recipe"][
                "_runtime_ingredients"
            ]
        )
        for record in pool_records
    ]

    semantic_scores = (
        calculate_recipe_semantic_scores(
            user_ingredients,
            semantic_recipe_texts
        )
    )

    # -----------------------------------------------------
    # STEP 6
    # Process similarity
    # -----------------------------------------------------

    instruction_texts = []

    for record in pool_records:

        recipe = record["recipe"]

        instructions = recipe.get(
            "ProcessedInstructions",
            recipe.get(
                "TranslatedInstructions",
                ""
            )
        )

        if pd.isna(instructions):
            instructions = ""

        instruction_texts.append(
            str(instructions)
        )

    process_scores = (
        calculate_process_scores(
            user_ingredients,
            instruction_texts
        )
    )

    # -----------------------------------------------------
    # STEP 7
    # Calculate remaining signals
    # -----------------------------------------------------

    raw_importance = []
    raw_feasibility = []
    raw_substitution = []

    detailed_results = []

    for position, record in enumerate(
        pool_records
    ):

        recipe = record["recipe"]
        fit = record["fit"]

        importance_score = (
            calculate_importance_score(
                recipe,
                fit
            )
        )

        feasibility_score = (
            calculate_feasibility(
                recipe,
                fit
            )
        )

        substitution_score = (
            fit[
                "substitution_score"
            ]
        )

        raw_importance.append(
            importance_score
        )

        raw_feasibility.append(
            feasibility_score
        )

        raw_substitution.append(
            substitution_score
        )

        detailed_results.append(
            {
                "record": record,
                "tfidf": float(
                    pool_tfidf[position]
                ),
                "semantic": float(
                    max(
                        0.0,
                        semantic_scores[
                            position
                        ]
                    )
                ),
                "process": float(
                    max(
                        0.0,
                        process_scores[
                            position
                        ]
                    )
                ),
                "importance": float(
                    importance_score
                ),
                "feasibility": float(
                    feasibility_score
                ),
                "substitution": float(
                    substitution_score
                ),
            }
        )

    # -----------------------------------------------------
    # STEP 8
    # Normalize candidate-relative signals
    # -----------------------------------------------------

    normalized_importance = (
        min_max_normalize(
            raw_importance
        )
    )

    normalized_process = (
        min_max_normalize(
            [
                item["process"]
                for item
                in detailed_results
            ]
        )
    )

    # Feasibility and substitution retain
    # absolute meaning.
    normalized_feasibility = np.clip(
        np.asarray(
            raw_feasibility,
            dtype=float
        ),
        0.0,
        1.0
    )

    normalized_substitution = np.clip(
        np.asarray(
            raw_substitution,
            dtype=float
        ),
        0.0,
        1.0
    )

    # -----------------------------------------------------
    # STEP 9
    # Final ranking
    # -----------------------------------------------------

    for position, result in enumerate(
        detailed_results
    ):

        combined_score = (
            RANKING_WEIGHTS["tfidf"]
            * result["tfidf"]

            +

            RANKING_WEIGHTS["semantic"]
            * result["semantic"]

            +

            RANKING_WEIGHTS["importance"]
            * normalized_importance[
                position
            ]

            +

            RANKING_WEIGHTS["process"]
            * normalized_process[
                position
            ]

            +

            RANKING_WEIGHTS["feasibility"]
            * normalized_feasibility[
                position
            ]

            +

            RANKING_WEIGHTS["substitution"]
            * normalized_substitution[
                position
            ]
        )

        result[
            "importance_normalized"
        ] = float(
            normalized_importance[
                position
            ]
        )

        result[
            "process_normalized"
        ] = float(
            normalized_process[
                position
            ]
        )

        result[
            "combined"
        ] = float(
            combined_score
        )

    detailed_results.sort(
        key=lambda item: item["combined"],
        reverse=True
    )

    # -----------------------------------------------------
    # STEP 10
    # Format output
    # -----------------------------------------------------

    final_results = []

    for rank, result in enumerate(
        detailed_results[:top_n],
        start=1
    ):

        record = result[
            "record"
        ]

        recipe = record[
            "recipe"
        ]

        fit = record[
            "fit"
        ]

        recipe_name = recipe.get(
            "TranslatedRecipeName",
            "Untitled Recipe"
        )

        cuisine = recipe.get(
            "Cuisine",
            "Cuisine not specified"
        )

        time = recipe.get(
            "TotalTimeInMins",
            None
        )

        if pd.isna(time):
            time = None

        instructions = recipe.get(
            "TranslatedInstructions",
            recipe.get(
                "ProcessedInstructions",
                ""
            )
        )

        if pd.isna(instructions):
            instructions = ""

        url = recipe.get(
            "URL",
            ""
        )

        if pd.isna(url):
            url = ""

        ingredient_count = recipe.get(
            "Ingredient-count",
            len(
                recipe[
                    "_runtime_ingredients"
                ]
            )
        )

        if pd.isna(ingredient_count):
            ingredient_count = len(
                recipe[
                    "_runtime_ingredients"
                ]
            )

        intelligence = (
            build_ingredient_intelligence(
                recipe,
                fit,
                user_ingredients
            )
        )

        explanation = (
            build_explanation(
                fit,
                result["semantic"],
                result["process"],
                result["feasibility"],
                recipe
            )
        )

        counterfactual = (
            build_counterfactual_analysis(
                fit
            )
        )

        exact_matches = [
            item[
                "requested"
            ]
            for item in fit[
                "matched"
            ]
        ]

        substitution_output = [
            {
                "requested": item[
                    "requested"
                ],
                "recipe_ingredient": item[
                    "recipe_ingredient"
                ],
                "score": item[
                    "score"
                ],
                "semantic": item[
                    "semantic"
                ],
                "context": item[
                    "context"
                ],
                "lexical": item[
                    "lexical"
                ],
                "type": item[
                    "type"
                ],
            }
            for item in fit[
                "substitutions"
            ]
        ]

        final_results.append(
            {
                "id": int(
                    record["index"]
                ),

                "rank": rank,

                "recipe_name": str(
                    recipe_name
                ),

                "cuisine": str(
                    cuisine
                ),

                "time": time,

                "url": str(
                    url
                ),

                "ingredients": (
                    recipe[
                        "_runtime_ingredients"
                    ]
                ),

                "instructions": str(
                    instructions
                ),

                "ingredient_count": int(
                    safe_float(
                        ingredient_count,
                        len(
                            recipe[
                                "_runtime_ingredients"
                            ]
                        )
                    )
                ),

                # -----------------------------------------
                # Recommendation evidence
                # -----------------------------------------

                "coverage": round(
                    fit["coverage"],
                    4
                ),

                "matched_ingredients":
                    exact_matches,

                "missing_ingredients": [],

                "substitutions":
                    substitution_output,

                "substitution_count":
                    len(
                        substitution_output
                    ),

                "exact_match_count":
                    len(
                        exact_matches
                    ),

                "ingredient_fit_type":
                    (
                        "Exact"
                        if not substitution_output
                        else "Exact + Contextual"
                    ),

                # -----------------------------------------
                # ML signals
                # -----------------------------------------

                "tfidf_similarity": round(
                    result["tfidf"],
                    4
                ),

                "semantic_similarity": round(
                    result["semantic"],
                    4
                ),

                "importance_score": round(
                    result[
                        "importance_normalized"
                    ],
                    4
                ),

                "process_score": round(
                    result[
                        "process_normalized"
                    ],
                    4
                ),

                "feasibility_score": round(
                    result["feasibility"],
                    4
                ),

                "substitution_score": round(
                    result["substitution"],
                    4
                ),

                "combined_similarity": round(
                    result["combined"],
                    4
                ),

                # -----------------------------------------
                # Research explanation
                # -----------------------------------------

                "why_this_recipe":
                    explanation,

                "explanation":
                    explanation,

                "counterfactual_analysis":
                    counterfactual,

                "ingredient_intelligence":
                    intelligence,

                "ingredient_roles":
                    {
                        item["ingredient"]:
                            item["role"]
                        for item
                        in intelligence
                    },

                "recommendation_evidence":
                    {
                        "exact_matches":
                            len(
                                exact_matches
                            ),

                        "contextual_substitutions":
                            len(
                                substitution_output
                            ),

                        "semantic_alignment":
                            round(
                                result[
                                    "semantic"
                                ],
                                4
                            ),

                        "process_alignment":
                            round(
                                result[
                                    "process"
                                ],
                                4
                            ),

                        "feasibility":
                            round(
                                result[
                                    "feasibility"
                                ],
                                4
                            ),

                        "final_score":
                            round(
                                result[
                                    "combined"
                                ],
                                4
                            ),
                    },
            }
        )

    return final_results



# =========================================================
# FLASK API COMPATIBILITY / DATA ACCESS
# =========================================================

# app.py uses this name for the complete pandas dataset.
full_recipes = recipes


def canonicalize_phrase(value):
    """Public compatibility alias used by the Flask API."""
    return canonical_ingredient(value)


def _recipe_to_dict(recipe_id, recipe):
    """Convert one dataframe row into the API's recipe shape."""
    ingredients = recipe.get("_runtime_ingredients", [])
    if not isinstance(ingredients, list):
        ingredients = get_recipe_ingredient_list(recipe)

    name = recipe.get("TranslatedRecipeName", "Untitled Recipe")
    cuisine = recipe.get("Cuisine", "Cuisine not specified")
    time = recipe.get("TotalTimeInMins", None)
    instructions = recipe.get(
        "TranslatedInstructions",
        recipe.get("ProcessedInstructions", "")
    )
    url = recipe.get("URL", "")
    image_url = recipe.get("image-url", "")
    count = recipe.get("Ingredient-count", len(ingredients))

    if pd.isna(time):
        time = None
    if pd.isna(instructions):
        instructions = ""
    if pd.isna(url):
        url = ""
    if pd.isna(image_url):
        image_url = ""
    if pd.isna(count):
        count = len(ingredients)

    try:
        count = int(float(count))
    except Exception:
        count = len(ingredients)

    result = {
        "id": int(recipe_id),
        "recipe_name": str(name),
        "cuisine": str(cuisine),
        "time": time,
        "url": str(url),
        "image_url": str(image_url),
        "ingredients": ingredients,
        "instructions": str(instructions),
        "ingredient_count": count,
    }

    return result


def get_all_recipes():
    """Return the complete dataset as API-ready recipe dictionaries."""
    return [
        _recipe_to_dict(index, recipe)
        for index, recipe in recipes.iterrows()
    ]


def get_recipe_by_id(recipe_id):
    """Return one API-ready recipe using the dataframe index as its ID."""
    try:
        recipe_id = int(recipe_id)
    except (TypeError, ValueError):
        return None

    if recipe_id < 0 or recipe_id >= len(recipes):
        return None

    recipe = recipes.iloc[recipe_id]
    return _recipe_to_dict(recipe_id, recipe)


def analyze_recipe_evolution(user_ingredients):
    """
    Lightweight counterfactual/evolution analysis for the API.

    It reuses the same recommendation engine rather than introducing
    a second ranking algorithm. The result describes the requested
    ingredients and the strongest recipe candidates plus substitutions.
    """
    normalized = prepare_user_ingredients(user_ingredients)
    if not normalized:
        return {
            "ingredients": [],
            "recipe_count": 0,
            "recipes": [],
            "summary": "No valid ingredients were provided."
        }

    results = recommend_recipes(normalized, top_n=5)

    return {
        "ingredients": normalized,
        "recipe_count": len(results),
        "recipes": results,
        "summary": (
            "The analysis uses the same exact-match and contextual "
            "substitution logic as the recommendation pipeline."
        )
    }

