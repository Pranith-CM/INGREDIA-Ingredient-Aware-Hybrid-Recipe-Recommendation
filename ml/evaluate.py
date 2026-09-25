# ============================================================
# ml/evaluate.backup.py
#
# IEEE-STYLE OFFLINE EVALUATION
# ------------------------------------------------------------
# Purpose:
#   Reproducible held-out evaluation of the recipe recommender.
#
# IMPORTANT:
#   - This file does NOT modify app.py
#   - This file does NOT modify recommender.py
#   - This file does NOT modify the frontend
#   - This file does NOT modify trained models
#   - This file does NOT modify the dataset
#
# Evaluation design:
#   1. 200 held-out test recipes
#   2. ~30% of each target recipe's ingredients are hidden
#   3. Remaining ingredients form the query
#   4. Same TF-IDF candidate pool is used for every configuration
#   5. Baseline = TF-IDF
#   6. Proposed = TF-IDF + semantic + importance + process + feasibility
#   7. No substitution bonus
#   8. Relevance is determined independently from ranking scores
#   9. Proper leave-one-component-out ablation
#
# NOTE FOR PAPER:
#   This is an offline proxy/held-out evaluation, NOT a
#   human-annotated relevance study.
# ============================================================

import os
import re
import ast
import pickle
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

TFIDF_PATH = os.path.join(
    BASE_DIR,
    "models",
    "tfidf_vectorizer.pkl"
)

KNN_PATH = os.path.join(
    BASE_DIR,
    "models",
    "knn_model.pkl"
)

TRAIN_PATH = os.path.join(
    BASE_DIR,
    "models",
    "train_recipes.pkl"
)

TEST_PATH = os.path.join(
    BASE_DIR,
    "models",
    "test_recipes.pkl"
)

TRAIN_SEMANTIC_PATH = os.path.join(
    BASE_DIR,
    "models",
    "train_semantic_embeddings.npy"
)

TEST_SEMANTIC_PATH = os.path.join(
    BASE_DIR,
    "models",
    "test_semantic_embeddings.npy"
)

TRAIN_PROCESS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "train_process_embeddings.npy"
)

TEST_PROCESS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "test_process_embeddings.npy"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "evaluation_results.csv"
)

ABLATION_OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "ablation_results.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_EVALUATION_RECIPES = 200

CANDIDATE_K = 100

TOP_K_MAIN = 5

TOP_K_EVAL = 10

RANDOM_STATE = 42

# A candidate is considered binary-relevant when its
# ingredient similarity to the held-out target reaches
# this threshold.
#
# This threshold is deliberately independent from the
# recommender's ranking score.
RELEVANCE_THRESHOLD = 0.50


# ============================================================
# FULL PROPOSED SYSTEM
#
# Five components only.
#
# TF-IDF       0.30
# Semantic     0.25
# Importance   0.15
# Process      0.10
# Feasibility  0.20
#
# Total        1.00
#
# There is NO substitution component.
# ============================================================

FULL_WEIGHTS = {
    "tfidf": 0.30,
    "semantic": 0.25,
    "importance": 0.15,
    "process": 0.10,
    "feasibility": 0.20
}


# ============================================================
# CONFIGURATION DEFINITIONS
# ============================================================

CONFIGURATIONS = [
    "baseline",
    "full",
    "no_semantic",
    "no_importance",
    "no_process",
    "no_feasibility"
]


# ============================================================
# INGREDIENT CLEANING
# ============================================================

def clean_ingredient(text):

    if text is None:
        return ""

    text = str(text).lower().strip()

    text = re.sub(
        r"\([^)]*\)",
        " ",
        text
    )

    text = re.sub(
        r"\[[^\]]*\]",
        " ",
        text
    )

    text = text.replace(
        "-",
        " "
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# PARSE INGREDIENTS
# ============================================================

def parse_ingredients(value):

    if value is None:
        return set()

    if isinstance(value, list):
        values = value

    else:

        text = str(value).strip()

        if not text:
            return set()

        if (
            text.startswith("[")
            and text.endswith("]")
        ):

            try:

                parsed = ast.literal_eval(
                    text
                )

                if isinstance(
                    parsed,
                    list
                ):
                    values = parsed
                else:
                    values = [text]

            except Exception:

                values = re.split(
                    r",|;|\|",
                    text
                )

        else:

            values = re.split(
                r",|;|\|",
                text
            )

    result = set()

    for item in values:

        cleaned = clean_ingredient(
            item
        )

        if cleaned:
            result.add(cleaned)

    return result


# ============================================================
# INGREDIENT TOKENS
# ============================================================

def ingredient_tokens(
    ingredient
):

    return {
        token
        for token in clean_ingredient(
            ingredient
        ).split()
        if len(token) >= 2
    }


# ============================================================
# RECIPE INGREDIENTS
# ============================================================

def get_recipe_ingredients(row):

    if "IngredientList" in row.index:

        value = row[
            "IngredientList"
        ]

        if isinstance(
            value,
            list
        ):

            return {
                clean_ingredient(x)
                for x in value
                if clean_ingredient(x)
            }

    if "ProcessedIngredients" in row.index:

        return parse_ingredients(
            row[
                "ProcessedIngredients"
            ]
        )

    if "Cleaned-Ingredients" in row.index:

        return parse_ingredients(
            row[
                "Cleaned-Ingredients"
            ]
        )

    return set()


# ============================================================
# INGREDIENT COVERAGE
# ============================================================

def requested_ingredient_coverage(
    requested,
    recipe
):

    requested = {
        clean_ingredient(x)
        for x in requested
        if clean_ingredient(x)
    }

    recipe_ingredients = (
        get_recipe_ingredients(
            recipe
        )
    )

    if not requested:
        return 0.0

    matched = 0

    for item in requested:

        if item in recipe_ingredients:

            matched += 1
            continue

        requested_tokens = (
            ingredient_tokens(item)
        )

        for recipe_item in (
            recipe_ingredients
        ):

            recipe_tokens = (
                ingredient_tokens(
                    recipe_item
                )
            )

            if (
                requested_tokens
                and requested_tokens
                <= recipe_tokens
            ):

                matched += 1
                break

    return matched / len(requested)


# ============================================================
# RECIPE INGREDIENT SIMILARITY
#
# This is used for the held-out relevance definition.
#
# It is deliberately independent of the ranking score.
# ============================================================

def ingredient_similarity(
    recipe_a,
    recipe_b
):

    ingredients_a = (
        get_recipe_ingredients(
            recipe_a
        )
    )

    ingredients_b = (
        get_recipe_ingredients(
            recipe_b
        )
    )

    if not ingredients_a:
        return 0.0

    matched = 0

    for item_a in ingredients_a:

        if item_a in ingredients_b:

            matched += 1
            continue

        tokens_a = ingredient_tokens(
            item_a
        )

        for item_b in ingredients_b:

            tokens_b = ingredient_tokens(
                item_b
            )

            if (
                tokens_a
                and tokens_a <= tokens_b
            ):

                matched += 1
                break

    return matched / len(
        ingredients_a
    )


# ============================================================
# NORMALIZE EMBEDDINGS
# ============================================================

def normalize_matrix(
    matrix
):

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1.0

    return matrix / norms


# ============================================================
# QUERY EMBEDDING
# ============================================================

def make_query_embedding(
    indices,
    embeddings
):

    if not indices:

        return np.zeros(
            embeddings.shape[1]
        )

    vector = np.mean(
        embeddings[indices],
        axis=0
    )

    norm = np.linalg.norm(
        vector
    )

    if norm == 0:
        return vector

    return vector / norm


# ============================================================
# QUERY TEXT
# ============================================================

def query_text(
    ingredients
):

    return " ".join(
        clean_ingredient(x)
        for x in ingredients
        if clean_ingredient(x)
    )

# ============================================================
# NDCG@K
# ============================================================

def ndcg_at_k(relevances, k):
    """
    Calculate Normalized Discounted Cumulative Gain at K.
    Relevances are continuous values in [0, 1].
    """

    relevances = list(relevances[:k])

    if not relevances:
        return 0.0

    dcg = 0.0

    for rank, relevance in enumerate(
        relevances,
        start=1
    ):
        dcg += (
            relevance
            / np.log2(rank + 1)
        )

    ideal_relevances = sorted(
        relevances,
        reverse=True
    )

    ideal_dcg = 0.0

    for rank, relevance in enumerate(
        ideal_relevances,
        start=1
    ):
        ideal_dcg += (
            relevance
            / np.log2(rank + 1)
        )

    if ideal_dcg == 0:
        return 0.0

    return dcg / ideal_dcg
# ============================================================
# LOAD MODELS
# ============================================================

print()
print("=" * 82)
print("IEEE-STYLE OFFLINE RECIPE RECOMMENDER EVALUATION")
print("=" * 82)

print()
print("Loading models...")


with open(
    TFIDF_PATH,
    "rb"
) as f:

    vectorizer = pickle.load(f)


with open(
    KNN_PATH,
    "rb"
) as f:

    knn_model = pickle.load(f)


with open(
    TRAIN_PATH,
    "rb"
) as f:

    train_recipes = pickle.load(f)


with open(
    TEST_PATH,
    "rb"
) as f:

    test_recipes = pickle.load(f)


train_recipes = (
    train_recipes.reset_index(
        drop=True
    )
)

test_recipes = (
    test_recipes.reset_index(
        drop=True
    )
)


print(
    f"Training recipes : "
    f"{len(train_recipes)}"
)

print(
    f"Test recipes     : "
    f"{len(test_recipes)}"
)


# ============================================================
# LOAD EMBEDDINGS
# ============================================================

print()
print("Loading precomputed embeddings...")


train_semantic = np.load(
    TRAIN_SEMANTIC_PATH
)

test_semantic = np.load(
    TEST_SEMANTIC_PATH
)

train_process = np.load(
    TRAIN_PROCESS_PATH
)

test_process = np.load(
    TEST_PROCESS_PATH
)


print(
    f"Semantic embeddings : "
    f"{train_semantic.shape}"
)

print(
    f"Process embeddings  : "
    f"{train_process.shape}"
)


# ============================================================
# SANITY CHECK EMBEDDING ALIGNMENT
# ============================================================

if len(train_recipes) != len(
    train_semantic
):

    raise ValueError(
        "Training semantic embeddings "
        "do not match train_recipes length."
    )


if len(train_recipes) != len(
    train_process
):

    raise ValueError(
        "Training process embeddings "
        "do not match train_recipes length."
    )


if len(test_recipes) != len(
    test_semantic
):

    raise ValueError(
        "Test semantic embeddings "
        "do not match test_recipes length."
    )


if len(test_recipes) != len(
    test_process
):

    raise ValueError(
        "Test process embeddings "
        "do not match test_recipes length."
    )


# ============================================================
# TF-IDF
# ============================================================

print()
print("Precomputing TF-IDF...")


train_text = (
    train_recipes[
        "ProcessedIngredients"
    ]
    .fillna("")
    .astype(str)
    .tolist()
)


train_tfidf = vectorizer.transform(
    train_text
)


print(
    f"TF-IDF matrix : "
    f"{train_tfidf.shape}"
)


# ============================================================
# NORMALIZED EMBEDDINGS
# ============================================================

train_semantic_norm = (
    normalize_matrix(
        train_semantic
    )
)

train_process_norm = (
    normalize_matrix(
        train_process
    )
)


# ============================================================
# INGREDIENT INDEX
# ============================================================

print()
print("Building ingredient index...")


ingredient_to_train_indices = {}


for index, row in (
    train_recipes.iterrows()
):

    ingredients = (
        get_recipe_ingredients(
            row
        )
    )

    for ingredient in ingredients:

        ingredient_to_train_indices.setdefault(
            ingredient,
            []
        ).append(index)


print(
    f"Unique training ingredients : "
    f"{len(ingredient_to_train_indices)}"
)


# ============================================================
# INGREDIENT FREQUENCY
# ============================================================

ingredient_frequency = {}


for ingredient, indices in (
    ingredient_to_train_indices.items()
):

    ingredient_frequency[
        ingredient
    ] = len(indices)


max_frequency = max(
    ingredient_frequency.values()
)


# ============================================================
# INGREDIENT IMPORTANCE
# ============================================================

def importance_score(
    query,
    recipe
):

    recipe_ingredients = (
        get_recipe_ingredients(
            recipe
        )
    )

    if not recipe_ingredients:
        return 0.0

    scores = []

    for ingredient in query:

        ingredient = clean_ingredient(
            ingredient
        )

        frequency = (
            ingredient_frequency.get(
                ingredient,
                max_frequency
            )
        )

        rarity = (
            1.0
            -
            frequency / max_frequency
        )

        if ingredient in recipe_ingredients:

            scores.append(
                0.5
                +
                0.5 * rarity
            )

        else:

            scores.append(
                0.0
            )

    if not scores:
        return 0.0

    return float(
        np.mean(scores)
    )


# ============================================================
# RETRIEVE CANDIDATES
# ============================================================

def retrieve_candidates(
    query
):

    text = query_text(
        query
    )

    query_vector = (
        vectorizer.transform(
            [text]
        )
    )

    n_neighbors = min(
        CANDIDATE_K,
        len(train_recipes)
    )

    distances, indices = (
        knn_model.kneighbors(
            query_vector,
            n_neighbors=n_neighbors
        )
    )

    candidates = []

    for distance, index in zip(
        distances[0],
        indices[0]
    ):

        candidates.append(
            {
                "index": int(index),

                "tfidf": max(
                    0.0,
                    1.0
                    -
                    float(distance)
                )
            }
        )

    return candidates


# ============================================================
# COMPONENT SCORES
# ============================================================

def score_candidates(
    query,
    candidates
):

    semantic_indices = []

    for ingredient in query:

        ingredient = clean_ingredient(
            ingredient
        )

        indices = (
            ingredient_to_train_indices.get(
                ingredient,
                []
            )
        )

        if indices:

            semantic_indices.append(
                indices[0]
            )


    query_semantic = None

    if semantic_indices:

        query_semantic = (
            make_query_embedding(
                semantic_indices,
                train_semantic_norm
            )
        )


    query_process = None

    if semantic_indices:

        query_process = (
            make_query_embedding(
                semantic_indices,
                train_process_norm
            )
        )


    scored = []


    for candidate in candidates:

        index = candidate[
            "index"
        ]

        row = train_recipes.iloc[
            index
        ]


        # ----------------------------------------------------
        # TF-IDF
        # ----------------------------------------------------

        tfidf = candidate[
            "tfidf"
        ]


        # ----------------------------------------------------
        # Semantic similarity
        # ----------------------------------------------------

        if query_semantic is not None:

            semantic = float(
                np.dot(
                    query_semantic,
                    train_semantic_norm[
                        index
                    ]
                )
            )

            semantic = max(
                0.0,
                min(
                    1.0,
                    semantic
                )
            )

        else:

            semantic = 0.0


        # ----------------------------------------------------
        # Process similarity
        # ----------------------------------------------------

        if query_process is not None:

            process = float(
                np.dot(
                    query_process,
                    train_process_norm[
                        index
                    ]
                )
            )

            process = max(
                0.0,
                min(
                    1.0,
                    process
                )
            )

        else:

            process = 0.0


        # ----------------------------------------------------
        # Ingredient importance
        # ----------------------------------------------------

        importance = (
            importance_score(
                query,
                row
            )
        )


        # ----------------------------------------------------
        # Feasibility
        # ----------------------------------------------------

        feasibility = (
            requested_ingredient_coverage(
                query,
                row
            )
        )


        scored.append(
            {
                "index": index,
                "tfidf": tfidf,
                "semantic": semantic,
                "importance": importance,
                "process": process,
                "feasibility": feasibility
            }
        )


    return scored


# ============================================================
# WEIGHT UTILITIES
# ============================================================

def normalized_weights(
    removed=None
):

    weights = dict(
        FULL_WEIGHTS
    )

    if removed is not None:

        weights.pop(
            removed,
            None
        )

    total = sum(
        weights.values()
    )

    if total <= 0:

        raise ValueError(
            "Invalid evaluation weights."
        )

    return {
        key: value / total
        for key, value in weights.items()
    }


# ============================================================
# CONFIGURATION SCORE
# ============================================================

def configuration_score(
    item,
    configuration
):

    if configuration == "baseline":

        return item[
            "tfidf"
        ]


    if configuration == "full":

        weights = normalized_weights()

    elif configuration == "no_semantic":

        weights = normalized_weights(
            "semantic"
        )

    elif configuration == "no_importance":

        weights = normalized_weights(
            "importance"
        )

    elif configuration == "no_process":

        weights = normalized_weights(
            "process"
        )

    elif configuration == "no_feasibility":

        weights = normalized_weights(
            "feasibility"
        )

    else:

        raise ValueError(
            f"Unknown configuration: "
            f"{configuration}"
        )


    score = 0.0

    for component, weight in (
        weights.items()
    ):

        score += (
            weight
            *
            item[component]
        )

    return score


# ============================================================
# BUILD HELD-OUT EVALUATION CASES
# ============================================================

print()
print(
    "Building held-out evaluation cases..."
)


sample = test_recipes.copy()


if len(sample) > MAX_EVALUATION_RECIPES:

    sample = sample.sample(
        n=MAX_EVALUATION_RECIPES,
        random_state=RANDOM_STATE
    )


rng = np.random.default_rng(
    RANDOM_STATE
)


evaluation_cases = []


for target_position, (
    _, target_recipe
) in enumerate(
    sample.iterrows()
):

    target_ingredients = sorted(
        get_recipe_ingredients(
            target_recipe
        )
    )

    if len(target_ingredients) < 2:
        continue


    hide_count = max(
        1,
        int(
            round(
                len(target_ingredients)
                * 0.30
            )
        )
    )


    hide_count = min(
        hide_count,
        len(target_ingredients) - 1
    )


    hidden_indices = rng.choice(
        len(target_ingredients),
        size=hide_count,
        replace=False
    )


    hidden = {
        target_ingredients[i]
        for i in hidden_indices
    }


    query = [
        ingredient
        for ingredient in target_ingredients
        if ingredient not in hidden
    ]


    if not query:
        continue


    evaluation_cases.append(
        {
            "target": target_recipe,
            "query": query
        }
    )


print(
    f"Valid held-out cases : "
    f"{len(evaluation_cases)}"
)


if len(evaluation_cases) < 100:

    raise ValueError(
        "Too few valid held-out evaluation cases. "
        "Check the test dataset and ingredient columns."
    )


# ============================================================
# METRIC STORAGE
# ============================================================

metric_names = [
    "precision5",
    "precision10",
    "recall10",
    "ndcg10",
    "coverage",
    "feasibility"
]


metric_storage = {

    configuration: {
        metric: []
        for metric in metric_names
    }

    for configuration in CONFIGURATIONS
}


# ============================================================
# EVALUATION LOOP
# ============================================================

print()
print("=" * 82)
print("RUNNING HELD-OUT EVALUATION")
print("=" * 82)


for case_number, case in enumerate(
    evaluation_cases,
    start=1
):

    query = case[
        "query"
    ]

    target_recipe = case[
        "target"
    ]


    # --------------------------------------------------------
    # SAME CANDIDATE POOL FOR ALL CONFIGURATIONS
    # --------------------------------------------------------

    candidates = retrieve_candidates(
        query
    )


    # --------------------------------------------------------
    # COMPONENT SCORES
    # --------------------------------------------------------

    scored = score_candidates(
        query,
        candidates
    )


    # --------------------------------------------------------
    # INDEPENDENT GROUND-TRUTH-LIKE RELEVANCE
    #
    # Compare every retrieved recipe against the held-out
    # target recipe, NOT against its ranking score.
    # --------------------------------------------------------

    relevance_map = {}


    for item in scored:

        index = item[
            "index"
        ]

        candidate_recipe = (
            train_recipes.iloc[
                index
            ]
        )

        relevance = ingredient_similarity(
            target_recipe,
            candidate_recipe
        )

        relevance_map[
            index
        ] = relevance


    # --------------------------------------------------------
    # Evaluate every configuration
    # --------------------------------------------------------

    for configuration in CONFIGURATIONS:

        ranked = sorted(
            scored,
            key=lambda item:
                configuration_score(
                    item,
                    configuration
                ),
            reverse=True
        )


        # ====================================================
        # TOP 5
        # ====================================================

        top5 = ranked[
            :TOP_K_MAIN
        ]


        relevances5 = [
            relevance_map[
                item["index"]
            ]
            for item in top5
        ]


        relevant5 = sum(
            relevance >= RELEVANCE_THRESHOLD
            for relevance in relevances5
        )


        precision5 = (
            relevant5
            /
            TOP_K_MAIN
        )


        metric_storage[
            configuration
        ][
            "precision5"
        ].append(
            precision5
        )


        # ====================================================
        # TOP 10
        # ====================================================

        top10 = ranked[
            :TOP_K_EVAL
        ]


        relevances10 = [
            relevance_map[
                item["index"]
            ]
            for item in top10
        ]


        relevant10 = sum(
            relevance >= RELEVANCE_THRESHOLD
            for relevance in relevances10
        )


        precision10 = (
            relevant10
            /
            TOP_K_EVAL
        )


        metric_storage[
            configuration
        ][
            "precision10"
        ].append(
            precision10
        )


        # ====================================================
        # RECALL@10
        #
        # Relevant items are defined within the fixed
        # candidate pool.
        # ====================================================

        all_relevances = [
            relevance_map[
                item["index"]
            ]
            for item in ranked
        ]


        total_relevant = sum(
            relevance >= RELEVANCE_THRESHOLD
            for relevance in all_relevances
        )


        if total_relevant > 0:

            recall10 = (
                relevant10
                /
                total_relevant
            )

        else:

            recall10 = 0.0


        metric_storage[
            configuration
        ][
            "recall10"
        ].append(
            recall10
        )


        # ====================================================
        # NDCG@10
        #
        # Uses graded relevance rather than binary labels.
        # ====================================================

        ndcg10 = ndcg_at_k(
            all_relevances,
            TOP_K_EVAL
        )


        metric_storage[
            configuration
        ][
            "ndcg10"
        ].append(
            ndcg10
        )


        # ====================================================
        # INGREDIENT COVERAGE
        # ====================================================

        coverages = []


        for item in top10:

            recipe = (
                train_recipes.iloc[
                    item["index"]
                ]
            )


            coverage = (
                requested_ingredient_coverage(
                    query,
                    recipe
                )
            )


            coverages.append(
                coverage
            )


        mean_coverage = (
            float(
                np.mean(
                    coverages
                )
            )
            if coverages
            else 0.0
        )


        metric_storage[
            configuration
        ][
            "coverage"
        ].append(
            mean_coverage
        )


        # ====================================================
        # FEASIBILITY
        #
        # A recommendation is fully feasible when it covers
        # all requested ingredients.
        # ====================================================

        feasible_count = sum(
            coverage >= 0.80
            for coverage in coverages
        )


        feasibility = (
            feasible_count
            /
            TOP_K_EVAL
        )


        metric_storage[
            configuration
        ][
            "feasibility"
        ].append(
            feasibility
        )


    # --------------------------------------------------------
    # PROGRESS
    # --------------------------------------------------------

    if (
        case_number % 20 == 0
        or
        case_number == len(
            evaluation_cases
        )
    ):

        print(
            f"Evaluated "
            f"{case_number}/"
            f"{len(evaluation_cases)}"
        )


# ============================================================
# AVERAGING
# ============================================================

def average_metric(
    configuration,
    metric
):

    values = metric_storage[
        configuration
    ][metric]

    if not values:
        return 0.0

    return float(
        np.mean(values)
    )


# ============================================================
# IMPROVEMENT
# ============================================================

def improvement_percent(
    baseline,
    proposed
):

    if baseline == 0:

        if proposed == 0:
            return 0.0

        return np.nan

    return (
            proposed
            -
            baseline
    ) * 100.0


# ============================================================
# TABLE 1
#
# Metric | Baseline | Proposed | Improvement
# ============================================================

table1_rows = []


table1_metric_map = [

    (
        "Precision@5",
        "precision5"
    ),

    (
        "Recall@10",
        "recall10"
    ),

    (
        "NDCG@10",
        "ndcg10"
    ),

    (
        "Ingredient Coverage",
        "coverage"
    ),

    (
        "Feasibility",
        "feasibility"
    )
]


for display_name, metric_name in (
    table1_metric_map
):

    baseline = average_metric(
        "baseline",
        metric_name
    )

    proposed = average_metric(
        "full",
        metric_name
    )

    table1_rows.append(
        {
            "Metric": display_name,

            "Baseline": baseline,

            "Proposed": proposed,

            "Improvement (Percentage Points)": improvement_percent(
                baseline,
                proposed
            )
        }
    )


table1_df = pd.DataFrame(
    table1_rows
)


# ============================================================
# TABLE 2
#
# Configuration | P@10 | R@10 | NDCG@10 |
# Coverage | Feasibility
# ============================================================

ablation_display = [

    (
        "Full Proposed",
        "full"
    ),

    (
        "- Semantic Matching",
        "no_semantic"
    ),

    (
        "- Ingredient Importance",
        "no_importance"
    ),

    (
        "- Cooking Process",
        "no_process"
    ),

    (
        "- Feasibility Re-ranking",
        "no_feasibility"
    )
]


table2_rows = []


for display_name, configuration in (
    ablation_display
):

    table2_rows.append(
        {
            "Configuration": display_name,

            "P@10": average_metric(
                configuration,
                "precision10"
            ),

            "R@10": average_metric(
                configuration,
                "recall10"
            ),

            "NDCG@10": average_metric(
                configuration,
                "ndcg10"
            ),

            "Coverage": average_metric(
                configuration,
                "coverage"
            ),

            "Feasibility": average_metric(
                configuration,
                "feasibility"
            )
        }
    )


table2_df = pd.DataFrame(
    table2_rows
)


# ============================================================
# SAVE
# ============================================================

table1_df.to_csv(
    OUTPUT_PATH,
    index=False
)

table2_df.to_csv(
    ABLATION_OUTPUT_PATH,
    index=False
)


# ============================================================
# DISPLAY TABLE 1
# ============================================================

print()
print()
print("=" * 82)
print("TABLE 1 — MAIN EVALUATION")
print("=" * 82)


table1_display = (
    table1_df.copy()
)


for column in [
    "Baseline",
    "Proposed"
]:

    table1_display[
        column
    ] = table1_display[
        column
    ].map(
        lambda value:
        f"{value:.4f}"
    )


table1_display[
    "Improvement (Percentage Points)"
] = table1_display[
    "Improvement (Percentage Points)"
].map(
    lambda value:
    "N/A"
    if pd.isna(value)
    else f"{value:+.2f} pp"
)


print(
    table1_display.to_string(
        index=False
    )
)


# ============================================================
# DISPLAY TABLE 2
# ============================================================

print()
print()
print("=" * 82)
print("TABLE 2 — ABLATION STUDY")
print("=" * 82)


table2_display = (
    table2_df.copy()
)


for column in [
    "P@10",
    "R@10",
    "NDCG@10",
    "Coverage",
    "Feasibility"
]:

    table2_display[
        column
    ] = table2_display[
        column
    ].map(
        lambda value:
        f"{value:.4f}"
    )


print(
    table2_display.to_string(
        index=False
    )
)


# ============================================================
# EXPERIMENT INFORMATION
# ============================================================

print()
print("=" * 82)
print("EXPERIMENT INFORMATION")
print("=" * 82)

print(
    f"Evaluation cases       : "
    f"{len(evaluation_cases)}"
)

print(
    f"Candidate pool size   : "
    f"{CANDIDATE_K}"
)

print(
    f"Top-K main             : "
    f"{TOP_K_MAIN}"
)

print(
    f"Top-K evaluation       : "
    f"{TOP_K_EVAL}"
)

print(
    f"Random seed            : "
    f"{RANDOM_STATE}"
)

print(
    f"Relevance threshold    : "
    f"{RELEVANCE_THRESHOLD:.2f}"
)

print()
print(
    "Evaluation type:"
)

print(
    "Held-out offline proxy evaluation"
)

print(
    "NOT human-annotated relevance evaluation."
)


# ============================================================
# FILE LOCATIONS
# ============================================================

print()
print("=" * 82)
print("OUTPUT FILES")
print("=" * 82)

print()
print(
    f"Main results:"
)

print(
    OUTPUT_PATH
)

print()
print(
    f"Ablation results:"
)

print(
    ABLATION_OUTPUT_PATH
)

print()
print("=" * 82)
print("EVALUATION COMPLETE")
print("=" * 82)
