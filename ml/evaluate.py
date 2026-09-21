# ============================================================
# ml/evaluate.py
# FAST FINAL PROXY EVALUATION
# ============================================================

import os
import re
import pickle
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_recipes.csv"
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

# ============================================================
# CONFIG
# ============================================================

TOP_K = 5
CANDIDATE_K = 100
MAX_EVALUATION_RECIPES = 100
RANDOM_STATE = 42

# ============================================================
# HELPERS
# ============================================================

def clean_ingredient(text):
    if text is None:
        return ""

    text = str(text).lower().strip()

    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)

    text = text.replace("-", " ")
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def parse_ingredients(value):

    if value is None:
        return set()

    if isinstance(value, list):
        values = value

    else:
        text = str(value).strip()

        if not text:
            return set()

        if text.startswith("[") and text.endswith("]"):
            try:
                import ast

                parsed = ast.literal_eval(text)

                if isinstance(parsed, list):
                    values = parsed
                else:
                    values = [text]

            except Exception:
                values = re.split(r",|;|\|", text)

        else:
            values = re.split(r",|;|\|", text)

    result = set()

    for item in values:

        cleaned = clean_ingredient(item)

        if cleaned:
            result.add(cleaned)

    return result


def ingredient_tokens(ingredient):

    return {
        token
        for token in clean_ingredient(
            ingredient
        ).split()
        if len(token) >= 2
    }


def get_recipe_ingredients(row):

    if "IngredientList" in row.index:

        value = row["IngredientList"]

        if isinstance(value, list):

            return {
                clean_ingredient(x)
                for x in value
                if clean_ingredient(x)
            }

    if "ProcessedIngredients" in row.index:

        return parse_ingredients(
            row["ProcessedIngredients"]
        )

    if "Cleaned-Ingredients" in row.index:

        return parse_ingredients(
            row["Cleaned-Ingredients"]
        )

    return set()


# ============================================================
# REQUESTED INGREDIENT COVERAGE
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

    recipe_ingredients = get_recipe_ingredients(
        recipe
    )

    if not requested:
        return 0.0

    matched = 0

    for item in requested:

        if item in recipe_ingredients:

            matched += 1
            continue

        requested_tokens = ingredient_tokens(
            item
        )

        for recipe_item in recipe_ingredients:

            recipe_tokens = ingredient_tokens(
                recipe_item
            )

            if (
                requested_tokens
                and requested_tokens <= recipe_tokens
            ):
                matched += 1
                break

    return matched / len(requested)


# ============================================================
# PROXY RELEVANCE
# ============================================================

def relevance_score(
    query_ingredients,
    recipe
):

    query_tokens = set()

    for ingredient in query_ingredients:

        query_tokens.update(
            ingredient_tokens(ingredient)
        )

    recipe_tokens = set()

    for ingredient in get_recipe_ingredients(
        recipe
    ):

        recipe_tokens.update(
            ingredient_tokens(ingredient)
        )

    if not query_tokens:
        return 0.0

    return (
        len(query_tokens & recipe_tokens)
        / len(query_tokens)
    )


# ============================================================
# NDCG
# ============================================================

def dcg(scores):

    total = 0.0

    for rank, score in enumerate(
        scores,
        start=1
    ):

        total += (
            score /
            np.log2(rank + 1)
        )

    return total


def ndcg_at_k(
    relevances,
    k=5
):

    if not relevances:
        return 0.0

    actual = np.asarray(
        relevances[:k],
        dtype=float
    )

    ideal = np.sort(
        np.asarray(
            relevances,
            dtype=float
        )
    )[::-1][:k]

    actual_dcg = dcg(actual)
    ideal_dcg = dcg(ideal)

    if ideal_dcg == 0:

        return 0.0

    return actual_dcg / ideal_dcg


# ============================================================
# LOAD MODELS
# ============================================================

print("=" * 70)
print("FAST FINAL RECIPE RECOMMENDATION EVALUATION")
print("=" * 70)

print("\nLoading models...")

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


print(
    f"Training recipes: {len(train_recipes)}"
)

print(
    f"Test recipes:     {len(test_recipes)}"
)


# ============================================================
# LOAD PRECOMPUTED EMBEDDINGS
# ============================================================

print(
    "\nLoading precomputed embeddings..."
)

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
    f"Semantic embeddings: "
    f"{train_semantic.shape}"
)

print(
    f"Process embeddings:  "
    f"{train_process.shape}"
)


# ============================================================
# PRECOMPUTE TF-IDF
# ============================================================

print(
    "\nPrecomputing TF-IDF..."
)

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
    f"TF-IDF matrix: {train_tfidf.shape}"
)


# ============================================================
# NORMALIZE EMBEDDINGS
# ============================================================

def normalize_matrix(matrix):

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1.0

    return matrix / norms


train_semantic_norm = normalize_matrix(
    train_semantic
)

train_process_norm = normalize_matrix(
    train_process
)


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

    norm = np.linalg.norm(vector)

    if norm == 0:

        return vector

    return vector / norm


# ============================================================
# BUILD INGREDIENT VOCABULARY
# ============================================================

print(
    "\nBuilding ingredient index..."
)

ingredient_to_train_indices = {}

for index, row in train_recipes.iterrows():

    ingredients = get_recipe_ingredients(
        row
    )

    for ingredient in ingredients:

        if ingredient not in ingredient_to_train_indices:

            ingredient_to_train_indices[
                ingredient
            ] = []

        ingredient_to_train_indices[
            ingredient
        ].append(index)

print(
    f"Unique training ingredients: "
    f"{len(ingredient_to_train_indices)}"
)


# ============================================================
# INGREDIENT IMPORTANCE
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


def importance_score(
    query,
    recipe
):

    recipe_ingredients = get_recipe_ingredients(
        recipe
    )

    if not recipe_ingredients:

        return 0.0

    scores = []

    for ingredient in query:

        ingredient = clean_ingredient(
            ingredient
        )

        frequency = ingredient_frequency.get(
            ingredient,
            max_frequency
        )

        rarity = 1.0 - (
            frequency / max_frequency
        )

        if ingredient in recipe_ingredients:

            scores.append(
                0.5 + 0.5 * rarity
            )

        else:

            scores.append(0.0)

    if not scores:

        return 0.0

    return float(
        np.mean(scores)
    )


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
# RETRIEVE CANDIDATES
# ============================================================

def retrieve_candidates(
    query
):

    text = query_text(query)

    query_vector = vectorizer.transform(
        [text]
    )

    distances, indices = (
        knn_model.kneighbors(
            query_vector,
            n_neighbors=min(
                CANDIDATE_K,
                len(train_recipes)
            )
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
                    1.0 - float(distance)
                )
            }
        )

    return candidates


# ============================================================
# FAST RANKING
# ============================================================

def rank_candidates(
    query,
    candidates
):

    # --------------------------------------------
    # Query semantic embedding
    # --------------------------------------------

    semantic_indices = []

    for ingredient in query:

        ingredient = clean_ingredient(
            ingredient
        )

        indices = (
            ingredient_to_train_indices
            .get(
                ingredient,
                []
            )
        )

        if indices:

            semantic_indices.append(
                indices[0]
            )

    # If exact ingredient embeddings are unavailable,
    # semantic signal falls back to the candidate's
    # precomputed semantic representation.

    query_semantic = None

    if semantic_indices:

        query_semantic = make_query_embedding(
            semantic_indices,
            train_semantic_norm
        )

    # --------------------------------------------
    # Process query embedding
    # --------------------------------------------

    query_process = query_semantic

    scored = []

    for candidate in candidates:

        index = candidate["index"]

        row = train_recipes.iloc[
            index
        ]

        tfidf = candidate["tfidf"]

        # ----------------------------------------
        # Semantic similarity
        # ----------------------------------------

        if query_semantic is not None:

            semantic = float(
                np.dot(
                    query_semantic,
                    train_semantic_norm[index]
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

        # ----------------------------------------
        # Process similarity
        # ----------------------------------------

        if query_process is not None:

            process = float(
                np.dot(
                    query_process,
                    train_process_norm[index]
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

        # ----------------------------------------
        # Importance
        # ----------------------------------------

        importance = importance_score(
            query,
            row
        )

        # ----------------------------------------
        # Feasibility
        # ----------------------------------------

        feasibility = requested_ingredient_coverage(
            query,
            row
        )

        # ----------------------------------------
        # Substitution proxy
        #
        # We intentionally do NOT call the expensive
        # contextual substitution model here.
        #
        # B5 receives a conservative substitution
        # signal based on semantic similarity only.
        # ----------------------------------------

        substitution = (
            semantic
            if feasibility < 1.0
            else 0.0
        )

        # ----------------------------------------
        # B0
        # ----------------------------------------

        b0 = tfidf

        # ----------------------------------------
        # B1
        # ----------------------------------------

        b1 = (
            0.55 * tfidf
            +
            0.45 * semantic
        )

        # ----------------------------------------
        # B2
        # ----------------------------------------

        b2 = (
            0.45 * tfidf
            +
            0.35 * semantic
            +
            0.20 * importance
        )

        # ----------------------------------------
        # B3
        # ----------------------------------------

        b3 = (
            0.40 * tfidf
            +
            0.30 * semantic
            +
            0.15 * importance
            +
            0.15 * process
        )

        # ----------------------------------------
        # B4
        # ----------------------------------------

        b4 = (
            0.30 * tfidf
            +
            0.25 * semantic
            +
            0.15 * importance
            +
            0.10 * process
            +
            0.20 * feasibility
        )

        # ----------------------------------------
        # B5
        # ----------------------------------------

        b5 = (
            0.30 * tfidf
            +
            0.25 * semantic
            +
            0.15 * importance
            +
            0.10 * process
            +
            0.10 * feasibility
            +
            0.10 * substitution
        )

        scored.append(
            {
                "index": index,
                "tfidf": tfidf,
                "semantic": semantic,
                "importance": importance,
                "process": process,
                "feasibility": feasibility,
                "substitution": substitution,
                "B0": b0,
                "B1": b1,
                "B2": b2,
                "B3": b3,
                "B4": b4,
                "B5": b5
            }
        )

    return scored


# ============================================================
# EVALUATION CASES
# ============================================================

print(
    "\nBuilding evaluation cases..."
)

sample = test_recipes.copy()

if len(sample) > MAX_EVALUATION_RECIPES:

    sample = sample.sample(
        n=MAX_EVALUATION_RECIPES,
        random_state=RANDOM_STATE
    )

evaluation_cases = []

rng = np.random.default_rng(
    RANDOM_STATE
)

for _, recipe in sample.iterrows():

    ingredients = sorted(
        get_recipe_ingredients(recipe)
    )

    if len(ingredients) < 2:

        continue

    hide_count = max(
        1,
        int(round(
            len(ingredients) * 0.30
        ))
    )

    hide_count = min(
        hide_count,
        len(ingredients) - 1
    )

    hidden_indices = rng.choice(
        len(ingredients),
        size=hide_count,
        replace=False
    )

    hidden = {
        ingredients[i]
        for i in hidden_indices
    }

    query = [
        ingredient
        for ingredient in ingredients
        if ingredient not in hidden
    ]

    if query:

        evaluation_cases.append(
            {
                "query": query
            }
        )

print(
    f"Evaluation cases: "
    f"{len(evaluation_cases)}"
)

print(
    "\nNOTE: This is a synthetic proxy evaluation."
)

# ============================================================
# EVALUATE
# ============================================================

variants = [
    "B0",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5"
]

metric_storage = {
    variant: {
        "relevance": [],
        "precision": [],
        "ndcg": [],
        "coverage": [],
        "missing": [],
        "feasible": []
    }
    for variant in variants
}


print(
    "\n" + "=" * 70
)

print(
    "STARTING FAST EVALUATION"
)

print(
    "=" * 70
)


for case_number, case in enumerate(
    evaluation_cases,
    start=1
):

    query = case["query"]

    candidates = retrieve_candidates(
        query
    )

    scored = rank_candidates(
        query,
        candidates
    )

    # Calculate relevance for every candidate
    # once and reuse it.

    relevance_map = {}

    for item in scored:

        index = item["index"]

        relevance_map[index] = (
            relevance_score(
                query,
                train_recipes.iloc[index]
            )
        )

    for variant in variants:

        ranked = sorted(
            scored,
            key=lambda x: x[variant],
            reverse=True
        )

        top = ranked[:TOP_K]

        top_relevances = [
            relevance_map[
                item["index"]
            ]
            for item in top
        ]

        all_relevances = [
            relevance_map[
                item["index"]
            ]
            for item in ranked
        ]

        # Mean relevance
        metric_storage[
            variant
        ]["relevance"].append(
            np.mean(
                top_relevances
            )
        )

        # Precision@5
        relevant_count = sum(
            score > 0
            for score in top_relevances
        )

        metric_storage[
            variant
        ]["precision"].append(
            relevant_count / TOP_K
        )

        # NDCG@5
        metric_storage[
            variant
        ]["ndcg"].append(
            ndcg_at_k(
                all_relevances,
                TOP_K
            )
        )

        # Requested ingredient coverage
        coverages = [
            requested_ingredient_coverage(
                query,
                train_recipes.iloc[
                    item["index"]
                ]
            )
            for item in top
        ]

        metric_storage[
            variant
        ]["coverage"].append(
            np.mean(coverages)
        )

        # Missing ingredient rate
        metric_storage[
            variant
        ]["missing"].append(
            1.0 - np.mean(coverages)
        )

        # Fully feasible recommendations
        metric_storage[
            variant
        ]["feasible"].append(
            np.mean(
                [
                    coverage == 1.0
                    for coverage in coverages
                ]
            )
        )

    if (
        case_number % 10 == 0
        or case_number == len(
            evaluation_cases
        )
    ):

        print(
            f"Evaluated "
            f"{case_number}/"
            f"{len(evaluation_cases)}"
        )


# ============================================================
# RESULTS
# ============================================================

results = []

for variant in variants:

    storage = metric_storage[
        variant
    ]

    results.append(
        {
            "Variant": variant,

            "Mean Relevance@5":
                np.mean(
                    storage["relevance"]
                ),

            "Precision@5":
                np.mean(
                    storage["precision"]
                ),

            "NDCG@5":
                np.mean(
                    storage["ndcg"]
                ),

            "Requested Ingredient Coverage":
                np.mean(
                    storage["coverage"]
                ),

            "Missing Ingredient Rate":
                np.mean(
                    storage["missing"]
                ),

            "Feasible Recommendation Rate":
                np.mean(
                    storage["feasible"]
                )
        }
    )


results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# DISPLAY
# ============================================================

print(
    "\n"
    + "=" * 100
)

print(
    "FINAL PROXY EVALUATION RESULTS"
)

print(
    "=" * 100
)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.4f}"
    )
)

print(
    "=" * 100
)

print(
    f"\nSaved to:\n{OUTPUT_PATH}"
)

print(
    "\nEvaluation complete."
)