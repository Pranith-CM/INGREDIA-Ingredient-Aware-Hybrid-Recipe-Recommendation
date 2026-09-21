import pandas as pd
import pickle
import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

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

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

TFIDF_PATH = os.path.join(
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

TEST_RECIPES_PATH = os.path.join(
    MODELS_DIR,
    "test_recipes.pkl"
)

SEMANTIC_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "semantic_model_name.txt"
)

TRAIN_EMBEDDINGS_PATH = os.path.join(
    MODELS_DIR,
    "train_semantic_embeddings.npy"
)

TEST_EMBEDDINGS_PATH = os.path.join(
    MODELS_DIR,
    "test_semantic_embeddings.npy"
)

TRAIN_PROCESS_EMBEDDINGS_PATH = os.path.join(
    MODELS_DIR,
    "train_process_embeddings.npy"
)

TEST_PROCESS_EMBEDDINGS_PATH = os.path.join(
    MODELS_DIR,
    "test_process_embeddings.npy"
)


# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv(
    DATA_PATH
)

print(
    "Dataset loaded:",
    df.shape
)

required_columns = [
    "ProcessedIngredients",
    "TranslatedInstructions"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "Missing required columns: "
        + str(missing_columns)
    )


df["ProcessedIngredients"] = (
    df["ProcessedIngredients"]
    .fillna("")
    .astype(str)
)

df["TranslatedInstructions"] = (
    df["TranslatedInstructions"]
    .fillna("")
    .astype(str)
)

df = df[
    df["ProcessedIngredients"]
    .str.strip()
    != ""
].copy()

df = df.reset_index(
    drop=True
)


# =========================================================
# TRAIN / TEST SPLIT
# =========================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

train_df = train_df.reset_index(
    drop=True
)

test_df = test_df.reset_index(
    drop=True
)

print(
    "\nTraining recipes:",
    len(train_df)
)

print(
    "Testing recipes:",
    len(test_df)
)


# =========================================================
# TF-IDF BASELINE
# =========================================================

print(
    "\nTraining TF-IDF baseline..."
)

vectorizer = TfidfVectorizer(
    lowercase=True,
    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b"
)

X_train = vectorizer.fit_transform(
    train_df["ProcessedIngredients"]
)

X_test = vectorizer.transform(
    test_df["ProcessedIngredients"]
)

print(
    "TF-IDF training matrix:",
    X_train.shape
)

print(
    "TF-IDF testing matrix:",
    X_test.shape
)


# =========================================================
# KNN
# =========================================================

knn = NearestNeighbors(
    n_neighbors=10,
    metric="cosine",
    algorithm="brute"
)

knn.fit(
    X_train
)


# =========================================================
# CREATE MODEL DIRECTORY
# =========================================================

os.makedirs(
    MODELS_DIR,
    exist_ok=True
)


# =========================================================
# SAVE TF-IDF + KNN
# =========================================================

with open(
    TFIDF_PATH,
    "wb"
) as file:

    pickle.dump(
        vectorizer,
        file
    )


with open(
    KNN_PATH,
    "wb"
) as file:

    pickle.dump(
        knn,
        file
    )


with open(
    TRAIN_RECIPES_PATH,
    "wb"
) as file:

    pickle.dump(
        train_df,
        file
    )


with open(
    TEST_RECIPES_PATH,
    "wb"
) as file:

    pickle.dump(
        test_df,
        file
    )


# =========================================================
# LOAD SEMANTIC MODEL
# =========================================================

print(
    "\nLoading semantic embedding model..."
)

SEMANTIC_MODEL_NAME = (
    "all-MiniLM-L6-v2"
)

semantic_model = SentenceTransformer(
    SEMANTIC_MODEL_NAME
)

print(
    "Semantic model loaded:",
    SEMANTIC_MODEL_NAME
)


# =========================================================
# INGREDIENT SEMANTIC EMBEDDINGS
# =========================================================

print(
    "\nGenerating training ingredient embeddings..."
)

train_embeddings = semantic_model.encode(
    train_df[
        "ProcessedIngredients"
    ].tolist(),

    batch_size=32,

    show_progress_bar=True,

    convert_to_numpy=True,

    normalize_embeddings=True
)

print(
    "Training ingredient embedding matrix:",
    train_embeddings.shape
)


print(
    "\nGenerating testing ingredient embeddings..."
)

test_embeddings = semantic_model.encode(
    test_df[
        "ProcessedIngredients"
    ].tolist(),

    batch_size=32,

    show_progress_bar=True,

    convert_to_numpy=True,

    normalize_embeddings=True
)

print(
    "Testing ingredient embedding matrix:",
    test_embeddings.shape
)


# =========================================================
# SAVE INGREDIENT EMBEDDINGS
# =========================================================

np.save(
    TRAIN_EMBEDDINGS_PATH,
    train_embeddings
)

np.save(
    TEST_EMBEDDINGS_PATH,
    test_embeddings
)


# =========================================================
# COOKING-PROCESS EMBEDDINGS
# =========================================================

print(
    "\nGenerating training cooking-process embeddings..."
)

train_instructions = (
    train_df[
        "TranslatedInstructions"
    ]
    .fillna("")
    .astype(str)
    .tolist()
)

train_process_embeddings = (
    semantic_model.encode(

        train_instructions,

        batch_size=32,

        show_progress_bar=True,

        convert_to_numpy=True,

        normalize_embeddings=True
    )
)

print(
    "Training process embedding matrix:",
    train_process_embeddings.shape
)


print(
    "\nGenerating testing cooking-process embeddings..."
)

test_instructions = (
    test_df[
        "TranslatedInstructions"
    ]
    .fillna("")
    .astype(str)
    .tolist()
)

test_process_embeddings = (
    semantic_model.encode(

        test_instructions,

        batch_size=32,

        show_progress_bar=True,

        convert_to_numpy=True,

        normalize_embeddings=True
    )
)

print(
    "Testing process embedding matrix:",
    test_process_embeddings.shape
)


# =========================================================
# SAVE PROCESS EMBEDDINGS
# =========================================================

np.save(
    TRAIN_PROCESS_EMBEDDINGS_PATH,
    train_process_embeddings
)

np.save(
    TEST_PROCESS_EMBEDDINGS_PATH,
    test_process_embeddings
)


# =========================================================
# SAVE MODEL NAME
# =========================================================

with open(
    SEMANTIC_MODEL_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        SEMANTIC_MODEL_NAME
    )


# =========================================================
# VALIDATION
# =========================================================

if (
    len(train_df)
    != len(train_embeddings)
    or
    len(train_df)
    != len(train_process_embeddings)
):

    raise ValueError(
        "Training embedding alignment error."
    )


if (
    len(test_df)
    != len(test_embeddings)
    or
    len(test_df)
    != len(test_process_embeddings)
):

    raise ValueError(
        "Testing embedding alignment error."
    )


# =========================================================
# COMPLETE
# =========================================================

print(
    "\n========================================"
)

print(
    "MODEL TRAINING COMPLETE"
)

print(
    "========================================"
)

print(
    "\nB0 baseline:"
)

print(
    "TF-IDF + KNN"
)

print(
    "\nB1 semantic representation:"
)

print(
    SEMANTIC_MODEL_NAME
)

print(
    "\nB3 cooking-process representation:"
)

print(
    "Sentence Transformer instruction embeddings"
)

print(
    "\nSaved files:"
)

print(
    TFIDF_PATH
)

print(
    KNN_PATH
)

print(
    TRAIN_RECIPES_PATH
)

print(
    TEST_RECIPES_PATH
)

print(
    TRAIN_EMBEDDINGS_PATH
)

print(
    TEST_EMBEDDINGS_PATH
)

print(
    TRAIN_PROCESS_EMBEDDINGS_PATH
)

print(
    TEST_PROCESS_EMBEDDINGS_PATH
)

print(
    SEMANTIC_MODEL_PATH
)