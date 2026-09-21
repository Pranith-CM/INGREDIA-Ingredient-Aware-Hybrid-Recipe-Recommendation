from flask import Flask, jsonify, request
from flask_cors import CORS

import math
import numpy as np
import pandas as pd

from ml.recommender import (
    full_recipes,
    prepare_user_ingredients,
    recommend_recipes,
    build_recipe_analysis,
    analyze_recipe_evolution,
    get_recipe_ingredient_list,
)


# =========================================================
# APP
# =========================================================

app = Flask(__name__)

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": "*"
        }
    }
)


# =========================================================
# JSON SANITIZER
#
# THIS FIXES:
#
# Object of type int64 is not JSON serializable
#
# Pandas / NumPy values can appear anywhere inside a
# nested dictionary/list.
#
# Therefore we recursively convert EVERYTHING.
# =========================================================

def sanitize_for_json(value):

    if value is None:
        return None

    # NumPy scalar values
    if isinstance(value, np.generic):
        return sanitize_for_json(
            value.item()
        )

    # NumPy arrays
    if isinstance(value, np.ndarray):
        return [
            sanitize_for_json(item)
            for item in value.tolist()
        ]

    # Pandas Series
    if isinstance(value, pd.Series):
        return {
            str(key):
                sanitize_for_json(item)
            for key, item in value.items()
        }

    # Pandas DataFrame
    if isinstance(value, pd.DataFrame):
        return [
            {
                str(key):
                    sanitize_for_json(item)
                for key, item in row.items()
            }
            for row in value.to_dict(
                orient="records"
            )
        ]

    # Dictionaries
    if isinstance(value, dict):
        return {
            str(key):
                sanitize_for_json(item)
            for key, item in value.items()
        }

    # Lists / tuples / sets
    if isinstance(
        value,
        (list, tuple, set)
    ):
        return [
            sanitize_for_json(item)
            for item in value
        ]

    # Normal Python float NaN / infinity
    if isinstance(value, float):

        if math.isnan(value):
            return None

        if math.isinf(value):
            return None

        return value

    # Pandas NA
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
# LIBRARY RECIPE SUMMARY
# =========================================================

def recipe_summary(recipe_id):

    recipe = full_recipes.iloc[
        int(recipe_id)
    ]

    ingredients = get_recipe_ingredient_list(
        recipe
    )

    time_value = recipe.get(
        "TotalTimeInMins"
    )

    if pd.isna(time_value):
        time_value = None

    image_url = recipe.get(
        "image-url",
        ""
    )

    if pd.isna(image_url):
        image_url = ""

    url = recipe.get(
        "URL",
        ""
    )

    if pd.isna(url):
        url = ""

    ingredient_count = recipe.get(
        "Ingredient-count",
        len(ingredients)
    )

    if pd.isna(ingredient_count):
        ingredient_count = len(
            ingredients
        )

    try:

        ingredient_count = int(
            ingredient_count
        )

    except (
        TypeError,
        ValueError
    ):

        ingredient_count = len(
            ingredients
        )

    result = {
        "id":
            int(recipe_id),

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

        "image_url":
            str(image_url),

        "url":
            str(url),

        "ingredients":
            ingredients,

        "ingredient_count":
            ingredient_count,
    }

    return sanitize_for_json(
        result
    )


# =========================================================
# HEALTH
# =========================================================

@app.get("/api/health")
def health():

    return jsonify(
        sanitize_for_json(
            {
                "status": "ok",
                "recipes": len(
                    full_recipes
                ),
            }
        )
    )


# =========================================================
# RECOMMEND
# =========================================================

@app.post("/api/recommend")
def recommend():

    data = (
        request.get_json(
            silent=True
        )
        or {}
    )

    ingredients = data.get(
        "ingredients",
        []
    )

    top_k = data.get(
        "top_k",
        5
    )

    if isinstance(
        ingredients,
        str
    ):

        ingredients = (
            ingredients.split(",")
        )

    ingredients = (
        prepare_user_ingredients(
            ingredients
        )
    )

    if not ingredients:

        return jsonify(
            {
                "error":
                    "Add at least one ingredient."
            }
        ), 400

    try:

        top_k = max(
            1,
            min(
                int(top_k),
                20
            )
        )

    except (
        TypeError,
        ValueError
    ):

        top_k = 5

    try:

        recipes = recommend_recipes(
            ingredients,
            top_n=top_k
        )

        response = {
            "ingredients":
                ingredients,

            "count":
                len(recipes),

            "recipes":
                recipes,
        }

        # CRITICAL:
        # Convert every numpy/pandas value before jsonify.
        response = sanitize_for_json(
            response
        )

        return jsonify(
            response
        )

    except Exception as exc:

        app.logger.exception(
            "Recommendation failed"
        )

        return jsonify(
            {
                "error":
                    f"Recommendation failed: {exc}"
            }
        ), 500


# =========================================================
# FULL RECIPE LIBRARY
# =========================================================

@app.get("/api/recipes")
def recipes():

    result = [
        recipe_summary(
            recipe_id
        )
        for recipe_id in range(
            len(full_recipes)
        )
    ]

    response = {
        "count":
            len(result),

        "recipes":
            result,
    }

    return jsonify(
        sanitize_for_json(
            response
        )
    )


# =========================================================
# SINGLE RECIPE DETAIL
# =========================================================

@app.get(
    "/api/recipes/<int:recipe_id>"
)
def recipe_detail(
    recipe_id
):

    if (
        recipe_id < 0
        or recipe_id >= len(
            full_recipes
        )
    ):

        return jsonify(
            {
                "error":
                    "Recipe not found."
            }
        ), 404

    try:

        recipe = build_recipe_analysis(
            recipe_id
        )

        if recipe is None:

            return jsonify(
                {
                    "error":
                        "Recipe not found."
                }
            ), 404

        response = {
            "recipe":
                recipe
        }

        # CRITICAL:
        # This catches np.int64, np.float64,
        # np.bool_, arrays, pandas values, etc.
        response = sanitize_for_json(
            response
        )

        return jsonify(
            response
        )

    except Exception as exc:

        app.logger.exception(
            "Recipe detail failed"
        )

        return jsonify(
            {
                "error":
                    f"Unable to load recipe: {exc}"
            }
        ), 500


# =========================================================
# RECIPE ANALYSIS
# =========================================================

@app.get(
    "/api/recipes/<int:recipe_id>/analysis"
)
def recipe_analysis(
    recipe_id
):

    if (
        recipe_id < 0
        or recipe_id >= len(
            full_recipes
        )
    ):

        return jsonify(
            {
                "error":
                    "Recipe not found."
            }
        ), 404

    ingredients_text = request.args.get(
        "ingredients",
        ""
    )

    if ingredients_text:

        ingredients = ingredients_text.split(
            ","
        )

    else:

        ingredients = []

    try:

        recipe = build_recipe_analysis(
            recipe_id,
            ingredients
        )

        response = {
            "recipe":
                recipe
        }

        return jsonify(
            sanitize_for_json(
                response
            )
        )

    except Exception as exc:

        app.logger.exception(
            "Recipe analysis failed"
        )

        return jsonify(
            {
                "error":
                    f"Unable to analyze recipe: {exc}"
            }
        ), 500


# =========================================================
# RECIPE EVOLUTION
# =========================================================

@app.post("/api/evolution")
def evolution():

    data = (
        request.get_json(
            silent=True
        )
        or {}
    )

    ingredients = data.get(
        "ingredients",
        []
    )

    if isinstance(
        ingredients,
        str
    ):

        ingredients = (
            ingredients.split(",")
        )

    try:

        result = analyze_recipe_evolution(
            ingredients
        )

        return jsonify(
            sanitize_for_json(
                result
            )
        )

    except Exception as exc:

        app.logger.exception(
            "Evolution analysis failed"
        )

        return jsonify(
            {
                "error":
                    f"Evolution analysis failed: {exc}"
            }
        ), 500


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )