from flask import Flask, jsonify, request
from flask_cors import CORS

from ml.recommender import (
    recommend_recipes,
    get_all_recipes,
    get_recipe_by_id,
    analyze_recipe_evolution,
    full_recipes,
    get_recipe_ingredient_list,
    canonicalize_phrase,
)


app = Flask(__name__)
CORS(app)


# =========================================================
# JSON HELPERS
# =========================================================

def clean_json_value(value):
    if value is None:
        return None

    try:
        if hasattr(value, "item"):
            value = value.item()
    except Exception:
        pass

    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except Exception:
        pass

    return value


def clean_recipe_payload(recipe):
    if recipe is None:
        return None

    cleaned = {}

    for key, value in recipe.items():

        if isinstance(value, list):
            cleaned[key] = [
                clean_json_value(item)
                for item in value
            ]

        elif isinstance(value, dict):
            cleaned[key] = {
                child_key: clean_json_value(
                    child_value
                )
                for child_key, child_value
                in value.items()
            }

        else:
            cleaned[key] = clean_json_value(
                value
            )

    return cleaned


# =========================================================
# HEALTH
# =========================================================

@app.get("/")
def home():
    return jsonify({
        "status": "ok",
        "service":
            "Intelligent Recipe Recommendation API",
        "recipes":
            len(full_recipes),
    })


# =========================================================
# RECOMMENDATION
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
        20
    )

    if isinstance(
        ingredients,
        str
    ):
        ingredients = [
            item.strip()
            for item in ingredients.split(
                ","
            )
            if item.strip()
        ]

    if (
        not isinstance(
            ingredients,
            list
        )
        or not ingredients
    ):
        return jsonify({
            "error":
                "Add at least one ingredient."
        }), 400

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
        top_k = 20

    try:

        recipes = recommend_recipes(
            ingredients,
            top_n=top_k
        )

        recipes = [
            clean_recipe_payload(
                recipe
            )
            for recipe
            in recipes
        ]

        return jsonify({
            "recipes":
                recipes,

            "count":
                len(recipes),
        })

    except Exception as exc:

        app.logger.exception(
            "Recommendation failed"
        )

        return jsonify({
            "error":
                str(exc)
        }), 500


# =========================================================
# RECIPE LIBRARY
#
# IMPORTANT:
# - Uses the SAME complete dataset
#   used by the recommender.
# - Server-side pagination.
# - Server-side recipe-name search.
# - Does NOT load all recipes into
#   the browser.
# =========================================================

@app.get("/api/recipes")
def recipes():

    search = (
        request.args.get(
            "search",
            ""
        )
        .strip()
        .lower()
    )

    try:
        page = max(
            1,
            int(
                request.args.get(
                    "page",
                    1
                )
            )
        )
    except (
        TypeError,
        ValueError
    ):
        page = 1

    try:
        limit = max(
            1,
            min(
                int(
                    request.args.get(
                        "limit",
                        40
                    )
                ),
                100
            )
        )
    except (
        TypeError,
        ValueError
    ):
        limit = 40

    all_recipes = (
        get_all_recipes()
    )

    # -----------------------------------------------------
    # LIBRARY SEARCH = RECIPE / DISH NAME ONLY
    #
    # Ingredient searches belong to the
    # Ingredient Intelligence feature.
    # -----------------------------------------------------

    if search:

        filtered = []

        for recipe in all_recipes:

            name = str(
                recipe.get(
                    "recipe_name",
                    ""
                )
            ).lower()

            if search in name:
                filtered.append(
                    recipe
                )

        all_recipes = filtered

    total = len(
        all_recipes
    )

    pages = max(
        1,
        (
            total + limit - 1
        ) // limit
    )

    page = min(
        page,
        pages
    )

    start = (
        page - 1
    ) * limit

    end = (
        start + limit
    )

    page_recipes = (
        all_recipes[
            start:end
        ]
    )

    return jsonify({

        "recipes": [
            clean_recipe_payload(
                recipe
            )
            for recipe
            in page_recipes
        ],

        "total":
            total,

        "page":
            page,

        "limit":
            limit,

        "pages":
            pages,
    })


# =========================================================
# RECIPE DETAIL
# =========================================================

@app.get(
    "/api/recipes/<int:recipe_id>"
)
def recipe_detail(
    recipe_id
):

    recipe = get_recipe_by_id(
        recipe_id
    )

    if recipe is None:

        return jsonify({
            "error":
                "Recipe not found."
        }), 404

    return jsonify({
        "recipe":
            clean_recipe_payload(
                recipe
            )
    })


# =========================================================
# INGREDIENT INTELLIGENCE
# =========================================================

@app.get(
    "/api/ingredient-intelligence"
)
def ingredient_intelligence():

    ingredient = (
        request.args.get(
            "ingredient",
            ""
        )
        .strip()
    )

    if not ingredient:

        return jsonify({
            "error":
                "Enter an ingredient."
        }), 400

    requested = (
        canonicalize_phrase(
            ingredient
        )
    )

    if not requested:

        return jsonify({
            "error":
                "Invalid ingredient."
        }), 400

    matching_recipes = []

    associated_counts = {}

    cuisine_counts = {}

    ingredient_counts = []

    for index in range(
        len(full_recipes)
    ):

        recipe = (
            full_recipes.iloc[index]
        )

        recipe_ingredients = (
            get_recipe_ingredient_list(
                recipe
            )
        )

        canonical_recipe_ingredients = [
            canonicalize_phrase(
                item
            )
            for item
            in recipe_ingredients
        ]

        if requested not in (
            canonical_recipe_ingredients
        ):
            continue

        matching_recipes.append(
            index
        )

        ingredient_counts.append(
            len(
                recipe_ingredients
            )
        )

        cuisine = str(
            recipe.get(
                "Cuisine",
                "Unknown"
            )
        ).strip()

        if not cuisine:
            cuisine = "Unknown"

        cuisine_counts[
            cuisine
        ] = (
            cuisine_counts.get(
                cuisine,
                0
            ) + 1
        )

        seen_in_recipe = set()

        for item in (
            recipe_ingredients
        ):

            canonical = (
                canonicalize_phrase(
                    item
                )
            )

            if not canonical:
                continue

            if canonical == requested:
                continue

            if canonical in seen_in_recipe:
                continue

            seen_in_recipe.add(
                canonical
            )

            associated_counts[
                item
            ] = (
                associated_counts.get(
                    item,
                    0
                ) + 1
            )

    recipe_count = len(
        matching_recipes
    )

    total_recipes = len(
        full_recipes
    )

    percentage = (
        (
            recipe_count
            / total_recipes
        )
        * 100
        if total_recipes
        else 0
    )

    average_ingredient_count = (
        sum(
            ingredient_counts
        )
        / len(
            ingredient_counts
        )
        if ingredient_counts
        else 0
    )

    cuisine_distribution = [
        {
            "cuisine":
                cuisine,

            "count":
                count,

            "percentage":
                round(
                    (
                        count
                        / recipe_count
                    )
                    * 100,
                    2
                )
                if recipe_count
                else 0,
        }
        for cuisine, count
        in sorted(
            cuisine_counts.items(),
            key=lambda item: (
                -item[1],
                item[0]
            )
        )
    ]

    associated_ingredients = [
        {
            "ingredient":
                item,

            "count":
                count,

            "percentage":
                round(
                    (
                        count
                        / recipe_count
                    )
                    * 100,
                    2
                )
                if recipe_count
                else 0,
        }
        for item, count
        in sorted(
            associated_counts.items(),
            key=lambda item: (
                -item[1],
                item[0]
            )
        )[:30]
    ]

    return jsonify({

        "ingredient":
            ingredient,

        "normalized_ingredient":
            requested,

        "recipe_count":
            recipe_count,

        "total_dataset_recipes":
            total_recipes,

        "percentage":
            round(
                percentage,
                2
            ),

        "cuisine_count":
            len(
                cuisine_counts
            ),

        "average_ingredient_count":
            round(
                average_ingredient_count,
                2
            ),

        "cuisine_distribution":
            cuisine_distribution,

        "associated_ingredients":
            associated_ingredients,
    })


# =========================================================
# EVOLUTION / COUNTERFACTUAL ANALYSIS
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

        ingredients = [
            item.strip()
            for item in ingredients.split(
                ","
            )
            if item.strip()
        ]

    try:

        result = (
            analyze_recipe_evolution(
                ingredients
            )
        )

        return jsonify(
            clean_recipe_payload(
                result
            )
        )

    except Exception as exc:

        app.logger.exception(
            "Evolution analysis failed"
        )

        return jsonify({
            "error":
                str(exc)
        }), 500


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    print(
        "\nStarting Recipe Recommendation API..."
    )

    print(
        f"Application recipes: {len(full_recipes)}"
    )

    print(
        "API: http://127.0.0.1:5000"
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )