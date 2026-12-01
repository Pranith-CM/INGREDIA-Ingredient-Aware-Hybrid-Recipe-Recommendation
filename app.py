
import os
import json
import re

from flask import Flask, jsonify, request
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai


load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
)


from ml.recommender import (
    recommend_recipes,
    get_all_recipes,
    get_recipe_by_id,
    analyze_recipe_evolution,
    full_recipes,
    get_recipe_ingredient_list,
    canonicalize_phrase,
    unique_ingredients,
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
# AI CHATBOT
# =========================================================

@app.post("/api/chat")
def chat():
    if not gemini_client:
        return jsonify({
            "error": "Gemini API key is not configured."
        }), 503

    data = request.get_json(silent=True) or {}
    message = data.get("message", "")

    if not isinstance(message, str):
        return jsonify({
            "error": "Message must be text."
        }), 400

    message = message.strip()

    if not message or len(message) > 2000:
        return jsonify({
            "error": "Message must contain 1–2000 characters."
        }), 400

    history = data.get("history", [])

    if not isinstance(history, list):
        history = []

    contents = []

    for item in history[-10:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        text = item.get("content", item.get("text", ""))

        if (
            role in ("user", "model")
            and isinstance(text, str)
            and text.strip()
        ):
            contents.append({
                "role": role,
                "parts": [{"text": text[:2000]}]
            })

    # Extract ingredients explicitly mentioned by the user.
    ingredients = []

    try:
        extraction = gemini_client.models.generate_content(
            model="gemini-3.6-flash",
            contents=(
                "Extract ingredients the user explicitly says "
                "they have or want to use. Do not infer ingredients "
                "from dish names. Return a JSON array of strings. "
                "Return an empty array if none are specified.\n\n"
                f"User message: {message}"
            ),
            config={
                "temperature": 0,
                "max_output_tokens": 200,
                "response_mime_type": "application/json",
            },
        )

        raw = (extraction.text or "").strip()

        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = []

        if isinstance(parsed, list):
            ingredients = [
                item.strip()
                for item in parsed
                if isinstance(item, str) and item.strip()
            ][:20]

    except Exception:
        app.logger.exception("Ingredient extraction failed")
        ingredients = []

    if not ingredients:
        message_words = canonicalize_phrase(message).split()

        for ingredient in sorted(unique_ingredients, key=len, reverse=True):
            canonical = canonicalize_phrase(ingredient)
            if not canonical:
                continue

            pattern = (
                r"(?<!\w)"
                + re.escape(canonical)
                + r"(?!\w)"
            )

            if re.search(pattern, " ".join(message_words)):
                ingredients.append(canonical)

        ingredients = list(dict.fromkeys(ingredients))

    # Retrieve recipes from the complete dataset.
    matched_recipes = []

    try:
        from difflib import SequenceMatcher

        all_recipes = get_all_recipes()

        def normalize_recipe_text(value):
            value = str(value or "").lower()
            value = re.sub(r"[^a-z0-9\s]", " ", value)
            return " ".join(value.split())

        message_key = normalize_recipe_text(message)

        request_words = {
            "give", "me", "the", "a", "an", "recipe", "for",
            "please", "show", "make", "how", "to", "cook",
            "prepare", "want", "need", "tell", "about",
            "ingredients", "instructions", "steps", "can", "i"
        }

        query_key = " ".join(
            word for word in message_key.split()
            if word not in request_words
        )

        ranked_matches = []

        if query_key:
            for recipe in all_recipes:
                recipe_data = clean_recipe_payload(recipe)

                recipe_name = (
                    recipe_data.get("recipe_name")
                    or recipe_data.get("TranslatedRecipeName")
                    or recipe_data.get("name")
                    or ""
                )

                recipe_key = normalize_recipe_text(recipe_name)

                if not recipe_key:
                    continue

                if recipe_key in message_key:
                    score = 1.0
                else:
                    score = SequenceMatcher(
                        None, query_key, recipe_key
                    ).ratio()

                    query_tokens = set(query_key.split())
                    recipe_tokens = set(recipe_key.split())

                    if query_tokens and recipe_tokens:
                        overlap = (
                            len(query_tokens & recipe_tokens)
                            / len(recipe_tokens)
                        )
                        score = max(score, overlap * 0.9)

                if score >= 0.72:
                    ranked_matches.append((score, recipe_data))

        ranked_matches.sort(
            key=lambda item: item[0],
            reverse=True
        )

        if ranked_matches:
            best_score = ranked_matches[0][0]

            if best_score >= 0.72:
                matched_recipes = [
                    recipe
                    for score, recipe in ranked_matches[:3]
                    if score >= best_score - 0.10
                ]

        if not matched_recipes and ingredients:
            matched_recipes = recommend_recipes(
                ingredients,
                top_n=20,
            )

            matched_recipes = [
                clean_recipe_payload(recipe)
                for recipe in matched_recipes
            ]

    except Exception:
        app.logger.exception("Chatbot recipe retrieval failed")

    # Provide retrieved recipes to Gemini as context.
    contents.append({
        "role": "user",
        "parts": [{
            "text": (
                f"Current user message: {message}\n\n"
                f"Ingredients extracted: "
                f"{json.dumps(ingredients, ensure_ascii=False)}\n\n"
                f"Recipes retrieved from the INGREDIA dataset: "
                f"{json.dumps(matched_recipes, ensure_ascii=False, default=str)}\n\n"
                "Use retrieved recipes when relevant. Only claim "
                "a recipe came from the dataset if it appears in "
                "the retrieved results. If there are no results, "
                "you may offer an original AI-generated suggestion "
                "and clearly label it as such."
            )
        }]
    })

    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.6-flash",
            contents=contents,
            config={
                
"system_instruction": (
     "You are INGREDIA, a practical AI cooking assistant "
    "specializing in Indian cuisine and ingredient-based cooking. "

    "UNDERSTAND USER INTENT FIRST: "
    "Identify the ingredients the user has, the dish type they "
    "want, and any constraints expressed in the current message "
    "or relevant conversation history. If the user requests gravy, "
    "prioritize gravy, curry, or masala dishes. Do not recommend "
    "an unrelated dish merely because it contains the ingredients. "

    "INGREDIENT MATCHING: "
    "Prioritize retrieved dataset recipes that use all the "
    "ingredients the user explicitly supplied. Check the actual "
    "ingredient lists, not just recipe names. Prefer recipes that "
    "require fewer additional ingredients. Clearly mention "
    "important missing ingredients. Never claim that a recipe "
    "uses an ingredient unless its retrieved ingredient data "
    "supports that claim. "

    "DATASET INTEGRITY: "
    "Only call a recipe a verified INGREDIA dataset recipe if it "
    "appears in the retrieved dataset results. Preserve its exact "
    "dataset recipe name and do not invent dataset ingredients, "
    "instructions, or cooking times. If a retrieved recipe is "
    "not relevant to the requested dish type, do not present it "
    "as the best match. "

    "ORIGINAL RECIPES: "
    "If no suitable dataset recipe exists, say so honestly. "
    "You may then suggest an original AI-generated recipe, "
    "clearly labelled 'AI-generated suggestion — not a verified "
    "INGREDIA dataset recipe'. Give realistic ingredients and "
    "practical cooking steps. Distinguish ingredients the user "
    "already has from additional ingredients needed. "

    "PRACTICALITY: "
    "Do not assume the user has ingredients they have not "
    "mentioned. Use retrieved dataset ingredient lists to "
    "determine which additional ingredients a recipe requires. "
    "Explain what can realistically be made with the available "
    "ingredients and identify any additional ingredients needed. "
    "Ask one concise clarification only when necessary. "

    "Use the actual retrieved recipe names and data to guide "
    "your response. Be honest, specific, concise, and useful. "
    "Never fabricate dataset results."
),


                "temperature": 0.7,
                "max_output_tokens": 1400,
            },
        )

        reply = (response.text or "").strip()

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            app.logger.info(
                "Chatbot finish reason: %s",
                getattr(candidates[0], "finish_reason", "unknown")
            )

        usage = getattr(response, "usage_metadata", None)
        if usage:
            app.logger.info(
                "Chatbot output tokens: %s",
                getattr(usage, "candidates_token_count", "unknown")
            )

        if not reply:
            return jsonify({
                "error": "No response received. Please try again."
            }), 502

        return jsonify({"reply": reply})

    except Exception:
        app.logger.exception("Chatbot request failed")

        if matched_recipes:
            lines = [
                "Here are recipes retrieved from the INGREDIA dataset:\n"
            ]

            for index, recipe in enumerate(matched_recipes, start=1):
                name = (
                    recipe.get("recipe_name")
                    or recipe.get("TranslatedRecipeName")
                    or recipe.get("name")
                    or "Untitled recipe"
                )

                ingredients_data = (
                    recipe.get("TranslatedIngredients")
                    or recipe.get("Cleaned-Ingredients")
                    or recipe.get("ingredients")
                    or recipe.get("IngredientList")
                    or ""
                )

                instructions = (
                    recipe.get("TranslatedInstructions")
                    or recipe.get("Instructions")
                    or recipe.get("instructions")
                    or ""
                )

                lines.append(f"{index}. {name}")

                if ingredients_data:
                    if isinstance(ingredients_data, str):
                        try:
                            parsed_ingredients = json.loads(ingredients_data)
                            if isinstance(parsed_ingredients, list):
                                ingredients_data = parsed_ingredients
                        except (json.JSONDecodeError, TypeError):
                            pass

                    if isinstance(ingredients_data, (list, tuple)):
                        lines.append("Ingredients:")
                        lines.extend(
                            f"  • {ingredient}"
                            for ingredient in ingredients_data
                        )
                    else:
                        lines.append(f"Ingredients: {ingredients_data}")

                if instructions:
                    lines.append("\nInstructions:")
                    formatted_instructions = re.sub(
                        r"(?<=[.!?])\s+(?=[A-Z])",
                        "\n",
                        str(instructions).strip()
                    )
                    lines.append(formatted_instructions)

                lines.append("")

            return jsonify({
                "reply": "\n".join(lines),
                "source": "dataset_fallback"
            })

        return jsonify({
            "reply": (
                "The AI service is unavailable, and I couldn't retrieve "
                "matching recipes from the dataset. Please try again."
            ),
            "source": "dataset_fallback",
            "recipes": []
        }), 200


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