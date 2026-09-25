import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Check,
  ChefHat,
  Clock3,
  FlaskConical,
  LoaderCircle,
  Moon,
  Plus,
  Search,
  Sparkles,
  Sun,
  X,
} from "lucide-react";
import "./App.css";

const API_BASE = "http://127.0.0.1:5000";

const RECOMMENDATION_LIMIT = 20;
const LIBRARY_PAGE_SIZE = 40;

function normalizeRecipe(
  recipe,
  fallbackId = null
) {
  return {
    id:
      recipe?.id ??
      fallbackId,

    recipeName:
      recipe?.recipe_name ??
      recipe?.recipeName ??
      recipe?.name ??
      "Untitled Recipe",

    cuisine:
      recipe?.cuisine ??
      "Cuisine not specified",

    time:
      recipe?.time ??
      recipe?.total_time ??
      recipe?.totalTime ??
      null,

    url:
      recipe?.url ??
      "",

    ingredients:
      Array.isArray(
        recipe?.ingredients
      )
        ? recipe.ingredients
        : [],

    instructions:
      recipe?.instructions ??
      "",

    processedIngredients:
      recipe?.processed_ingredients ??
      recipe?.processedIngredients ??
      "",

    explanation:
      recipe?.explanation ??
      "",

    matchedIngredients:
      Array.isArray(
        recipe?.matched_ingredients
      )
        ? recipe.matched_ingredients
        : Array.isArray(
              recipe?.matchedIngredients
            )
          ? recipe.matchedIngredients
          : [],

    missingIngredients:
      Array.isArray(
        recipe?.missing_ingredients
      )
        ? recipe.missing_ingredients
        : Array.isArray(
              recipe?.missingIngredients
            )
          ? recipe.missingIngredients
          : [],

    substitutions:
      Array.isArray(
        recipe?.substitutions
      )
        ? recipe.substitutions
        : [],

    substitutionCount:
      typeof recipe?.substitution_count ===
      "number"
        ? recipe.substitution_count
        : 0,

    coverage:
      typeof recipe?.coverage ===
      "number"
        ? recipe.coverage
        : null,

    feasibility:
      typeof recipe?.feasibility ===
      "number"
        ? recipe.feasibility
        : typeof recipe?.feasibility_score ===
            "number"
          ? recipe.feasibility_score
          : null,

    semantic:
      typeof recipe?.semantic ===
      "number"
        ? recipe.semantic
        : typeof recipe?.semantic_similarity ===
            "number"
          ? recipe.semantic_similarity
          : null,

    process:
      typeof recipe?.process ===
      "number"
        ? recipe.process
        : typeof recipe?.process_score ===
            "number"
          ? recipe.process_score
          : null,

    importance:
      typeof recipe?.importance_score ===
      "number"
        ? recipe.importance_score
        : typeof recipe?.importance ===
            "number"
          ? recipe.importance
          : null,

    combined:
      typeof recipe?.combined_similarity ===
      "number"
        ? recipe.combined_similarity
        : null,

    tfidf:
      typeof recipe?.tfidf_similarity ===
      "number"
        ? recipe.tfidf_similarity
        : null,

    ingredientIntelligence:
      Array.isArray(
        recipe?.ingredient_intelligence
      )
        ? recipe.ingredient_intelligence
        : [],

    whyThisRecipe:
      recipe?.why_this_recipe ??
      "",

    ingredientRoles:
      recipe?.ingredient_roles ??
      {},

    ingredientCount:
      recipe?.ingredient_count ??
      recipe?.ingredientCount ??
      null,
  };
}

function scoreLabel(value) {
  if (typeof value !== "number") {
    return "Available";
  }

  if (value >= 0.8) {
    return "Strong";
  }

  if (value >= 0.6) {
    return "Good";
  }

  if (value >= 0.4) {
    return "Moderate";
  }

  return "Limited";
}

function scorePercent(value) {
  if (typeof value !== "number") {
    return null;
  }

  return Math.round(
    Math.max(
      0,
      Math.min(1, value)
    ) * 100
  );
}

function App() {
  const [view, setView] =
    useState("home");

  const [
    ingredients,
    setIngredients,
  ] = useState([]);

  const [input, setInput] =
    useState("");

  const [
    results,
    setResults,
  ] = useState([]);

  const [
    selectedRecipe,
    setSelectedRecipe,
  ] = useState(null);

  /*
   * =====================================================
   * LIBRARY
   * =====================================================
   */

  const [
    library,
    setLibrary,
  ] = useState([]);

  const [
    librarySearch,
    setLibrarySearch,
  ] = useState("");

  const [
    libraryPage,
    setLibraryPage,
  ] = useState(1);

  const [
    libraryPages,
    setLibraryPages,
  ] = useState(1);

  const [
    libraryTotal,
    setLibraryTotal,
  ] = useState(0);

  /*
   * =====================================================
   * INGREDIENT INTELLIGENCE
   * =====================================================
   */

  const [
    intelligenceQuery,
    setIntelligenceQuery,
  ] = useState("");

  const [
    intelligence,
    setIntelligence,
  ] = useState(null);

  const [
    intelligenceLoading,
    setIntelligenceLoading,
  ] = useState(false);

  const [
    intelligenceSearched,
    setIntelligenceSearched,
  ] = useState(false);

  /*
   * =====================================================
   * GENERAL STATE
   * =====================================================
   */

  const [
    loading,
    setLoading,
  ] = useState(false);

  const [
    libraryLoading,
    setLibraryLoading,
  ] = useState(false);

  const [
    error,
    setError,
  ] = useState("");

  const [
    detailOrigin,
    setDetailOrigin,
  ] = useState("results");

  const [
    darkMode,
    setDarkMode,
  ] = useState(() => {
    return (
      localStorage.getItem(
        "recipe-theme"
      ) === "dark"
    );
  });

  useEffect(() => {
    document.documentElement.classList.toggle(
      "dark-mode",
      darkMode
    );

    localStorage.setItem(
      "recipe-theme",
      darkMode
        ? "dark"
        : "light"
    );
  }, [darkMode]);

  /*
   * =====================================================
   * INGREDIENT INPUT
   * =====================================================
   */

  function addIngredient(
    value = input
  ) {
    const cleaned = String(value)
      .trim()
      .replace(/\s+/g, " ");

    if (!cleaned) {
      return;
    }

    const exists =
      ingredients.some(
        (ingredient) =>
          ingredient.toLowerCase() ===
          cleaned.toLowerCase()
      );

    if (!exists) {
      setIngredients(
        (current) => [
          ...current,
          cleaned,
        ]
      );
    }

    setInput("");
    setError("");
  }

  function removeIngredient(
    ingredientToRemove
  ) {
    setIngredients(
      (current) =>
        current.filter(
          (ingredient) =>
            ingredient !==
            ingredientToRemove
        )
    );
  }

  function handleInputKeyDown(
    event
  ) {
    if (event.key === "Enter") {
      event.preventDefault();
      addIngredient();
    }
  }

  /*
   * =====================================================
   * DISCOVER
   * =====================================================
   */

  async function findRecipes() {
    if (
      ingredients.length === 0
    ) {
      setError(
        "Add at least one ingredient to find recipes."
      );
      return;
    }

    setLoading(true);
    setError("");

    try {
      const response =
        await fetch(
          `${API_BASE}/api/recommend`,
          {
            method: "POST",
            headers: {
              "Content-Type":
                "application/json",
            },
            body: JSON.stringify(
              {
                ingredients,
                top_k:
                  RECOMMENDATION_LIMIT,
              }
            ),
          }
        );

      const data =
        await response.json();

      if (!response.ok) {
        throw new Error(
          data?.error ||
            "Unable to find recipes."
        );
      }

      const recipes =
        Array.isArray(
          data?.recipes
        )
          ? data.recipes.map(
              (recipe) =>
                normalizeRecipe(
                  recipe
                )
            )
          : [];

      setResults(recipes);
      setView("results");

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });
    } catch (err) {
      console.error(err);

      setError(
        err.message ||
          "Unable to connect to the recommendation server."
      );
    } finally {
      setLoading(false);
    }
  }

  /*
   * =====================================================
   * LIBRARY
   *
   * IMPORTANT:
   * Search happens on the SERVER.
   * We do NOT load all 5938 recipes
   * into React.
   *
   * Search is recipe-name based.
   * Ingredient analysis belongs to
   * Ingredient Intelligence.
   * =====================================================
   */

  async function loadLibrary(
    page = 1,
    searchValue = librarySearch
  ) {
    setLibraryLoading(true);
    setError("");

    try {
      const params =
        new URLSearchParams();

      params.set(
        "page",
        String(page)
      );

      params.set(
        "limit",
        String(
          LIBRARY_PAGE_SIZE
        )
      );

      const cleanedSearch =
        String(
          searchValue || ""
        ).trim();

      if (cleanedSearch) {
        params.set(
          "search",
          cleanedSearch
        );
      }

      const response =
        await fetch(
          `${API_BASE}/api/recipes?${params.toString()}`
        );

      const data =
        await response.json();

      if (!response.ok) {
        throw new Error(
          data?.error ||
            "Unable to load recipes."
        );
      }

      const recipes =
        Array.isArray(
          data?.recipes
        )
          ? data.recipes.map(
              (recipe) =>
                normalizeRecipe(
                  recipe
                )
            )
          : [];

      setLibrary(
        recipes
      );

      setLibraryTotal(
        typeof data?.total ===
          "number"
          ? data.total
          : recipes.length
      );

      setLibraryPage(
        typeof data?.page ===
          "number"
          ? data.page
          : page
      );

      setLibraryPages(
        typeof data?.pages ===
          "number"
          ? data.pages
          : 1
      );

      setView("library");

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });
    } catch (err) {
      console.error(err);

      setError(
        err.message ||
          "Unable to load the recipe library."
      );
    } finally {
      setLibraryLoading(false);
    }
  }

  function handleLibrarySearchKeyDown(
    event
  ) {
    if (event.key === "Enter") {
      event.preventDefault();

      loadLibrary(
        1,
        librarySearch
      );
    }
  }

  /*
   * =====================================================
   * INGREDIENT INTELLIGENCE
   * =====================================================
   */

  async function searchIngredientIntelligence(
    value = intelligenceQuery
  ) {
    const cleaned =
      String(value || "")
        .trim();

    if (!cleaned) {
      setError(
        "Enter an ingredient to analyze."
      );
      return;
    }

    setIntelligenceLoading(
      true
    );

    setError("");
    setIntelligenceSearched(
      true
    );

    try {
      const params =
        new URLSearchParams();

      params.set(
        "ingredient",
        cleaned
      );

      const response =
        await fetch(
          `${API_BASE}/api/ingredient-intelligence?${params.toString()}`
        );

      const data =
        await response.json();

      if (!response.ok) {
        throw new Error(
          data?.error ||
            "Unable to analyze this ingredient."
        );
      }

      setIntelligence(data);

      setView(
        "intelligence"
      );

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });
    } catch (err) {
      console.error(err);

      setError(
        err.message ||
          "Unable to analyze the ingredient."
      );
    } finally {
      setIntelligenceLoading(
        false
      );
    }
  }

  function handleIntelligenceKeyDown(
    event
  ) {
    if (event.key === "Enter") {
      event.preventDefault();

      searchIngredientIntelligence();
    }
  }

  /*
   * =====================================================
   * DETAIL
   * =====================================================
   */

  async function openRecipe(
    recipe,
    from
  ) {
    setDetailOrigin(from);
    setError("");

    if (
      recipe?.id === null ||
      recipe?.id === undefined
    ) {
      setError(
        "This recipe does not have a valid recipe ID."
      );
      return;
    }

    /*
     * Preserve recommendation metadata.
     *
     * The detail endpoint supplies the
     * recipe itself, while the Discover
     * result contains recommendation
     * metadata.
     *
     * Merge them instead of throwing
     * away the recommendation object.
     */

    try {
      const response =
        await fetch(
          `${API_BASE}/api/recipes/${recipe.id}`
        );

      const data =
        await response.json();

      if (
        !response.ok ||
        !data?.recipe
      ) {
        throw new Error(
          data?.error ||
            "Unable to load the selected recipe."
        );
      }

      const detail =
        normalizeRecipe(
          data.recipe,
          recipe.id
        );

      const recommendation =
        normalizeRecipe(
          recipe,
          recipe.id
        );

      const merged =
        normalizeRecipe({
          ...detail,

          ...recommendation,

          id:
            recommendation.id ??
            detail.id,

          recipe_name:
            detail.recipeName ||
            recommendation.recipeName,

          cuisine:
            detail.cuisine ||
            recommendation.cuisine,

          time:
            detail.time ??
            recommendation.time,

          url:
            detail.url ||
            recommendation.url,

          ingredients:
            detail.ingredients
              .length > 0
              ? detail.ingredients
              : recommendation.ingredients,

          instructions:
            detail.instructions ||
            recommendation.instructions,

          processed_ingredients:
            detail.processedIngredients ||
            recommendation.processedIngredients,

          matched_ingredients:
            recommendation.matchedIngredients,

          missing_ingredients:
            recommendation.missingIngredients,

          substitutions:
            recommendation.substitutions,

          substitution_count:
            recommendation.substitutionCount,

          coverage:
            recommendation.coverage,

          feasibility:
            recommendation.feasibility,

          semantic:
            recommendation.semantic,

          process:
            recommendation.process,

          importance_score:
            recommendation.importance,

          combined_similarity:
            recommendation.combined,

          tfidf_similarity:
            recommendation.tfidf,

          ingredient_intelligence:
            recommendation.ingredientIntelligence,

          why_this_recipe:
            recommendation.whyThisRecipe,
        });

      setSelectedRecipe(
        merged
      );

      setView("detail");

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });
    } catch (err) {
      console.error(err);

      /*
       * The recommendation card itself
       * remains usable even if the detail
       * request fails.
       */

      setSelectedRecipe(
        normalizeRecipe(
          recipe
        )
      );

      setView("detail");

      setError(
        err.message ||
          "Unable to load the selected recipe."
      );

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });
    }
  }

  /*
   * =====================================================
   * RESET
   * =====================================================
   */

  function resetSearch() {
    setIngredients([]);
    setResults([]);
    setInput("");
    setError("");
    setSelectedRecipe(null);

    setView("home");

    window.scrollTo({
      top: 0,
      behavior: "smooth",
    });
  }

  function goBackFromDetail() {
    setSelectedRecipe(null);

    setView(
      detailOrigin
    );

    window.scrollTo({
      top: 0,
      behavior: "smooth",
    });
  }

  /*
   * =====================================================
   * RENDER
   * =====================================================
   */

  return (
    <div className="app-shell">
      <header className="site-header">
        <button
          className="brand"
          onClick={
            resetSearch
          }
        >
          <span className="brand-mark">
            <ChefHat
              size={21}
              strokeWidth={1.8}
            />
          </span>

          <span>Recipe</span>
          <strong>
            Generator
          </strong>
        </button>

        <nav className="main-nav">
          <button
            className={
              view === "home" ||
              view === "results"
                ? "nav-link active"
                : "nav-link"
            }
            onClick={
              resetSearch
            }
          >
            Discover
          </button>

          <button
            className={
              view ===
              "intelligence"
                ? "nav-link active"
                : "nav-link"
            }
            onClick={() => {
              setView(
                "intelligence"
              );
              setError("");

              window.scrollTo({
                top: 0,
                behavior: "smooth",
              });
            }}
          >
            Ingredient Intelligence
          </button>

          <button
            className={
              view ===
              "library"
                ? "nav-link active"
                : "nav-link"
            }
            onClick={() =>
              loadLibrary(
                1,
                ""
              )
            }
          >
            Recipes
          </button>

          <button
            className="theme-toggle"
            onClick={() =>
              setDarkMode(
                (current) =>
                  !current
              )
            }
            aria-label={
              darkMode
                ? "Switch to light mode"
                : "Switch to dark mode"
            }
            title={
              darkMode
                ? "Light mode"
                : "Dark mode"
            }
          >
            {darkMode ? (
              <Sun size={18} />
            ) : (
              <Moon size={18} />
            )}
          </button>
        </nav>
      </header>

      <main className="page-content">
        {error && (
          <div className="error-banner">
            <span>
              {error}
            </span>

            <button
              onClick={() =>
                setError("")
              }
              aria-label="Close error"
            >
              <X size={17} />
            </button>
          </div>
        )}

        {view === "home" && (
          <HomeView
            ingredients={
              ingredients
            }
            input={input}
            setInput={
              setInput
            }
            addIngredient={
              addIngredient
            }
            removeIngredient={
              removeIngredient
            }
            handleInputKeyDown={
              handleInputKeyDown
            }
            findRecipes={
              findRecipes
            }
            loading={loading}
          />
        )}

        {view === "results" && (
          <ResultsView
            ingredients={
              ingredients
            }
            results={results}
            onBack={() =>
              setView("home")
            }
            onRecipeClick={(
              recipe
            ) =>
              openRecipe(
                recipe,
                "results"
              )
            }
            onNewSearch={
              resetSearch
            }
          />
        )}

        {view ===
          "intelligence" && (
          <IngredientIntelligenceView
            query={
              intelligenceQuery
            }
            setQuery={
              setIntelligenceQuery
            }
            intelligence={
              intelligence
            }
            searched={
              intelligenceSearched
            }
            loading={
              intelligenceLoading
            }
            onSearch={
              searchIngredientIntelligence
            }
            onKeyDown={
              handleIntelligenceKeyDown
            }
          />
        )}

        {view === "library" && (
          <LibraryView
            recipes={
              library
            }
            total={
              libraryTotal
            }
            page={
              libraryPage
            }
            pages={
              libraryPages
            }
            search={
              librarySearch
            }
            setSearch={
              setLibrarySearch
            }
            loading={
              libraryLoading
            }
            onSearch={() =>
              loadLibrary(
                1,
                librarySearch
              )
            }
            onKeyDown={
              handleLibrarySearchKeyDown
            }
            onPageChange={(
              nextPage
            ) =>
              loadLibrary(
                nextPage,
                librarySearch
              )
            }
            onRecipeClick={(
              recipe
            ) =>
              openRecipe(
                recipe,
                "library"
              )
            }
          />
        )}

        {view === "detail" &&
          selectedRecipe && (
            <RecipeDetailView
              recipe={
                selectedRecipe
              }
              onBack={
                goBackFromDetail
              }
            />
          )}
      </main>

      <footer className="site-footer">
        <span>
          Intelligent Recipe
          Recommendation
        </span>

        <span>
          © 2026
        </span>
      </footer>
    </div>
  );
}


/* =========================================================
   HOME
========================================================= */

function HomeView({
  ingredients,
  input,
  setInput,
  addIngredient,
  removeIngredient,
  handleInputKeyDown,
  findRecipes,
  loading,
}) {
  return (
    <section className="home-section">
      <div className="home-copy">
        <div className="eyebrow">
          <Sparkles
            size={15}
          />
          Intelligent recipe
          discovery
        </div>

        <h1>
          Cook with
          <br />
          <em>
            what you have.
          </em>
        </h1>

        <p>
          Add the ingredients
          available in your
          kitchen and discover
          recipes ranked around
          ingredient fit, recipe
          feasibility, and
          semantic compatibility.
        </p>
      </div>

      <div className="ingredient-panel">
        <div className="panel-label">
          YOUR INGREDIENTS
        </div>

        <div className="ingredient-input-row">
          <input
            type="text"
            value={input}
            onChange={(event) =>
              setInput(
                event.target.value
              )
            }
            onKeyDown={
              handleInputKeyDown
            }
            placeholder="Add an ingredient..."
            aria-label="Ingredient"
          />

          <button
            className="add-button"
            onClick={() =>
              addIngredient()
            }
            aria-label="Add ingredient"
          >
            <Plus size={21} />
          </button>
        </div>

        <div
          className={
            ingredients.length >
            0
              ? "ingredient-list filled"
              : "ingredient-list"
          }
        >
          {ingredients.length ===
          0 ? (
            <span className="empty-ingredients">
              Start by adding
              what's in your
              kitchen
            </span>
          ) : (
            ingredients.map(
              (ingredient) => (
                <span
                  className="ingredient-chip"
                  key={ingredient}
                >
                  {ingredient}

                  <button
                    onClick={() =>
                      removeIngredient(
                        ingredient
                      )
                    }
                    aria-label={`Remove ${ingredient}`}
                  >
                    <X size={15} />
                  </button>
                </span>
              )
            )
          )}
        </div>

        <button
          className="primary-button"
          disabled={
            ingredients.length ===
              0 ||
            loading
          }
          onClick={
            findRecipes
          }
        >
          {loading ? (
            <>
              <LoaderCircle
                className="spin"
                size={19}
              />
              Finding recipes...
            </>
          ) : (
            <>
              Find Recipes
              <ArrowRight
                size={19}
              />
            </>
          )}
        </button>

        <div className="input-hint">
          Press Enter after
          each ingredient
        </div>
      </div>

      <div className="home-research-strip">
        <div>
          <FlaskConical
            size={17}
          />
          <span>
            ML-ranked
            recommendations
          </span>
        </div>

        <div>
          <Check size={17} />
          <span>
            Ingredient-aware
            matching
          </span>
        </div>

        <div>
          <ChefHat size={17} />
          <span>
            Feasibility-focused
            results
          </span>
        </div>
      </div>
    </section>
  );
}


/* =========================================================
   RESULTS
========================================================= */

function ResultsView({
  ingredients,
  results,
  onBack,
  onRecipeClick,
  onNewSearch,
}) {
  return (
    <section className="results-section">
      <div className="section-top">
        <button
          className="back-button"
          onClick={onBack}
        >
          <ArrowLeft
            size={18}
          />
          Change ingredients
        </button>

        <button
          className="text-button"
          onClick={
            onNewSearch
          }
        >
          New search
        </button>
      </div>

      <div className="results-heading">
        <div>
          <div className="eyebrow">
            <Sparkles
              size={14}
            />
            YOUR
            RECOMMENDATIONS
          </div>

          <h2>
            Recipes for your
            kitchen.
          </h2>

          <p className="ranking-description">
            Ranked using
            ingredient
            compatibility,
            semantic similarity,
            cooking-process
            signals, and recipe
            feasibility.
          </p>
        </div>

        <div className="search-summary">
          {ingredients.map(
            (ingredient) => (
              <span
                key={
                  ingredient
                }
              >
                {ingredient}
              </span>
            )
          )}
        </div>
      </div>

      {results.length ===
      0 ? (
        <div className="empty-state">
          <ChefHat
            size={34}
          />

          <h3>
            No recipes found
          </h3>

          <p>
            Try adding a
            different
            ingredient
            combination.
          </p>
        </div>
      ) : (
        <div className="recipe-grid">
          {results.map(
            (
              recipe,
              index
            ) => (
              <RecipeCard
                key={`${recipe.recipeName}-${recipe.id ?? index}`}
                recipe={recipe}
                onClick={() =>
                  onRecipeClick(
                    recipe
                  )
                }
              />
            )
          )}
        </div>
      )}
    </section>
  );
}


/* =========================================================
   RECIPE CARD
========================================================= */

function RecipeCard({
  recipe,
  onClick,
}) {
  const coverage =
    scorePercent(
      recipe.coverage
    );

  return (
    <article className="recipe-card">
      <button
        className="recipe-card-click"
        onClick={onClick}
        type="button"
      >
        <div className="recipe-card-body">
          <div className="recipe-meta">
            <span>
              {recipe.cuisine}
            </span>

            {recipe.time !==
              null &&
              recipe.time !==
                undefined && (
                <>
                  <span className="meta-dot">
                    •
                  </span>

                  <span className="time-meta">
                    <Clock3
                      size={14}
                    />
                    {recipe.time}{" "}
                    min
                  </span>
                </>
              )}
          </div>

          <h3>
            {
              recipe.recipeName
            }
          </h3>

          <div className="why-recipe">
            <div className="why-title">
              INGREDIENT FIT
            </div>

            <div className="why-row">
              <span>
                Requested
                ingredients
                matched
              </span>

              <strong>
                {coverage !==
                null
                  ? `${coverage}%`
                  : "—"}
              </strong>
            </div>

            {coverage !==
              null && (
              <div className="why-bar">
                <span
                  style={{
                    width: `${coverage}%`,
                  }}
                />
              </div>
            )}
          </div>

          {recipe
            .matchedIngredients
            .length >
            0 && (
            <div className="matched-line">
              <Check
                size={15}
              />

              {recipe.matchedIngredients.join(
                ", "
              )}
            </div>
          )}

          {recipe
            .substitutions
            .length >
            0 && (
            <div className="matched-line">
              <Sparkles
                size={15}
              />

              {
                recipe
                  .substitutions
                  .length
              }{" "}
              substitution
              {recipe
                .substitutions
                .length !==
              1
                ? "s"
                : ""}{" "}
              used
            </div>
          )}

          {recipe
            .missingIngredients
            .length >
            0 && (
            <div className="missing-line">
              <span>
                Still needed:
              </span>{" "}
              {recipe.missingIngredients
                .slice(
                  0,
                  3
                )
                .join(", ")}
              {recipe
                .missingIngredients
                .length >
              3
                ? "..."
                : ""}
            </div>
          )}

          <div className="card-link">
            Open recipe
            <ArrowRight
              size={17}
            />
          </div>
        </div>
      </button>
    </article>
  );
}


/* =========================================================
   INGREDIENT INTELLIGENCE
========================================================= */

function IngredientIntelligenceView({
  query,
  setQuery,
  intelligence,
  searched,
  loading,
  onSearch,
  onKeyDown,
}) {
  return (
    <section className="library-section">
      <div className="library-heading">
        <div>
          <div className="eyebrow">
            <FlaskConical
              size={15}
            />
            DATASET ANALYSIS
          </div>

          <h2>
            Ingredient Intelligence.
          </h2>

          <p>
            Explore how an ingredient
            behaves across the recipe
            dataset.
          </p>
        </div>
      </div>

      <div className="library-search">
        <Search size={20} />

        <input
          value={query}
          onChange={(event) =>
            setQuery(
              event.target.value
            )
          }
          onKeyDown={onKeyDown}
          placeholder="Search an ingredient..."
          aria-label="Search ingredient"
        />

        {query && (
          <button
            type="button"
            onClick={() => {
              setQuery("");
            }}
            aria-label="Clear ingredient"
          >
            <X size={18} />
          </button>
        )}
      </div>

      <button
        className="primary-button"
        type="button"
        disabled={
          loading ||
          !query.trim()
        }
        onClick={() =>
          onSearch()
        }
      >
        {loading ? (
          <>
            <LoaderCircle
              className="spin"
              size={19}
            />
            Analyzing...
          </>
        ) : (
          <>
            Analyze ingredient
            <ArrowRight
              size={19}
            />
          </>
        )}
      </button>

      {!searched && (
        <div className="empty-state">
          <FlaskConical
            size={34}
          />

          <h3>
            Search an ingredient
          </h3>

          <p>
            Try rice, eggs, onion,
            cheese, tomato, or any
            other ingredient in the
            dataset.
          </p>
        </div>
      )}

      {searched &&
        !loading &&
        !intelligence && (
          <div className="empty-state">
            <Search
              size={34}
            />

            <h3>
              Ingredient not found
            </h3>

            <p>
              Try another ingredient
              from the recipe dataset.
            </p>
          </div>
        )}

      {intelligence && (
        <IngredientIntelligenceResults
          intelligence={
            intelligence
          }
        />
      )}
    </section>
  );
}


function IngredientIntelligenceResults({
  intelligence,
}) {
  const cuisineEntries =
    Array.isArray(
      intelligence?.cuisine_distribution
    )
      ? intelligence.cuisine_distribution
      : [];

  const associated =
    Array.isArray(
      intelligence?.associated_ingredients
    )
      ? intelligence.associated_ingredients
      : [];

  return (
    <div className="ingredient-intelligence-results">
      <div className="results-heading">
        <div>
          <div className="eyebrow">
            INGREDIENT PROFILE
          </div>

          <h2>
            {
              intelligence.ingredient
            }
          </h2>

          <p className="ranking-description">
            Dataset-derived statistics
            for this ingredient.
          </p>
        </div>
      </div>

      <div className="fit-grid">
        <IntelligenceMetric
          label="Recipes containing it"
          value={
            intelligence.recipe_count
          }
        />

        <IntelligenceMetric
          label="Dataset prevalence"
          value={`${intelligence.percentage}%`}
        />

        <IntelligenceMetric
          label="Cuisines"
          value={
            intelligence.cuisine_count
          }
        />

        <IntelligenceMetric
          label="Average ingredients"
          value={
            intelligence.average_ingredient_count
          }
        />
      </div>

      <div className="detail-content">
        <div className="detail-column">
          <div className="content-heading">
            <span>
              01
            </span>

            <h2>
              Cuisine distribution
            </h2>
          </div>

          <div className="ingredient-detail-list">
            {cuisineEntries.length >
            0 ? (
              cuisineEntries.map(
                (item) => (
                  <div
                    className="ingredient-detail-row"
                    key={
                      item.cuisine
                    }
                  >
                    <span />

                    <p>
                      <strong>
                        {
                          item.cuisine
                        }
                      </strong>
                      {" — "}
                      {
                        item.count
                      }{" "}
                      recipes
                    </p>
                  </div>
                )
              )
            ) : (
              <p className="muted-text">
                No cuisine
                distribution
                available.
              </p>
            )}
          </div>
        </div>

        <div className="detail-column">
          <div className="content-heading">
            <span>
              02
            </span>

            <h2>
              Commonly associated
            </h2>
          </div>

          <div className="fit-chip-list">
            {associated.length >
            0 ? (
              associated.map(
                (item) => (
                  <span
                    className="fit-chip available"
                    key={
                      item.ingredient
                    }
                  >
                    <Check
                      size={14}
                    />

                    {
                      item.ingredient
                    }

                    {" · "}

                    {
                      item.count
                    }
                  </span>
                )
              )
            ) : (
              <p className="muted-text">
                No associated
                ingredients
                available.
              </p>
            )}
          </div>
        </div>
      </div>

      <div className="detail-fit-panel">
        <div className="fit-heading">
          <div>
            <div className="eyebrow">
              PREVALENCE
            </div>

            <h2>
              Dataset presence
            </h2>
          </div>

          <div className="fit-number">
            {
              intelligence.percentage
            }
            %
            <span>
              of recipes
            </span>
          </div>
        </div>

        <div className="why-bar">
          <span
            style={{
              width: `${Math.max(
                0,
                Math.min(
                  100,
                  intelligence.percentage
                )
              )}%`,
            }}
          />
        </div>

        <p className="muted-text">
          This prevalence value is
          calculated directly from the
          complete recipe dataset. It is
          not a manually assigned
          ingredient role.
        </p>
      </div>
    </div>
  );
}


function IntelligenceMetric({
  label,
  value,
}) {
  return (
    <div className="detail-metric">
      <span>
        {label}
      </span>

      <strong>
        {value}
      </strong>
    </div>
  );
}


/* =========================================================
   LIBRARY
========================================================= */

function LibraryView({
  recipes,
  total,
  page,
  pages,
  search,
  setSearch,
  loading,
  onSearch,
  onKeyDown,
  onPageChange,
  onRecipeClick,
}) {
  return (
    <section className="library-section">
      <div className="library-heading">
        <div>
          <div className="eyebrow">
            <BookOpen
              size={15}
            />
            RECIPE LIBRARY
          </div>

          <h2>
            Explore the
            collection.
          </h2>

          <p>
            Browse the complete
            recipe collection.
            Search here by dish name;
            ingredient analysis is
            handled separately by
            Ingredient Intelligence.
          </p>
        </div>
      </div>

      <div className="library-search">
        <Search size={20} />

        <input
          value={search}
          onChange={(event) =>
            setSearch(
              event.target.value
            )
          }
          onKeyDown={
            onKeyDown
          }
          placeholder="Search dish name..."
          aria-label="Search recipe library"
        />

        {search && (
          <button
            type="button"
            onClick={() => {
              setSearch("");
              onSearch("");
            }}
            aria-label="Clear recipe search"
          >
            <X size={18} />
          </button>
        )}
      </div>

      <button
        className="primary-button"
        type="button"
        disabled={loading}
        onClick={
          onSearch
        }
      >
        {loading ? (
          <>
            <LoaderCircle
              className="spin"
              size={19}
            />
            Loading...
          </>
        ) : (
          <>
            Search recipes
            <Search size={18} />
          </>
        )}
      </button>

      {loading ? (
        <div className="loading-state">
          <LoaderCircle
            className="spin"
            size={31}
          />

          <span>
            Loading recipes...
          </span>
        </div>
      ) : (
        <>
          <div className="library-count">
            {Number(
              total || 0
            ).toLocaleString()}{" "}
            {search
              ? "matching recipes"
              : "recipes"}
          </div>

          <div className="library-grid">
            {recipes.map(
              (recipe) => (
                <button
                  className="library-item"
                  key={
                    recipe.id
                  }
                  onClick={() =>
                    onRecipeClick(
                      recipe
                    )
                  }
                  type="button"
                >
                  <div className="library-item-copy">
                    <span>
                      {
                        recipe.cuisine
                      }
                    </span>

                    <strong>
                      {
                        recipe.recipeName
                      }
                    </strong>

                    {recipe.time !==
                      null &&
                      recipe.time !==
                        undefined && (
                        <small>
                          {
                            recipe.time
                          }{" "}
                          min
                        </small>
                      )}
                  </div>

                  <ArrowRight
                    size={19}
                  />
                </button>
              )
            )}
          </div>

          {recipes.length ===
            0 && (
            <div className="empty-state">
              <Search
                size={34}
              />

              <h3>
                No recipes match
                your search
              </h3>

              <p>
                Search for the dish
                name in the complete
                recipe library.
              </p>
            </div>
          )}

          {pages > 1 && (
            <div className="library-pagination">
              <button
                className="pagination-button"
                disabled={
                  page <= 1
                }
                onClick={() =>
                  onPageChange(
                    page - 1
                  )
                }
                type="button"
              >
                <ArrowLeft
                  size={17}
                />
                Previous
              </button>

              <span>
                Page {page} of{" "}
                {pages}
              </span>

              <button
                className="pagination-button"
                disabled={
                  page >=
                  pages
                }
                onClick={() =>
                  onPageChange(
                    page + 1
                  )
                }
                type="button"
              >
                Next
                <ArrowRight
                  size={17}
                />
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}


/* =========================================================
   RECIPE DETAIL
========================================================= */

function RecipeDetailView({
  recipe,
  onBack,
}) {
  const instructionSteps =
    recipe.instructions
      ? recipe.instructions
          .split(
            /\r?\n+/
          )
          .map((step) =>
            step.trim()
          )
          .filter(Boolean)
      : [];

  const coverage =
    scorePercent(
      recipe.coverage
    );

  const intelligence =
    recipe.ingredientIntelligence ||
    [];

  const groups = [
    "Core",
    "Major",
    "Supporting",
    "Seasoning",
    "Minor",
  ];

  return (
    <section className="detail-section">
      <button
        className="back-button"
        onClick={onBack}
        type="button"
      >
        <ArrowLeft
          size={18}
        />
        Back to recipes
      </button>

      <div className="detail-intro detail-intro-no-image">
        <div className="eyebrow">
          {recipe.cuisine}
        </div>

        <h1>
          {recipe.recipeName}
        </h1>

        <div className="detail-meta">
          {recipe.time !==
            null &&
            recipe.time !==
              undefined && (
              <span>
                <Clock3
                  size={17}
                />
                {
                  recipe.time
                }{" "}
                minutes
              </span>
            )}

          {recipe.ingredientCount >
            0 && (
            <span>
              <ChefHat
                size={17}
              />
              {
                recipe.ingredientCount
              }{" "}
              ingredients
            </span>
          )}
        </div>

        {recipe.whyThisRecipe && (
          <p className="detail-description">
            {
              recipe.whyThisRecipe
            }
          </p>
        )}

        {recipe.url && (
          <a
            className="source-link"
            href={
              recipe.url
            }
            target="_blank"
            rel="noreferrer"
          >
            View original
            recipe
            <ArrowRight
              size={17}
            />
          </a>
        )}
      </div>

      <div className="detail-fit-panel">
        <div className="fit-heading">
          <div>
            <div className="eyebrow">
              RECIPE FIT
            </div>

            <h2>
              How this recipe
              fits.
            </h2>
          </div>

          {coverage !==
            null && (
            <div className="fit-number">
              {coverage}%
              <span>
                ingredient fit
              </span>
            </div>
          )}
        </div>

        <div className="fit-grid">
          <DetailMetric
            label="Ingredient fit"
            value={
              coverage !==
              null
                ? `${coverage}%`
                : "Available"
            }
            percent={
              coverage
            }
          />

          <DetailMetric
            label="Recipe feasibility"
            value={scoreLabel(
              recipe.feasibility
            )}
            percent={scorePercent(
              recipe.feasibility
            )}
          />

          <DetailMetric
            label="Semantic match"
            value={scoreLabel(
              recipe.semantic
            )}
            percent={scorePercent(
              recipe.semantic
            )}
          />

          <DetailMetric
            label="Process compatibility"
            value={scoreLabel(
              recipe.process
            )}
            percent={scorePercent(
              recipe.process
            )}
          />
        </div>

        {recipe.matchedIngredients
          .length >
          0 && (
          <div className="fit-ingredients">
            <div>
              <strong>
                You already have
              </strong>

              <div className="fit-chip-list">
                {recipe.matchedIngredients.map(
                  (
                    ingredient
                  ) => (
                    <span
                      className="fit-chip available"
                      key={
                        ingredient
                      }
                    >
                      <Check
                        size={14}
                      />
                      {
                        ingredient
                      }
                    </span>
                  )
                )}
              </div>
            </div>
          </div>
        )}

        {recipe.missingIngredients
          .length >
          0 && (
          <div className="fit-ingredients">
            <div>
              <strong>
                Still needed
              </strong>

              <div className="fit-chip-list">
                {recipe.missingIngredients.map(
                  (
                    ingredient
                  ) => (
                    <span
                      className="fit-chip missing"
                      key={
                        ingredient
                      }
                    >
                      +{" "}
                      {
                        ingredient
                      }
                    </span>
                  )
                )}
              </div>
            </div>
          </div>
        )}

        {recipe.substitutions
          .length >
          0 && (
          <div className="fit-ingredients">
            <div>
              <strong>
                Ingredient
                substitutions
              </strong>

              <div className="fit-chip-list">
                {recipe.substitutions.map(
                  (
                    item,
                    index
                  ) => (
                    <span
                      className="fit-chip available"
                      key={`${item.requested}-${item.replacement}-${index}`}
                    >
                      <Sparkles
                        size={14}
                      />

                      {
                        item.requested
                      }

                      {" → "}

                      {
                        item.replacement
                      }
                    </span>
                  )
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="detail-content">
        <div className="detail-column">
          <div className="content-heading">
            <span>
              01
            </span>

            <h2>
              Ingredient
              understanding
            </h2>
          </div>

          <p className="muted-text">
            Ingredient roles are
            estimated from the
            dataset's ingredient
            frequency, recipe
            context, and importance
            signals.
          </p>

          <div className="ingredient-role-groups">
            {groups.map(
              (role) => {
                const rows =
                  intelligence.filter(
                    (item) =>
                      item.role ===
                      role
                  );

                if (
                  !rows.length
                ) {
                  return null;
                }

                return (
                  <div
                    className="ingredient-role-group"
                    key={role}
                  >
                    <strong>
                      {role}
                    </strong>

                    <div className="fit-chip-list">
                      {rows.map(
                        (
                          item
                        ) => (
                          <span
                            className={`fit-chip ${
                              item.available
                                ? "available"
                                : "missing"
                            }`}
                            key={
                              item.ingredient
                            }
                          >
                            {item.available ? (
                              <Check
                                size={
                                  14
                                }
                              />
                            ) : (
                              "+"
                            )}

                            {
                              item.ingredient
                            }
                          </span>
                        )
                      )}
                    </div>
                  </div>
                );
              }
            )}
          </div>

          <div className="content-heading">
            <span>
              02
            </span>

            <h2>
              Ingredients
            </h2>
          </div>

          <div className="ingredients-detail-list">
            {recipe.ingredients
              .length >
            0 ? (
              recipe.ingredients.map(
                (
                  ingredient,
                  index
                ) => (
                  <div
                    className="ingredient-detail-row"
                    key={`${ingredient}-${index}`}
                  >
                    <span />
                    <p>
                      {
                        ingredient
                      }
                    </p>
                  </div>
                )
              )
            ) : (
              <p className="muted-text">
                Ingredient
                information
                unavailable.
              </p>
            )}
          </div>
        </div>

        <div className="detail-column instructions-column">
          <div className="content-heading">
            <span>
              03
            </span>

            <h2>
              Instructions
            </h2>
          </div>

          <div className="instructions-list">
            {instructionSteps.length >
            0 ? (
              instructionSteps.map(
                (
                  step,
                  index
                ) => (
                  <div
                    className="instruction-step"
                    key={index}
                  >
                    <span>
                      {String(
                        index +
                          1
                      ).padStart(
                        2,
                        "0"
                      )}
                    </span>

                    <p>
                      {step}
                    </p>
                  </div>
                )
              )
            ) : (
              <p className="muted-text">
                Instructions
                unavailable.
              </p>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}


/* =========================================================
   DETAIL METRIC
========================================================= */

function DetailMetric({
  label,
  value,
  percent,
}) {
  return (
    <div className="detail-metric">
      <span>
        {label}
      </span>

      <strong>
        {value}
      </strong>

      {typeof percent ===
        "number" && (
        <div className="metric-bar">
          <span
            style={{
              width: `${Math.max(
                0,
                Math.min(
                  100,
                  percent
                )
              )}%`,
            }}
          />
        </div>
      )}
    </div>
  );
}

export default App;