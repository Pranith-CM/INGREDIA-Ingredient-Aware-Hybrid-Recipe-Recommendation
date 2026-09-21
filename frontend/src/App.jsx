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

function normalizeRecipe(recipe, fallbackId = null) {
  return {
    id: recipe?.id ?? fallbackId,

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
      Array.isArray(recipe?.ingredients)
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
      Array.isArray(recipe?.matched_ingredients)
        ? recipe.matched_ingredients
        : Array.isArray(recipe?.matchedIngredients)
          ? recipe.matchedIngredients
          : [],

    missingIngredients:
      Array.isArray(recipe?.missing_ingredients)
        ? recipe.missing_ingredients
        : Array.isArray(recipe?.missingIngredients)
          ? recipe.missingIngredients
          : [],

    coverage:
      typeof recipe?.coverage === "number"
        ? recipe.coverage
        : null,

    feasibility:
      typeof recipe?.feasibility === "number"
        ? recipe.feasibility
        : null,

    semantic:
      typeof recipe?.semantic === "number"
        ? recipe.semantic
        : null,

    process:
      typeof recipe?.process === "number"
        ? recipe.process
        : null,

    importance:
      typeof recipe?.importance_score === "number"
        ? recipe.importance_score
        : typeof recipe?.importance === "number"
          ? recipe.importance
          : null,

    ingredientIntelligence:
      Array.isArray(recipe?.ingredient_intelligence)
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

function scorePercent(value) {
  if (typeof value !== "number") {
    return null;
  }

  return Math.round(
    Math.max(
      0,
      Math.min(
        1,
        value
      )
    ) * 100
  );
}

function App() {
  const [view, setView] =
    useState("home");

  const [ingredients, setIngredients] =
    useState([]);

  const [input, setInput] =
    useState("");

  const [results, setResults] =
    useState([]);

  const [selectedRecipe, setSelectedRecipe] =
    useState(null);

  const [library, setLibrary] =
    useState([]);

  const [librarySearch, setLibrarySearch] =
    useState("");

  const [loading, setLoading] =
    useState(false);

  const [libraryLoading, setLibraryLoading] =
    useState(false);

  const [error, setError] =
    useState("");

  const [detailOrigin, setDetailOrigin] =
    useState("results");

  const [darkMode, setDarkMode] =
    useState(() => {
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

  function addIngredient(value = input) {
    const cleaned = value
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

  function handleInputKeyDown(event) {
    if (event.key === "Enter") {
      event.preventDefault();
      addIngredient();
    }
  }

  async function findRecipes() {
    if (ingredients.length === 0) {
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
            body: JSON.stringify({
              ingredients,
              top_k: 5,
            }),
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

  async function loadLibrary() {
    if (library.length > 0) {
      setView("library");

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });

      return;
    }

    setLibraryLoading(true);
    setError("");

    try {
      const response =
        await fetch(
          `${API_BASE}/api/recipes`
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
              (recipe, index) =>
                normalizeRecipe(
                  recipe,
                  index
                )
            )
          : [];

      setLibrary(recipes);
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

  /*
   * =======================================================
   * OPEN RECIPE
   *
   * IMPORTANT:
   *
   * Recommendation cards already contain:
   *
   * - matchedIngredients
   * - missingIngredients
   * - coverage
   * - feasibility
   * - semantic
   * - process
   * - importance
   *
   * We preserve those values when opening the detail page.
   *
   * The API is used only to retrieve the complete recipe
   * information such as:
   *
   * - ingredients
   * - instructions
   * - URL
   * - image
   *
   * This prevents the detail page from losing the original
   * recommendation context.
   * =======================================================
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
     * Save the recommendation context BEFORE making
     * the API request.
     */
    const recommendationContext =
      from === "results"
        ? {
            matchedIngredients:
              Array.isArray(
                recipe.matchedIngredients
              )
                ? [
                    ...recipe.matchedIngredients,
                  ]
                : [],

            missingIngredients:
              Array.isArray(
                recipe.missingIngredients
              )
                ? [
                    ...recipe.missingIngredients,
                  ]
                : [],

            coverage:
              typeof recipe.coverage ===
              "number"
                ? recipe.coverage
                : null,

            feasibility:
              typeof recipe.feasibility ===
              "number"
                ? recipe.feasibility
                : null,

            semantic:
              typeof recipe.semantic ===
              "number"
                ? recipe.semantic
                : null,

            process:
              typeof recipe.process ===
              "number"
                ? recipe.process
                : null,

            importance:
              typeof recipe.importance ===
              "number"
                ? recipe.importance
                : null,
          }
        : null;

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

      const fetchedRecipe =
        normalizeRecipe(
          data.recipe,
          recipe.id
        );

      /*
       * MERGE THE TWO SOURCES
       *
       * API:
       *   complete recipe information
       *
       * Recommendation result:
       *   original ingredient-match information
       *
       * Recommendation information wins.
       */
      const finalRecipe =
        recommendationContext
          ? {
              ...fetchedRecipe,

              matchedIngredients:
                recommendationContext.matchedIngredients,

              missingIngredients:
                recommendationContext.missingIngredients,

              coverage:
                recommendationContext.coverage,

              feasibility:
                recommendationContext.feasibility,

              semantic:
                recommendationContext.semantic,

              process:
                recommendationContext.process,

              importance:
                recommendationContext.importance,

              /*
               * Do not display the generic library
               * description when this was opened from
               * recommendations.
               */
              whyThisRecipe:
                recommendationContext
                  .matchedIngredients
                  .length > 0
                  ? `${recommendationContext.matchedIngredients.length} of ${ingredients.length} requested ingredients matched.`
                  : "This recipe was selected from your ingredient search.",
            }
          : fetchedRecipe;

      setSelectedRecipe(
        finalRecipe
      );

      setView("detail");

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });
    } catch (err) {
      console.error(err);

      setError(
        err.message ||
          "Unable to load the selected recipe."
      );
    }
  }

  const filteredLibrary =
    useMemo(() => {
      const query =
        librarySearch
          .trim()
          .toLowerCase();

      if (!query) {
        return library;
      }

      return library.filter(
        (recipe) => {
          return (
            recipe.recipeName
              .toLowerCase()
              .includes(query) ||
            recipe.cuisine
              .toLowerCase()
              .includes(query) ||
            recipe.ingredients.some(
              (ingredient) =>
                ingredient
                  .toLowerCase()
                  .includes(query)
            )
          );
        }
      );
    }, [
      library,
      librarySearch,
    ]);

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
    setView(detailOrigin);

    window.scrollTo({
      top: 0,
      behavior: "smooth",
    });
  }

  return (
    <div className="app-shell">
      <header className="site-header">
        <button
          className="brand"
          onClick={resetSearch}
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
              view === "home"
                ? "nav-link active"
                : "nav-link"
            }
            onClick={resetSearch}
          >
            Discover
          </button>

          <button
            className={
              view === "library"
                ? "nav-link active"
                : "nav-link"
            }
            onClick={loadLibrary}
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
            setInput={setInput}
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

        {view === "library" && (
          <LibraryView
            recipes={
              filteredLibrary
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
          Intelligent Recipe Recommendation
        </span>

        <span>
          © 2026
        </span>
      </footer>
    </div>
  );
}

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
          <Sparkles size={15} />
          Intelligent recipe discovery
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
          feasibility, and semantic
          compatibility.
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
            ingredients.length > 0
              ? "ingredient-list filled"
              : "ingredient-list"
          }
        >
          {ingredients.length ===
          0 ? (
            <span className="empty-ingredients">
              Start by adding what's
              in your kitchen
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
              <ArrowRight size={19} />
            </>
          )}
        </button>

        <div className="input-hint">
          Press Enter after each
          ingredient
        </div>
      </div>

      <div className="home-research-strip">
        <div>
          <FlaskConical size={17} />
          <span>
            ML-ranked recommendations
          </span>
        </div>

        <div>
          <Check size={17} />
          <span>
            Ingredient-aware matching
          </span>
        </div>

        <div>
          <ChefHat size={17} />
          <span>
            Feasibility-focused results
          </span>
        </div>
      </div>
    </section>
  );
}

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
          <ArrowLeft size={18} />
          Change ingredients
        </button>

        <button
          className="text-button"
          onClick={onNewSearch}
        >
          New search
        </button>
      </div>

      <div className="results-heading">
        <div>
          <div className="eyebrow">
            <Sparkles size={14} />
            YOUR RECOMMENDATIONS
          </div>

          <h2>
            Recipes for your kitchen.
          </h2>

          <p className="ranking-description">
            Ranked using ingredient
            compatibility, semantic
            similarity, cooking-process
            signals, and recipe
            feasibility.
          </p>
        </div>

        <div className="search-summary">
          {ingredients.map(
            (ingredient) => (
              <span
                key={ingredient}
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
          <ChefHat size={34} />

          <h3>
            No recipes found
          </h3>

          <p>
            Try adding a different
            ingredient combination.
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
                key={`${recipe.recipeName}-${index}`}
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
                    {recipe.time} min
                  </span>
                </>
              )}
          </div>

          <h3>
            {recipe.recipeName}
          </h3>

          <div className="why-recipe">
            <div className="why-title">
              INGREDIENT FIT
            </div>

            <div className="why-row">
              <span>
                Requested ingredients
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
            .length > 0 && (
            <div className="matched-line">
              <Check size={15} />
              {recipe.matchedIngredients.join(
                ", "
              )}
            </div>
          )}

          {recipe
            .missingIngredients
            .length > 0 && (
            <div className="missing-line">
              <span>
                Still needed:
              </span>{" "}
              {recipe.missingIngredients
                .slice(0, 3)
                .join(", ")}
              {recipe
                .missingIngredients
                .length > 3
                ? "..."
                : ""}
            </div>
          )}

          <div className="card-link">
            Open recipe
            <ArrowRight size={17} />
          </div>
        </div>
      </button>
    </article>
  );
}

function LibraryView({
  recipes,
  search,
  setSearch,
  loading,
  onRecipeClick,
}) {
  return (
    <section className="library-section">
      <div className="library-heading">
        <div>
          <div className="eyebrow">
            <BookOpen size={15} />
            RECIPE LIBRARY
          </div>

          <h2>
            Explore the collection.
          </h2>

          <p>
            Browse the recipes
            available in the
            recommendation system.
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
          placeholder="Search recipes, cuisines or ingredients..."
        />

        {search && (
          <button
            onClick={() =>
              setSearch("")
            }
            aria-label="Clear search"
          >
            <X size={18} />
          </button>
        )}
      </div>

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
            {recipes.length.toLocaleString()}{" "}
            recipes
          </div>

          <div className="library-grid">
            {recipes.map(
              (recipe) => (
                <button
                  className="library-item"
                  key={recipe.id}
                  onClick={() =>
                    onRecipeClick(
                      recipe
                    )
                  }
                >
                  <div className="library-item-copy">
                    <span>
                      {recipe.cuisine}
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
                          {recipe.time}{" "}
                          min
                        </small>
                      )}
                  </div>

                  <ArrowRight size={19} />
                </button>
              )
            )}
          </div>

          {recipes.length ===
            0 && (
            <div className="empty-state">
              <Search size={34} />

              <h3>
                No recipes match your
                search
              </h3>

              <p>
                Try a different recipe
                name or ingredient.
              </p>
            </div>
          )}
        </>
      )}
    </section>
  );
}

function RecipeDetailView({
  recipe,
  onBack,
}) {
  const instructionSteps =
    recipe.instructions
      ? recipe.instructions
          .split(/\r?\n+/)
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
      >
        <ArrowLeft size={18} />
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
                {recipe.time} minutes
              </span>
            )}

          {recipe.ingredientCount && (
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
            {recipe.whyThisRecipe}
          </p>
        )}

        {recipe.url && (
          <a
            className="source-link"
            href={recipe.url}
            target="_blank"
            rel="noreferrer"
          >
            View original recipe
            <ArrowRight size={17} />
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
              Ingredient fit.
            </h2>
          </div>

          {coverage !==
            null && (
            <div className="fit-number">
              {coverage}%
              <span>
                requested match
              </span>
            </div>
          )}
        </div>

        <div className="fit-ingredients">
          <div>
            <strong>
              You already have
            </strong>

            {recipe
              .matchedIngredients
              .length > 0 ? (
              <div className="fit-chip-list">
                {recipe.matchedIngredients.map(
                  (
                    ingredient
                  ) => (
                    <span
                      className="fit-chip available"
                      key={ingredient}
                    >
                      <Check
                        size={14}
                      />
                      {ingredient}
                    </span>
                  )
                )}
              </div>
            ) : (
              <p className="fit-empty">
                None of the requested
                ingredients are shown
                as matched.
              </p>
            )}
          </div>

          {recipe
            .missingIngredients
            .length > 0 && (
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
                      key={ingredient}
                    >
                      + {ingredient}
                    </span>
                  )
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="detail-content">
        <div className="detail-column">
          <div className="content-heading">
            <span>01</span>

            <h2>
              Ingredient understanding
            </h2>
          </div>

          <p className="muted-text">
            Ingredient roles are
            estimated from the
            dataset's ingredient
            frequency, recipe context,
            and importance signals.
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
                            )}{" "}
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
            <span>02</span>

            <h2>
              Ingredients
            </h2>
          </div>

          <div className="ingredients-detail-list">
            {recipe.ingredients
              .length > 0 ? (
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
                      {ingredient}
                    </p>
                  </div>
                )
              )
            ) : (
              <p className="muted-text">
                Ingredient information
                unavailable.
              </p>
            )}
          </div>
        </div>

        <div className="detail-column instructions-column">
          <div className="content-heading">
            <span>03</span>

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
                        index + 1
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

export default App;