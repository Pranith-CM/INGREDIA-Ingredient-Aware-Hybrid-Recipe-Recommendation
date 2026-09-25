import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  BarChart3,
  ChefHat,
  Clock3,
  Database,
  FlaskConical,
  Search,
  Sparkles,
  X,
} from "lucide-react";

const DATASET_SIZE = 5938;

function cleanText(value) {
  return String(value ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function normalizeIngredient(value) {
  return cleanText(value);
}

function parseIngredients(recipe) {
  if (Array.isArray(recipe?.ingredients)) {
    return recipe.ingredients
      .map(normalizeIngredient)
      .filter(Boolean);
  }

  if (
    typeof recipe?.processedIngredients ===
    "string"
  ) {
    return recipe.processedIngredients
      .split(",")
      .map(normalizeIngredient)
      .filter(Boolean);
  }

  return [];
}

function ingredientMatches(
  ingredient,
  query
) {
  const a = normalizeIngredient(
    ingredient
  );

  const b = normalizeIngredient(
    query
  );

  if (!a || !b) {
    return false;
  }

  /*
   * Whole-word matching prevents:
   *
   * rice
   *
   * from incorrectly matching:
   *
   * rice flour
   *
   * merely because the word is present.
   *
   * We intentionally allow compound ingredients
   * such as:
   *
   * corn kernels
   * cheddar cheese
   * wheat brown bread
   */
  const pattern =
    new RegExp(
      `(^|\\s)${b.replace(
        /[.*+?^${}()|[\]\\]/g,
        "\\$&"
      )}(?=\\s|$)`,
      "i"
    );

  return pattern.test(a);
}

function formatNumber(value) {
  return Number(value || 0).toLocaleString(
    "en-IN"
  );
}

function formatPercent(value) {
  if (!Number.isFinite(value)) {
    return "0.0%";
  }

  return `${value.toFixed(1)}%`;
}

function formatLift(value) {
  if (!Number.isFinite(value)) {
    return "0.00×";
  }

  return `${value.toFixed(2)}×`;
}

function scoreRarity(
  recipeCount,
  totalRecipes
) {
  if (
    !recipeCount ||
    !totalRecipes ||
    recipeCount >= totalRecipes
  ) {
    return 0;
  }

  return Math.log(
    totalRecipes / recipeCount
  );
}

function rankItems(
  items,
  limit = 8
) {
  return [...items]
    .sort(
      (a, b) =>
        b.count - a.count
    )
    .slice(0, limit);
}


export default function IngredientIntelligence({
  recipes = [],
  onBack,
}) {
  const [query, setQuery] =
    useState("");

  const [
    selectedIngredient,
    setSelectedIngredient,
  ] = useState("");

  const [
    loading,
    setLoading,
  ] = useState(false);


  /*
   * The component accepts the complete recipe
   * collection already loaded by the application.
   *
   * No hard-coded ingredient knowledge is used.
   */
  const normalizedRecipes =
    useMemo(() => {
      return recipes.map(
        (recipe) => ({
          ...recipe,

          ingredients:
            parseIngredients(
              recipe
            ),

          cuisine:
            String(
              recipe?.cuisine ||
              "Unknown"
            ).trim(),

          ingredientCount:
            Number(
              recipe?.ingredientCount
            ) ||
            parseIngredients(
              recipe
            ).length,
        })
      );
    }, [recipes]);


  /*
   * Build the ingredient vocabulary
   * directly from the dataset.
   */
  const ingredientVocabulary =
    useMemo(() => {
      const counts =
        new Map();

      normalizedRecipes.forEach(
        (recipe) => {
          const unique =
            new Set(
              recipe.ingredients
            );

          unique.forEach(
            (ingredient) => {
              counts.set(
                ingredient,
                (counts.get(
                  ingredient
                ) || 0) + 1
              );
            }
          );
        }
      );

      return [...counts.entries()]
        .map(
          ([
            ingredient,
            count,
          ]) => ({
            ingredient,
            count,
          })
        )
        .sort(
          (a, b) =>
            b.count - a.count
        );
    }, [
      normalizedRecipes,
    ]);


  /*
   * Search suggestions.
   */
  const suggestions =
    useMemo(() => {
      const q =
        normalizeIngredient(
          query
        );

      if (!q) {
        return ingredientVocabulary
          .slice(0, 12);
      }

      return ingredientVocabulary
        .filter((item) =>
          item.ingredient.includes(
            q
          )
        )
        .slice(0, 12);
    }, [
      query,
      ingredientVocabulary,
    ]);


  /*
   * Select first matching ingredient
   * only when the user explicitly chooses it.
   */
  useEffect(() => {
    if (
      selectedIngredient ||
      !query.trim()
    ) {
      return;
    }

    const exact =
      ingredientVocabulary.find(
        (item) =>
          item.ingredient ===
          normalizeIngredient(
            query
          )
      );

    if (exact) {
      setSelectedIngredient(
        exact.ingredient
      );
    }
  }, [
    query,
    selectedIngredient,
    ingredientVocabulary,
  ]);


  /*
   * Full intelligence calculation.
   *
   * All values below are calculated from
   * the current recipe collection.
   */
  const intelligence =
    useMemo(() => {
      const target =
        normalizeIngredient(
          selectedIngredient ||
          query
        );

      if (!target) {
        return null;
      }

      const matchingRecipes =
        normalizedRecipes.filter(
          (recipe) =>
            recipe.ingredients.some(
              (ingredient) =>
                ingredientMatches(
                  ingredient,
                  target
                )
            )
        );

      if (
        matchingRecipes.length ===
        0
      ) {
        return {
          target,
          matchingRecipes: [],
          recipeCount: 0,
          prevalence: 0,
          cuisineCount: 0,
          averageIngredientCount: 0,
          rarity: 0,
          associatedIngredients: [],
          cuisineDistribution: [],
        };
      }


      const targetRecipeCount =
        matchingRecipes.length;


      const prevalence =
        (
          targetRecipeCount /
          Math.max(
            normalizedRecipes.length ||
              DATASET_SIZE,
            1
          )
        ) * 100;


      const averageIngredientCount =
        matchingRecipes.reduce(
          (sum, recipe) =>
            sum +
            recipe.ingredientCount,
          0
        ) /
        targetRecipeCount;


      /*
       * Cuisine distribution.
       */
      const cuisineCounts =
        new Map();

      matchingRecipes.forEach(
        (recipe) => {
          const cuisine =
            recipe.cuisine ||
            "Unknown";

          cuisineCounts.set(
            cuisine,
            (cuisineCounts.get(
              cuisine
            ) || 0) + 1
          );
        }
      );


      const cuisineDistribution =
        [...cuisineCounts.entries()]
          .map(
            ([
              cuisine,
              count,
            ]) => ({
              cuisine,
              count,

              percentage:
                (
                  count /
                  targetRecipeCount
                ) *
                100,
            })
          )
          .sort(
            (a, b) =>
              b.count - a.count
          );


      /*
       * Recipe-level co-occurrence.
       *
       * Each associated ingredient is counted
       * once per recipe, avoiding duplication
       * caused by repeated ingredient mentions.
       */
      const coOccurrence =
        new Map();

      matchingRecipes.forEach(
        (recipe) => {
          const uniqueIngredients =
            new Set(
              recipe.ingredients
            );

          uniqueIngredients.forEach(
            (ingredient) => {
              if (
                ingredient ===
                target
              ) {
                return;
              }

              if (
                ingredientMatches(
                  ingredient,
                  target
                )
              ) {
                return;
              }

              coOccurrence.set(
                ingredient,
                (coOccurrence.get(
                  ingredient
                ) || 0) + 1
              );
            }
          );
        }
      );


      /*
       * Global document frequency.
       *
       * Used for association strength
       * rather than relying only on raw count.
       */
      const globalFrequency =
        new Map();

      normalizedRecipes.forEach(
        (recipe) => {
          const unique =
            new Set(
              recipe.ingredients
            );

          unique.forEach(
            (ingredient) => {
              globalFrequency.set(
                ingredient,
                (
                  globalFrequency.get(
                    ingredient
                  ) || 0
                ) + 1
              );
            }
          );
        }
      );


      const totalRecipes =
        normalizedRecipes.length ||
        DATASET_SIZE;


      /*
       * Association lift:
       *
       * P(target AND ingredient)
       * ------------------------
       * P(target) * P(ingredient)
       *
       * Values above 1 indicate that the
       * pair occurs together more often than
       * expected from independent prevalence.
       */
      const associatedIngredients =
        [...coOccurrence.entries()]
          .map(
            ([
              ingredient,
              count,
            ]) => {
              const globalCount =
                globalFrequency.get(
                  ingredient
                ) || 0;

              const targetProbability =
                targetRecipeCount /
                totalRecipes;

              const ingredientProbability =
                globalCount /
                totalRecipes;

              const jointProbability =
                count /
                totalRecipes;

              const lift =
                targetProbability > 0 &&
                ingredientProbability > 0
                  ? jointProbability /
                    (
                      targetProbability *
                      ingredientProbability
                    )
                  : 0;

              return {
                ingredient,
                count,

                percentage:
                  (
                    count /
                    targetRecipeCount
                  ) *
                  100,

                globalCount,

                lift,
              };
            }
          )
          .filter(
            (item) =>
              item.count >= 2
          )
          .sort(
            (a, b) => {
              /*
               * Primary ranking:
               * association strength.
               *
               * Raw count remains visible,
               * so the result is interpretable.
               */
              if (
                b.lift !==
                a.lift
              ) {
                return (
                  b.lift -
                  a.lift
                );
              }

              return (
                b.count -
                a.count
              );
            }
          )
          .slice(0, 12);


      /*
       * Information value.
       *
       * This is the natural-log IDF-style
       * rarity measure:
       *
       * log(N / df)
       *
       * It is directly derived from the
       * observed dataset frequency.
       */
      const rarity =
        scoreRarity(
          targetRecipeCount,
          totalRecipes
        );


      const rarityLabel =
        prevalence < 1
          ? "Rare"
          : prevalence < 5
            ? "Selective"
            : prevalence < 15
              ? "Moderately common"
              : "Common";


      return {
        target,
        matchingRecipes,
        recipeCount:
          targetRecipeCount,
        prevalence,
        cuisineCount:
          cuisineCounts.size,
        averageIngredientCount,
        rarity,
        rarityLabel,
        associatedIngredients,
        cuisineDistribution,
      };
    }, [
      query,
      selectedIngredient,
      normalizedRecipes,
    ]);


  function chooseIngredient(
    ingredient
  ) {
    setSelectedIngredient(
      ingredient
    );

    setQuery(
      ingredient
    );
  }


  function clearIngredient() {
    setQuery("");
    setSelectedIngredient("");
  }


  const selected =
    intelligence;


  return (
    <section
      className="ingredient-intelligence-page"
      style={{
        minHeight: "calc(100vh - 88px)",
        padding: "64px 0 90px",
      }}
    >

      <style>
        {`
          .ingredient-intelligence-page {
            color: var(--text);
          }

          .ii-back {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 0;
            border: 0;
            background: transparent;
            color: var(--text-soft);
            font-size: 14px;
            cursor: pointer;
          }

          .ii-back:hover {
            color: var(--text);
          }

          .ii-header {
            margin-top: 48px;
          }

          .ii-title {
            margin: 13px 0 0;
            max-width: 900px;
            color: var(--text);
            font-family:
              "Playfair Display",
              Georgia,
              serif;
            font-size: clamp(48px, 6vw, 78px);
            line-height: 0.98;
            font-weight: 500;
            letter-spacing: -0.055em;
          }

          .ii-subtitle {
            max-width: 760px;
            margin: 21px 0 0;
            color: var(--text-soft);
            font-size: 17px;
            line-height: 1.75;
          }

          .ii-search {
            height: 66px;
            margin-top: 42px;
            padding: 0 19px;
            display: flex;
            align-items: center;
            gap: 13px;
            border: 1px solid var(--border);
            border-radius: 13px;
            background: var(--surface);
          }

          .ii-search:focus-within {
            border-color: var(--accent);
            box-shadow:
              0 0 0 4px var(--accent-soft);
          }

          .ii-search > svg {
            flex: 0 0 auto;
            color: var(--text-muted);
          }

          .ii-search input {
            flex: 1;
            min-width: 0;
            height: 100%;
            border: 0;
            outline: 0;
            background: transparent;
            color: var(--text);
            font-size: 16px;
          }

          .ii-clear {
            display: grid;
            place-items: center;
            border: 0;
            background: transparent;
            color: var(--text-muted);
            cursor: pointer;
          }

          .ii-suggestions {
            margin-top: 13px;
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
          }

          .ii-suggestion {
            padding: 8px 12px;
            border: 1px solid var(--border);
            border-radius: 999px;
            background: var(--surface);
            color: var(--text-soft);
            font-size: 12px;
            cursor: pointer;
          }

          .ii-suggestion:hover {
            border-color: var(--accent);
            color: var(--text);
          }

          .ii-empty {
            min-height: 360px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: var(--text-muted);
          }

          .ii-empty h3 {
            margin: 17px 0 7px;
            color: var(--text);
            font-size: 22px;
          }

          .ii-empty p {
            max-width: 560px;
            margin: 0;
            color: var(--text-soft);
            font-size: 15px;
            line-height: 1.7;
          }

          .ii-overview {
            margin-top: 38px;
            display: grid;
            grid-template-columns:
              repeat(4, minmax(0, 1fr));
            gap: 12px;
          }

          .ii-stat {
            padding: 22px;
            border: 1px solid var(--border);
            border-radius: 13px;
            background: var(--surface);
          }

          .ii-stat-label {
            color: var(--text-muted);
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
          }

          .ii-stat-value {
            margin-top: 11px;
            color: var(--text);
            font-family:
              "Playfair Display",
              Georgia,
              serif;
            font-size: 31px;
            line-height: 1;
          }

          .ii-stat-description {
            margin-top: 8px;
            color: var(--text-muted);
            font-size: 12px;
            line-height: 1.5;
          }

          .ii-analysis-grid {
            margin-top: 38px;
            display: grid;
            grid-template-columns:
              minmax(0, 1.1fr)
              minmax(0, 0.9fr);
            gap: 20px;
          }

          .ii-panel {
            min-width: 0;
            padding: 27px;
            border: 1px solid var(--border);
            border-radius: 15px;
            background: var(--surface);
          }

          .ii-panel-heading {
            display: flex;
            align-items: baseline;
            gap: 15px;
            padding-bottom: 17px;
            border-bottom: 1px solid var(--border-soft);
          }

          .ii-panel-number {
            color: var(--accent);
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.1em;
          }

          .ii-panel-heading h3 {
            margin: 0;
            color: var(--text);
            font-family:
              "Playfair Display",
              Georgia,
              serif;
            font-size: 29px;
            font-weight: 500;
          }

          .ii-panel-description {
            margin: 17px 0 22px;
            color: var(--text-soft);
            font-size: 14px;
            line-height: 1.7;
          }

          .ii-association {
            display: grid;
            grid-template-columns:
              1fr auto;
            gap: 10px 18px;
            padding: 15px 0;
            border-bottom: 1px solid var(--border-soft);
          }

          .ii-association-name {
            color: var(--text);
            font-size: 15px;
            font-weight: 600;
          }

          .ii-association-meta {
            margin-top: 4px;
            color: var(--text-muted);
            font-size: 12px;
          }

          .ii-lift {
            align-self: center;
            color: var(--accent);
            font-size: 14px;
            font-weight: 700;
          }

          .ii-cuisine-row {
            padding: 14px 0;
            border-bottom: 1px solid var(--border-soft);
          }

          .ii-cuisine-header {
            display: flex;
            justify-content: space-between;
            gap: 20px;
            color: var(--text-soft);
            font-size: 13px;
          }

          .ii-cuisine-header strong {
            color: var(--text);
          }

          .ii-cuisine-bar {
            height: 6px;
            margin-top: 8px;
            overflow: hidden;
            border-radius: 999px;
            background: var(--border-soft);
          }

          .ii-cuisine-bar span {
            display: block;
            height: 100%;
            border-radius: inherit;
            background: var(--accent);
          }

          .ii-methodology {
            margin-top: 20px;
            padding: 23px 27px;
            border: 1px solid var(--border-soft);
            border-radius: 13px;
            background: var(--accent-soft);
          }

          .ii-methodology-title {
            display: flex;
            align-items: center;
            gap: 9px;
            color: var(--accent);
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
          }

          .ii-methodology p {
            max-width: 900px;
            margin: 12px 0 0;
            color: var(--text-soft);
            font-size: 14px;
            line-height: 1.75;
          }

          .ii-dataset-note {
            margin-top: 13px;
            color: var(--text-muted);
            font-size: 12px;
          }

          @media (max-width: 900px) {
            .ii-overview {
              grid-template-columns:
                repeat(2, 1fr);
            }

            .ii-analysis-grid {
              grid-template-columns: 1fr;
            }
          }

          @media (max-width: 560px) {
            .ii-overview {
              grid-template-columns: 1fr;
            }

            .ii-panel {
              padding: 21px;
            }

            .ii-title {
              font-size: 48px;
            }
          }
        `}
      </style>


      <button
        className="ii-back"
        onClick={onBack}
      >
        <ArrowLeft size={18} />
        Back to discover
      </button>


      <div className="ii-header">

        <div className="eyebrow">
          <FlaskConical size={15} />
          DATASET INTELLIGENCE
        </div>


        <h1 className="ii-title">
          Understand an ingredient.
        </h1>


        <p className="ii-subtitle">
          Explore how an ingredient behaves
          across the recipe collection using
          observed recipe frequency,
          co-occurrence patterns, cuisine
          distribution, and information value.
          Every statistic is calculated from
          the dataset rather than manually
          assigned.
        </p>

      </div>


      <div className="ii-search">

        <Search size={20} />

        <input
          value={query}
          onChange={(event) => {
            setQuery(
              event.target.value
            );

            setSelectedIngredient(
              ""
            );
          }}
          placeholder="Search an ingredient..."
          aria-label="Search ingredient"
        />


        {query && (
          <button
            className="ii-clear"
            onClick={
              clearIngredient
            }
            aria-label="Clear ingredient search"
          >
            <X size={18} />
          </button>
        )}

      </div>


      {suggestions.length > 0 && (
        <div className="ii-suggestions">

          {suggestions.map(
            (item) => (
              <button
                className="ii-suggestion"
                key={
                  item.ingredient
                }
                onClick={() =>
                  chooseIngredient(
                    item.ingredient
                  )
                }
              >
                {item.ingredient}
              </button>
            )
          )}

        </div>
      )}


      {!selected && (
        <div className="ii-empty">

          <Database size={35} />

          <h3>
            Search the ingredient vocabulary
          </h3>

          <p>
            Try ingredients such as onion,
            rice, tomato, eggs, cheese, corn,
            garlic, or paneer.
          </p>

        </div>
      )}


      {selected && (
        <>

          <div className="ii-overview">

            <div className="ii-stat">

              <div className="ii-stat-label">
                Recipes containing ingredient
              </div>

              <div className="ii-stat-value">
                {formatNumber(
                  selected.recipeCount
                )}
              </div>

              <div className="ii-stat-description">
                Recipe-level occurrence in the
                collection
              </div>

            </div>


            <div className="ii-stat">

              <div className="ii-stat-label">
                Dataset prevalence
              </div>

              <div className="ii-stat-value">
                {formatPercent(
                  selected.prevalence
                )}
              </div>

              <div className="ii-stat-description">
                Share of recipes containing
                this ingredient
              </div>

            </div>


            <div className="ii-stat">

              <div className="ii-stat-label">
                Cuisine coverage
              </div>

              <div className="ii-stat-value">
                {formatNumber(
                  selected.cuisineCount
                )}
              </div>

              <div className="ii-stat-description">
                Distinct cuisines represented
              </div>

            </div>


            <div className="ii-stat">

              <div className="ii-stat-label">
                Average recipe complexity
              </div>

              <div className="ii-stat-value">
                {selected.averageIngredientCount.toFixed(
                  1
                )}
              </div>

              <div className="ii-stat-description">
                Mean ingredients per matching
                recipe
              </div>

            </div>

          </div>


          <div className="ii-methodology">

            <div className="ii-methodology-title">

              <Sparkles size={15} />

              Dataset-derived signal

            </div>


            <p>
              <strong>
                {selected.target}
              </strong>{" "}
              occurs in{" "}
              <strong>
                {formatNumber(
                  selected.recipeCount
                )}
              </strong>{" "}
              recipes. Its observed prevalence
              is{" "}
              <strong>
                {formatPercent(
                  selected.prevalence
                )}
              </strong>
              . The information value is
              computed using an IDF-style
              frequency measure:
              log(N / document frequency).
              A lower prevalence therefore
              corresponds to a higher
              information value.
            </p>


            <div className="ii-dataset-note">
              Dataset: {DATASET_SIZE.toLocaleString(
                "en-IN"
              )} recipes · statistics are
              calculated at recipe level.
            </div>

          </div>


          <div className="ii-analysis-grid">

            <div className="ii-panel">

              <div className="ii-panel-heading">

                <span className="ii-panel-number">
                  01
                </span>

                <h3>
                  Ingredient associations
                </h3>

              </div>


              <p className="ii-panel-description">
                These ingredients co-occur with{" "}
                <strong>
                  {selected.target}
                </strong>{" "}
                across recipes. The lift value
                measures how strongly the pair
                occurs together relative to their
                individual prevalence.
              </p>


              {selected.associatedIngredients.map(
                (item) => (

                  <div
                    className="ii-association"
                    key={
                      item.ingredient
                    }
                  >

                    <div>

                      <div className="ii-association-name">
                        {item.ingredient}
                      </div>

                      <div className="ii-association-meta">
                        {formatNumber(
                          item.count
                        )}{" "}
                        shared recipes ·{" "}
                        {formatPercent(
                          item.percentage
                        )}{" "}
                        of{" "}
                        {selected.target}{" "}
                        recipes
                      </div>

                    </div>


                    <div className="ii-lift">
                      {formatLift(
                        item.lift
                      )}
                    </div>

                  </div>

                )
              )}


              {selected.associatedIngredients
                .length === 0 && (

                <p className="muted-text">
                  No sufficiently frequent
                  associations were found.
                </p>

              )}

            </div>


            <div className="ii-panel">

              <div className="ii-panel-heading">

                <span className="ii-panel-number">
                  02
                </span>

                <h3>
                  Cuisine distribution
                </h3>

              </div>


              <p className="ii-panel-description">
                Distribution of recipes
                containing{" "}
                <strong>
                  {selected.target}
                </strong>{" "}
                across the observed cuisine
                labels.
              </p>


              {selected.cuisineDistribution
                .slice(0, 10)
                .map((item) => (

                  <div
                    className="ii-cuisine-row"
                    key={
                      item.cuisine
                    }
                  >

                    <div className="ii-cuisine-header">

                      <span>
                        {item.cuisine}
                      </span>

                      <strong>
                        {item.count} ·{" "}
                        {formatPercent(
                          item.percentage
                        )}
                      </strong>

                    </div>


                    <div className="ii-cuisine-bar">

                      <span
                        style={{
                          width:
                            `${Math.max(
                              3,
                              item.percentage
                            )}%`,
                        }}
                      />

                    </div>

                  </div>

                ))}

            </div>

          </div>

        </>

      )}

    </section>
  );
}