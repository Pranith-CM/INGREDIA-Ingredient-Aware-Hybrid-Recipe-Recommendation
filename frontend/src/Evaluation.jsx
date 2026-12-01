import {
  BarChart3,
  FlaskConical,
  TrendingUp,
  GitBranch,
} from "lucide-react";

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";

import "./Evaluation.css";

const mainEvaluation = [
  {
    metric: "Precision@5",
    baseline: 0.452,
    proposed: 0.754,
  },
  {
    metric: "Recall@10",
    baseline: 0.148102,
    proposed: 0.305319,
  },
  {
    metric: "NDCG@10",
    baseline: 0.915923,
    proposed: 0.969763,
  },
  {
    metric: "Ingredient Coverage",
    baseline: 0.50784,
    proposed: 0.646779,
  },
  {
    metric: "Feasibility",
    baseline: 0.0975,
    proposed: 0.213,
  },
];

const ablationEvaluation = [
  {
    configuration: "Full Proposed",
    precision: 0.7025,
    recall: 0.305319,
    ndcg: 0.969763,
    coverage: 0.646779,
    feasibility: 0.213,
  },
  {
    configuration: "- Semantic Matching",
    precision: 0.7,
    recall: 0.305771,
    ndcg: 0.969318,
    coverage: 0.647927,
    feasibility: 0.214,
  },
  {
    configuration: "- Ingredient Importance",
    precision: 0.669,
    recall: 0.287441,
    ndcg: 0.964779,
    coverage: 0.63393,
    feasibility: 0.203,
  },
  {
    configuration: "- Cooking Process",
    precision: 0.706,
    recall: 0.306274,
    ndcg: 0.971466,
    coverage: 0.649081,
    feasibility: 0.2145,
  },
  {
    configuration: "- Feasibility Re-ranking",
    precision: 0.61,
    recall: 0.234828,
    ndcg: 0.954154,
    coverage: 0.602136,
    feasibility: 0.1665,
  },
];

const percentage = (value) =>
  `${(Number(value) * 100).toFixed(0)}%`;

const tooltipFormatter = (value) => [
  `${(Number(value) * 100).toFixed(2)}%`,
];

function EvaluationView() {
  return (
    <section className="evaluation-section">
      {/* HERO */}
      <div className="evaluation-hero">
        <div className="evaluation-hero-icon">
          <BarChart3 size={25} />
        </div>

        <div>
          <div className="evaluation-eyebrow">
            MODEL EVALUATION
          </div>

          <h1>Evaluation results.</h1>

          <p>
            Quantitative evaluation of the proposed hybrid recipe
            recommendation framework against the baseline system.
            Here 'pp' means Percentage Points.
          </p>
        </div>
      </div>

      {/* SUMMARY */}
      <div className="evaluation-summary">
        <div className="evaluation-summary-card">
          <div className="evaluation-summary-icon">
            <TrendingUp size={19} />
          </div>

          <div>
            <span>Precision@5</span>
            <strong>75.40%</strong>
            <small>+30.20 pp</small>
          </div>
        </div>

        <div className="evaluation-summary-card">
          <div className="evaluation-summary-icon">
            <BarChart3 size={19} />
          </div>

          <div>
            <span>Recall@10</span>
            <strong>30.53%</strong>
            <small>+15.72 pp</small>
          </div>
        </div>

        <div className="evaluation-summary-card">
          <div className="evaluation-summary-icon">
            <GitBranch size={19} />
          </div>

          <div>
            <span>NDCG@10</span>
            <strong>96.98%</strong>
            <small>+5.38 pp</small>
          </div>
        </div>

        <div className="evaluation-summary-card">
          <div className="evaluation-summary-icon">
            <FlaskConical size={19} />
          </div>

          <div>
            <span>Ingredient Coverage</span>
            <strong>64.68%</strong>
            <small>+13.89 pp</small>
          </div>
        </div>
      </div>

      {/* BASELINE VS PROPOSED */}
      <div className="evaluation-panel">
        <div className="evaluation-panel-header">
          <div>
            <div className="evaluation-panel-label">
              PRIMARY EVALUATION
            </div>

            <h2>Baseline vs Proposed</h2>

            <p>
              Comparison of the baseline recommendation approach
              against the proposed hybrid ranking framework.
            </p>
          </div>
        </div>

        <div className="evaluation-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={mainEvaluation}
              margin={{
                top: 20,
                right: 25,
                left: 5,
                bottom: 55,
              }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                vertical={false}
              />

              <XAxis
                dataKey="metric"
                tick={{ fontSize: 11 }}
                interval={0}
                angle={-15}
                textAnchor="end"
                height={70}
              />

              <YAxis
                domain={[0, 1]}
                tickFormatter={percentage}
                tick={{ fontSize: 11 }}
              />

              <Tooltip
                formatter={tooltipFormatter}
                contentStyle={{
                  borderRadius: "10px",
                  border: "1px solid rgba(128,128,128,0.25)",
                }}
              />

              <Legend />

              <Bar
                dataKey="baseline"
                name="Baseline"
                fill="#618bd4"
                radius={[4, 4, 0, 0]}
              />

              <Bar
                dataKey="proposed"
                name="Proposed"
                fill="#b91c1c"
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="evaluation-table-wrap">
          <table className="evaluation-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Baseline</th>
                <th>Proposed</th>
                <th>Improvement (pp)</th>
              </tr>
            </thead>

            <tbody>
              <tr>
                <td>Precision@5</td>
                <td>45.20%</td>
                <td className="proposed-value">75.40%</td>
                <td className="improvement">+30.20</td>
              </tr>

              <tr>
                <td>Recall@10</td>
                <td>14.81%</td>
                <td className="proposed-value">30.53%</td>
                <td className="improvement">+15.72</td>
              </tr>

              <tr>
                <td>NDCG@10</td>
                <td>91.59%</td>
                <td className="proposed-value">96.98%</td>
                <td className="improvement">+5.38</td>
              </tr>

              <tr>
                <td>Ingredient Coverage</td>
                <td>50.78%</td>
                <td className="proposed-value">64.68%</td>
                <td className="improvement">+13.89</td>
              </tr>

              <tr>
                <td>Feasibility</td>
                <td>9.75%</td>
                <td className="proposed-value">21.30%</td>
                <td className="improvement">+11.55</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* ABLATION */}
      <div className="evaluation-panel">
        <div className="evaluation-panel-header">
          <div>
            <div className="evaluation-panel-label">
              COMPONENT ANALYSIS
            </div>

            <h2>Ablation study</h2>

            <p>
              Effect of removing individual components from the
              proposed recommendation framework.
            </p>
          </div>
        </div>

        <div className="evaluation-chart ablation-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={ablationEvaluation}
              margin={{
                top: 20,
                right: 25,
                left: 5,
                bottom: 90,
              }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                vertical={false}
              />

              <XAxis
                dataKey="configuration"
                tick={{ fontSize: 10 }}
                interval={0}
                angle={-25}
                textAnchor="end"
                height={105}
              />

              <YAxis
                domain={[0, 1]}
                tickFormatter={percentage}
                tick={{ fontSize: 11 }}
              />

              <Tooltip
                formatter={tooltipFormatter}
                contentStyle={{
                  borderRadius: "10px",
                  border: "1px solid rgba(128,128,128,0.25)",
                }}
              />

              <Legend />

              <Bar
                dataKey="precision"
                name="P@10"
                fill="#b91c1c"
                radius={[3, 3, 0, 0]}
              />

              <Bar
                dataKey="recall"
                name="R@10"
                fill="#7ed988"
                radius={[3, 3, 0, 0]}
              />

              <Bar
                dataKey="ndcg"
                name="NDCG@10"
                fill="#374151"
                radius={[3, 3, 0, 0]}
              />

              <Bar
                dataKey="coverage"
                name="Coverage"
                fill="#9d9b35"
                radius={[3, 3, 0, 0]}
              />

              <Bar
                dataKey="feasibility"
                name="Feasibility"
                fill="#5b4b2a"
                radius={[3, 3, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="evaluation-table-wrap">
          <table className="evaluation-table ablation-table">
            <thead>
              <tr>
                <th>Configuration</th>
                <th>P@10</th>
                <th>R@10</th>
                <th>NDCG@10</th>
                <th>Coverage</th>
                <th>Feasibility</th>
              </tr>
            </thead>

            <tbody>
              {ablationEvaluation.map((row) => (
                <tr key={row.configuration}>
                  <td>{row.configuration}</td>
                  <td>{(row.precision * 100).toFixed(2)}%</td>
                  <td>{(row.recall * 100).toFixed(2)}%</td>
                  <td>{(row.ndcg * 100).toFixed(2)}%</td>
                  <td>{(row.coverage * 100).toFixed(2)}%</td>
                  <td>{(row.feasibility * 100).toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* ABLATION METRICS HEATMAP */}
      <div className="evaluation-panel">
        <div className="evaluation-panel-header">
          <div>
            <div className="evaluation-panel-label">
              METRIC DISTRIBUTION
            </div>
            <h2>Ablation metrics heatmap</h2>
            <p>
              Compare evaluation metrics across system configurations.
              Color intensity is normalized separately for each metric.
            </p>
          </div>
        </div>

        <div className="evaluation-heatmap-wrap">
          <table className="evaluation-heatmap">
            <thead>
              <tr>
                <th scope="col">Configuration</th>
                <th scope="col">Precision</th>
                <th scope="col">Recall</th>
                <th scope="col">NDCG</th>
                <th scope="col">Coverage</th>
                <th scope="col">Feasibility</th>
              </tr>
            </thead>
            <tbody>
              {ablationEvaluation.map((row) => {
                const metrics = [
                  { name: "Precision", key: "precision", value: row.precision },
                  { name: "Recall", key: "recall", value: row.recall },
                  { name: "NDCG", key: "ndcg", value: row.ndcg },
                  { name: "Coverage", key: "coverage", value: row.coverage },
                  { name: "Feasibility", key: "feasibility", value: row.feasibility },
                ];

                return (
                  <tr key={row.configuration}>
                    <th scope="row">{row.configuration}</th>
                    {metrics.map(({ name, key, value }) => {
                      const values = ablationEvaluation.map(
                        (item) => item[key]
                      );
                      const minValue = Math.min(...values);
                      const maxValue = Math.max(...values);
                      const normalized =
                        maxValue === minValue
                          ? 0.5
                          : (value - minValue) / (maxValue - minValue);

                      return (
                        <td
                          key={name}
                          className="evaluation-heatmap-cell"
                          style={{
                            backgroundColor: `rgba(185, 28, 28, ${
                              0.12 + normalized * 0.78
                            })`,
                            color: normalized >= 0.45 ? "#ffffff" : "inherit",
                          }}
                          title={`${name}: ${(value * 100).toFixed(2)}%`}
                        >
                          {(value * 100).toFixed(2)}%
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="evaluation-heatmap-legend">
          <span>Lower within metric</span>
          <div className="evaluation-heatmap-gradient" />
          <span>Higher within metric</span>
        </div>

        <p className="evaluation-heatmap-footnote">
          Values are taken from the existing ablation results. Color intensity
          indicates relative position within each metric's observed range,
          not statistical significance.
        </p>
      </div>

      {/* METHODOLOGY */}
      <div className="evaluation-note">
        <div className="evaluation-note-icon">
          <FlaskConical size={19} />
        </div>

        <div>
          <h3>Evaluation methodology</h3>

          <p>
            The evaluation uses 200 held-out cases with a candidate
            pool of 100 recipes. KNN is used for candidate retrieval,
            followed by hybrid multi-factor re-ranking using TF-IDF,
            semantic similarity, ingredient importance, cooking
            process compatibility, and feasibility.
          </p>

          <p>
            Results are reported as an offline evaluation proxy rather
            than human-annotated relevance judgments.
          </p>
        </div>
      </div>
    </section>
  );
}

export default EvaluationView;