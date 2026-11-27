"""Load validated experiment exports before asking an LLM to interpret them."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.llm_client import call_llm


BASE_DIR = Path(__file__).resolve().parents[2]


class ExperimentDataError(ValueError):
    """Experiment exports are missing or unsuitable for interpretation."""


# These columns are the minimum evidence needed by the experiment analyst.
COMPARISON_NUMERIC = (
    "treatment_users", "control_users", "treatment_buyers", "control_buyers",
    "treatment_conversion_rate", "control_conversion_rate",
    "absolute_conversion_lift", "relative_conversion_lift", "conversion_p_value",
    "treatment_revenue_per_user", "control_revenue_per_user", "revenue_per_user_lift",
)
TABLE_SPECS = {
    "experiment_group_summary.csv": (
        ("segment",), ("users", "buyers", "conversion_rate", "revenue_per_user"),
    ),
    "experiment_lift_results.csv": (("comparison",), COMPARISON_NUMERIC),
    "experiment_revenue_bootstrap_ci.csv": (
        ("comparison",), ("mean_diff", "ci_lower", "ci_upper"),
    ),
    "experiment_segment_lift.csv": (
    ("segment_variable", "segment_value", "comparison"),
    COMPARISON_NUMERIC + (
        "conversion_p_value_holm",
        "is_significant_05",
        "is_significant_holm_05",
    ),
),
}


def safe_read_csv(path: Path) -> pd.DataFrame:
    """Fail before the API call rather than send missing data to the model."""
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ExperimentDataError(f"Cannot read experiment data: {path.name}.") from exc


def validate_experiment_table(df: pd.DataFrame, filename: str) -> None:
    """Validate core columns, units and arithmetic; do not recompute inference."""
    keys, numeric = TABLE_SPECS[filename]

    def require(condition: bool, detail: str) -> None:
        if not condition:
            raise ExperimentDataError(f"{filename}: {detail}")

    require(not df.empty, "table is empty.")
    missing = set(keys + numeric) - set(df.columns)
    require(not missing, f"missing required columns: {', '.join(sorted(missing))}.")
    for column in keys:
        require(bool(df[column].notna().all()), f"{column} contains missing labels.")
        require(bool(df[column].astype(str).str.strip().ne('').all()),
                f"{column} contains blank labels.")
    require(not df.duplicated(list(keys)).any(), "duplicate experiment keys.")

    values = {}
    for column in numeric:
        series = pd.to_numeric(df[column], errors="coerce")
        require(bool(np.isfinite(series).all()), f"{column} must contain finite numbers.")
        values[column] = series

    if filename == "experiment_revenue_bootstrap_ci.csv":
        require(bool((values["ci_lower"] <= values["ci_upper"]).all()),
                "ci_lower must not exceed ci_upper.")
        return

    prefixes = ("",) if filename == "experiment_group_summary.csv" else ("treatment_", "control_")
    for prefix in prefixes:
        users, buyers = values[prefix + "users"], values[prefix + "buyers"]
        require(bool(((users > 0) & (users % 1 == 0)).all()),
                f"{prefix}users must be positive integer counts.")
        require(bool(((buyers >= 0) & (buyers <= users) & (buyers % 1 == 0)).all()),
                f"{prefix}buyers must be integer counts between zero and users.")
        scale = 100 if not prefix else 1
        rate = values[prefix + "conversion_rate"]
        require(bool(((rate >= 0) & (rate <= scale)).all()),
                f"{prefix}conversion_rate must be between 0 and {scale}.")
        require(bool(np.isclose(rate, buyers / users * scale, rtol=1e-5, atol=1e-8).all()),
                f"{prefix}conversion_rate disagrees with buyer/user counts or expected units.")

    if prefixes != ("",):
        require(bool(values["conversion_p_value"].between(0, 1).all()),
                "conversion_p_value must be between 0 and 1.")
        if filename == "experiment_segment_lift.csv":
            holm_p = values["conversion_p_value_holm"]

            require(
                bool(holm_p.between(0, 1).all()),
                "conversion_p_value_holm must be between 0 and 1.",
            )

            require(
                bool(
                    (holm_p >= values["conversion_p_value"] - 1e-12).all()
                ),
                "Holm-adjusted p-values must not be smaller than raw p-values.",
            )

            raw_flag = df["is_significant_05"]
            holm_flag = df["is_significant_holm_05"]

            for column, flag in (
                ("is_significant_05", raw_flag),
                ("is_significant_holm_05", holm_flag),
            ):
                require(
                    bool(flag.isin([True, False, 0, 1]).all()),
                    f"{column} must contain boolean values.",
                )

            require(
                bool(
                    (
                        raw_flag.astype(bool)
                        == (values["conversion_p_value"] < 0.05)
                    ).all()
                ),
                "is_significant_05 disagrees with raw p-values.",
            )

            require(
                bool(
                    (
                        holm_flag.astype(bool)
                        == (holm_p < 0.05)
                    ).all()
                ),
                "is_significant_holm_05 disagrees with Holm-adjusted p-values.",
            )
        control_rate = values["control_conversion_rate"]
        treatment_rate = values["treatment_conversion_rate"]
        relative_lift = values["relative_conversion_lift"]

        require(
            bool(
                np.isfinite(relative_lift).all()
                and (
                    (control_rate > 0)
                    | np.isclose(relative_lift, 0, rtol=0, atol=1e-8)
                ).all()
            ),
            "relative_conversion_lift must be finite and defined when control conversion is positive.",
        )

        defined = control_rate > 0
        expected_relative_lift = (
            treatment_rate[defined] / control_rate[defined] - 1
        )

        require(
            bool(
                np.isclose(
                    relative_lift[defined],
                    expected_relative_lift,
                    rtol=1e-5,
                    atol=1e-8,
                ).all()
            ),
            "relative_conversion_lift disagrees with treatment and control conversion rates.",
        )
        for result, treatment, control in (
            ("absolute_conversion_lift", "treatment_conversion_rate", "control_conversion_rate"),
            ("revenue_per_user_lift", "treatment_revenue_per_user", "control_revenue_per_user"),
        ):
            require(bool(np.isclose(values[result], values[treatment] - values[control],
                                    rtol=1e-5, atol=1e-8).all()),
                    f"{result} disagrees with treatment minus control.")


def dataframe_preview(df: pd.DataFrame, max_rows: int = 15) -> str:
    # CSV avoids pandas.to_markdown's optional tabulate dependency.
    return "```csv\n" + df.head(max_rows).to_csv(index=False, float_format="%.10g") + "```"


def build_experiment_context() -> str:
    tables = {}
    for filename in TABLE_SPECS:
        df = safe_read_csv(BASE_DIR / "outputs" / filename)
        validate_experiment_table(df, filename)
        tables[filename] = df

    lift_keys = set(tables["experiment_lift_results.csv"]["comparison"])
    ci_keys = set(tables["experiment_revenue_bootstrap_ci.csv"]["comparison"])
    if lift_keys != ci_keys:
        raise ExperimentDataError("Revenue CI comparisons do not match experiment lift comparisons.")

    context_parts = [
        "Data units and interpretation limits:\n"
        "- Group Summary conversion_rate is a percentage (1.25 means 1.25%).\n"
        "- Lift Results and Segment Lift conversion rates are proportions "
        "(0.0125 means 1.25%). Multiply absolute_conversion_lift by 100 for percentage points.\n"
        "- relative_conversion_lift is a ratio: 1.188 means +118.8%, not +1.188%. "
        "A missing relative lift is undefined; do not invent a value.\n"
        "- revenue_per_user_lift and revenue CI bounds are absolute revenue per user "
        "differences, not percentages. mean_diff is the bootstrap mean difference; "
        "it need not exactly equal the observed revenue_per_user_lift.\n"
        "- The source notebook uses 5,000 bootstrap resamples, seed 42, and the "
        "2.5th/97.5th percentiles for a 95% revenue CI. "
        "These settings describe the notebook, not verified CSV provenance.\n"
        "- Conversion p-values are unadjusted; multiple comparisons and exploratory "
        "segments require caution. A significant result alone does not justify rollout.\n"
        "- Statistics were computed upstream. Do not claim to have rerun tests, "
        "validated randomization, or established profitability from these exports."
    ]
    labels = ("Experiment Group Summary", "Experiment Lift Results",
              "Experiment Revenue Bootstrap CI", "Experiment Segment Lift")
    for label, (filename, df) in zip(labels, tables.items()):
        if filename == "experiment_segment_lift.csv":
            df = df.sort_values("revenue_per_user_lift", ascending=False)
        context_parts.append(f"\n## {label}\nSource: outputs/{filename}")
        context_parts.append(f"Showing {min(20, len(df))} of {len(df)} rows.")
        if len(df) > 20:
            context_parts.append(
                "This is a partial table. Segment rows are ranked by revenue_per_user_lift "
                "descending; this selection favors high observed lifts. "
                "Do not generalize to omitted rows."
            )
        context_parts.append(dataframe_preview(df, max_rows=20))
    return "\n".join(context_parts)


def answer_experiment_question(
    question: str,
    user_api_key: str | None = None,
) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a non-empty experiment question.")
    context = build_experiment_context()
    prompt_path = BASE_DIR / "ai_copilot/prompts/experiment_analyst_prompt.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8")
    user_prompt = f"""
User question:
{question.strip()}

Experiment data:
{context}

Answer the user's question using only the experiment data above.
"""
    return call_llm(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
        max_output_tokens=1000,
        user_api_key=user_api_key,
    )
