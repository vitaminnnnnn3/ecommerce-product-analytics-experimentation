# E-Commerce Product Analytics, Experimentation & AI Copilot Platform

[View Original Tableau Dashboard](https://public.tableau.com/views/GA-E-commerce/CustomerSegments?:language=en-US&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)

[View Hosted AI Analytics Copilot Demo](https://ecommerce-analytics-copilot.streamlit.app/)

[Read Full Project Case Study](reports/project_case_study.md)

## Overview

This project simulates the work of a product data scientist at an e-commerce company.

The goal is to analyze event-level customer behavior, diagnose conversion funnel drop-offs, identify product and customer opportunities, model future purchase propensity, and evaluate randomized marketing experiments.

The project combines:

- BigQuery SQL analytics engineering
- GA4 event-level data analysis
- Tableau executive dashboards
- Customer segmentation
- Purchase propensity modeling
- A/B testing and campaign experimentation
- AI-powered analytics copilot for natural-language KPI Q&A, metric documentation, executive summaries, and experiment interpretation
- Business recommendations for product and marketing teams

The core dataset is the Google Analytics 4 BigQuery E-Commerce Demo Dataset. For the experimentation module, the project uses the MineThatData Email Campaign dataset to evaluate conversion lift, revenue lift, confidence intervals, and segment-level treatment effects.

## Project Background & Contributions

This project is based on the open-source project
[E-Commerce Product Analytics, Experimentation & AI Copilot](https://github.com/pranavsp108/ecommerce-product-analytics-experimentation)
by pranavsp108.

This repository contains further development and technical improvements, including:

- Extended AI Analytics Copilot capabilities for natural-language analytics.
- Traffic source performance analysis with aggregation, ranking, and data validation.
- Reusable Bootstrap confidence interval utilities for revenue lift estimation.
- Holm multiple-testing adjustment for segment-level experiment analysis.
- Improved metric intent classification and exception handling.
- Expanded offline automated tests for analytics agents and Streamlit workflows.

The linked Tableau dashboard and hosted Streamlit demo are inherited from the upstream project. The modified source code, additional analysis, and automated tests are maintained in this repository.

---

## Business Problem

Leadership wants to improve e-commerce conversion, customer retention, and revenue.

This project answers the following product and business questions:

- Where do users drop off in the purchase funnel?
- Which traffic sources and devices drive stronger conversion and revenue?
- Which product categories generate revenue or create missed add-to-cart opportunities?
- Which customer cohorts retain after acquisition?
- Which customer segments should marketing prioritize?
- Which users are most likely to purchase in the future?
- Did the email campaign create incremental conversion and revenue lift?
- What product, merchandising, and marketing actions should leadership prioritize?

---

## Key Results

### Product Analytics

| Metric | Value |
|---|---:|
| Revenue | $362.17K |
| Sessions | 360,129 |
| Active Users | 270,154 |
| Purchase Conversion Rate | 1.35% |
| Average Order Value | $68.88 |
| Cart Abandonment Rate | 21.08% |

### Funnel Insights

- Only 21.4% of sessions reached a product-view event, making product discovery the largest early-funnel gap.
- Product view to add-to-cart conversion was 19.7%.
- Add-to-cart to checkout conversion was strong at 73.1%.
- Checkout to purchase conversion dropped to 43.7%, indicating remaining checkout friction.
- Mobile slightly outperformed desktop and tablet in session-to-purchase conversion.

### Category Insights

- Revenue was concentrated in a small set of categories.
- Apparel generated approximately $127K in revenue.
- Apparel and Shop by Brand showed strong monetization efficiency.
- High-view categories with weak add-to-cart behavior created merchandising and product-page optimization opportunities.

### Customer Segmentation

- Low-activity users were the largest segment, with 183.3K users and no observed revenue.
- One-time buyers drove the largest revenue share, contributing approximately $192.5K, or 53.1% of revenue.
- High-value customers represented only 407 users but generated approximately $136.6K, or 37.7% of revenue.
- Repeat buyers were small in count but had higher revenue efficiency than one-time buyers.
- Cart and checkout abandoners represent high-intent recovery opportunities.

### Purchase Propensity Modeling

| Model | ROC-AUC | PR-AUC | PR-AUC Lift vs Baseline |
|---|---:|---:|---:|
| Logistic Regression | 0.846 | 0.031 | 12.4x |
| Random Forest | 0.847 | 0.040 | 15.8x |

Additional lift results:

| Audience | Purchase Rate | Lift vs Baseline |
|---|---:|---:|
| Top 1% scored users | 6.27% | 24.7x |
| Top 2% scored users | 4.50% | 17.7x |
| Top 5% scored users | 2.50% | 9.9x |
| Top 10% scored users | 1.76% | 6.9x |

The model is best interpreted as a purchase-propensity ranking system rather than a strict binary classifier.

### Experimentation Results

| Comparison | Conversion Lift | Relative Lift | Revenue/User Lift | Revenue Lift 95% CI |
|---|---:|---:|---:|---:|
| Mens E-Mail vs Control | +0.68 pp | +118.8% | +$0.77 | $0.48 to $1.05 |
| Womens E-Mail vs Control | +0.31 pp | +54.3% | +$0.42 | $0.16 to $0.68 |
| Any E-Mail vs Control | +0.50 pp | +86.5% | +$0.60 | $0.38 to $0.82 |

The email campaign produced statistically significant conversion and revenue lift. Mens E-Mail was the strongest overall campaign variant.

---

## Dashboard Screenshots

### Executive Overview

![Executive Overview Dashboard](images/executive_overview_dashboard.png)

### Funnel Analysis

![Funnel Analysis Dashboard](images/funnel_analysis_dashboard.png)

### Category Performance

![Category Performance Dashboard](images/category_performance_dashboard.png)

### Cohort Retention

![Cohort Retention Dashboard](images/cohort_retention_dashboard.png)

### Customer Segments

![Customer Segments Dashboard](images/customer_segments_dashboard.png)

---

## Project Architecture

```mermaid
flowchart LR
    A[GA4 BigQuery E-Commerce Demo Dataset] --> B[BigQuery SQL Analytics Layer]
    B --> C[Staging Tables]
    C --> D[Intermediate Session and User Tables]
    D --> E[Analytics Mart Tables]

    E --> F[Tableau Export Tables]
    E --> G[Python Analysis Notebooks]
    E --> H[ML Feature Export]

    F --> I[Tableau Dashboards]
    G --> J[Data Quality EDA]
    H --> K[Purchase Propensity Modeling]
    G --> L[Customer Segmentation Analysis]

    M[MineThatData Email Campaign Dataset] --> N[Experimentation Notebook]
    N --> O[Experiment Lift Outputs]

    K --> P[Model Metrics, Lift Tables, Scored Users]
    I --> Q[Dashboard Screenshots]
    F --> R[CSV Analytics Outputs]
    O --> R
    P --> R

    R --> S[AI-Powered Analytics Copilot]
    T[Knowledge Base: Metric Definitions, SQL Logic, Methodology Notes] --> S
    U[OpenAI API] --> S
    V[SentenceTransformers + FAISS] --> S

    S --> W[Natural-Language KPI & Traffic Source Analysis]
    S --> X[Metric & Methodology RAG]
    S --> Y[Executive Summary Generator]
    S --> Z[Experiment Analyst]

    I --> AA[Business Recommendations]
    K --> AA
    O --> AA
    S --> AA
```
---

## AI-Powered Analytics Copilot

The project includes a GenAI layer that turns the analytics outputs into an interactive business assistant for product, marketing, and executive stakeholders.

The copilot supports four workflows:

1. **Executive Summary**
   - Generates stakeholder-ready summaries from Tableau export files, model outputs, and experiment results.

2. **Experiment Analyst**
   - Interprets treatment-control results, conversion lift, revenue-per-user lift, bootstrap confidence intervals, and rollout recommendations.

3. **Metric & Methodology Q&A**
   - Uses retrieval-augmented generation over project documentation to answer questions about metric definitions, SQL logic, dashboard methodology, modeling assumptions, and experiment design.

4. **Ask Your Metrics**
   - Answers natural-language questions over curated KPI, category, customer segment, traffic source, model, and experiment output files.
   - Supports traffic source performance analysis by aggregating sessions, transactions, and revenue, calculating conversion rates, and ranking traffic sources by revenue.

### AI Stack

- Streamlit for the app interface
- OpenAI API for reasoning and summarization
- SentenceTransformers for local document embeddings
- FAISS for vector search
- Pandas for structured output handling
- Saved markdown demo outputs for no-key public demos

The app includes **Demo Mode**, allowing users to view saved AI-generated examples without entering an API key or making live OpenAI calls.

### AI Copilot Screenshots

#### Executive Summary Generator
![AI Executive Summary](images/ai_copilot_executive_summary.png)

#### Experiment Analyst
![AI Experiment Analyst](images/ai_copilot_experiment_analyst.png)

#### Metric & Methodology Q&A
![AI RAG Q&A](images/ai_copilot_rag_qa.png)

#### Ask Your Metrics
![AI Ask Your Metrics](images/ai_copilot_ask_metrics.png)

## Installation & Usage

### Requirements

- Python 3.11 is the development version used for this project.
- Install the Python dependencies listed in `requirements.txt`.

### Setup

From the project root, create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

On Git Bash:

```bash
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run ai_copilot/app.py
```

The application provides four workflows: Executive Summary, Experiment Analyst, Metric & Methodology Q&A, and Ask Your Metrics.

Demo Mode displays saved example outputs without making live OpenAI API calls. Live model access requires an appropriately configured API key and API access.

## Testing & Validation

Run the offline test suite from the project root:

```bash
python -m unittest discover -s ai_copilot/tests -v
```

The current local test suite has passed 47 tests. Coverage includes experiment data validation, Bootstrap utilities, Holm adjustment, metric-agent behavior, LLM client request construction, and Streamlit error handling.

These tests use mocked model responses where appropriate. Passing offline tests does not establish that a live OpenAI API request succeeds or that a real model consistently follows the statistical interpretation rules.

## Experimentation Methodology

### Revenue Lift and Bootstrap Confidence Intervals

The revenue analysis estimates the difference in mean revenue per user between treatment and control groups. The reusable implementation in `ai_copilot/src/bootstrap.py` independently resamples each group with replacement and constructs a percentile-based 95% confidence interval from the bootstrap differences.

The implementation defaults to 5,000 resamples and a random seed of 42. Input validation rejects empty arrays, multidimensional inputs, non-finite values, and invalid resampling counts.

### Multiple Comparisons

Segment-level conversion p-values are adjusted using the Holm procedure implemented in `ai_copilot/src/multiple_testing.py`. The current analysis treats the 30 segment-level comparisons as one adjustment family.

In the current exported results, 22 comparisons have raw p-values below 0.05, while 10 remain significant after Holm adjustment. These counts describe the current dataset and analysis configuration; they do not establish that every remaining finding is practically important or that every non-significant finding has no effect.

## Limitations

- The reported Bootstrap intervals have been checked against the existing exported results, but statistical coverage has not been independently established through a simulation study.
- Segment-level findings are exploratory and may be sensitive to the definition of the hypothesis-testing family.
- Statistical significance does not by itself establish business value or justify a full campaign rollout.
- Demo Mode uses saved example responses. Live OpenAI API behavior has not yet been verified end to end.
- The local test suite and dependency checks passed in the existing development environment. A clean-environment installation has not yet been independently validated.
