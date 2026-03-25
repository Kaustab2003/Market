# 📈 Trader Performance vs Market Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-K--Means-brightgreen.svg)

## 📖 Overview
This repository contains a comprehensive data science analysis exploring the relationship between broad market sentiment (Bitcoin Fear & Greed Index) and individual trader behavior/performance on the Hyperliquid platform. Built as a deliverable for the **Primetrade.ai** Data Science/Analytics Intern assignment.

## ❓ Problem Statement
**Objective**: Uncover quantitative patterns that can inform and improve smarter systematic trading strategies by analyzing how market sentiment affects execution behavior.
Specifically answering:
- Does performance (PnL, win rate, average sizing) differ between Fear vs. Greed regimes?
- Do traders change their frequency and directional bias based on sentiment?
- Can we cluster traders into specific behavioral archetypes (e.g., Scalpers vs. Infrequent traders) using Machine Learning?

## 🛠️ Tools Used
- **Python 3**: Core programming language.
- **Pandas & NumPy**: Data ingestion, cleaning, transformation, and feature engineering.
- **Scikit-Learn**: Implementing Unsupervised Machine Learning (`K-Means`) for behavioral trader segmentation.
- **Matplotlib & Seaborn**: Static data visualization and distribution plots.
- **Streamlit**: Building a responsive, interactive web dashboard showcasing real-time data metrics.
- **Jupyter Notebook**: Primary environment for Exploratory Data Analysis (EDA) and model prototyping.

## 📂 Project Structure
```text
Market/
├── app.py                     # Streamlit Interactive Dashboard script
├── analyze.py                 # Core Python execution script for terminal output
├── Trader_Analysis.ipynb      # Main Jupyter Notebook with step-by-step EDA & ML
├── fear_greed_index.csv       # Dataset 1: Daily Bitcoin Fear & Greed Index
├── historical_data.csv        # Dataset 2: Hyperliquid Historical Trade Data (>211k rows)
├── requirements.txt           # Python package dependencies
└── README.md                  # Project documentation
```

## ⚙️ How to Use (Local Setup)

**1. Clone the repository and install dependencies:**
Ensure you have Python 3.8+ installed. 
```bash
git clone https://github.com/Kaustab2003/Market.git
cd Market
pip install -r requirements.txt
```

**2. Launch the Interactive Web Dashboard (Bonus Deliverable):**
```bash
streamlit run app.py
```
*This opens an interactive dashboard in your browser at `http://localhost:8501` featuring global KPIs, dynamic performance charts, and the clustering archetype matrix.*

**3. Explore the Core Data Science Notebook:**
```bash
jupyter notebook
```
*Open `Trader_Analysis.ipynb` to view the comprehensive data preparation, feature engineering, and predictive modeling with line-by-line documentation.*

---

## 🧠 Methodology & Setup
1. **Data Alignment**: Ingested >211k rows of historical Hyperliquid trades. Cleaned `IST` timestamp variances and mapped every trade strictly to daily sentiment classifications (Fear, Neutral, Greed) using inner joins.
2. **Feature Engineering**: Built unified daily feature vectors grouping per-trader variables (`Daily_PnL`, `Win_Rate`, `Total_Longs`, `Total_Shorts`, `Avg_Trade_Size`). 
3. **Behavioral Clustering (Bonus Model)**: Extracted lifetime PnL and trade frequencies to build an unsupervised **K-Means Classifier**. Standardized the feature matrices using `StandardScaler` to segment global traders into mathematically distinct behavioral archetypes (`Standard Retail`, `Heavy Scalper`, `Sizeable Whale`).

## 📊 Key Insights
1. **Divergent Profitability in Extremes**: `Win_Rate` and overall `Daily_PnL` hit their highest margin during **Greed** days ($\sim$ 38.6% vs 32.9% in Fear). This confirms that high liquidity and retail momentum are easier regimes to extract alpha.
2. **Behavioral Scale-Down**: Average trade sizes paradoxically jump on fear days. The Long/Short ratio dramatically biases short during Fear. Retail capitulates, while whales execute massive discrete liquidations.
3. **Algorithmic Resilience**: "Frequent" profiles (Scalpers/HFT) maintain a resilient $>38\%$ win rate regardless of sentiment dumps, whereas "Infrequent" (directional/casual) traders drop to a statistically negative return expectancy during Extreme Fear.

## 💡 Actionable Strategy Output
Based strictly on the quantitative analysis, here are the inferred systematic rules of thumb:
- **Strategy Idea 1 - 'The Infrequent Pivot'**: Directional traders (executing $<10$ trades a day) must mathematically **hard-code size reductions by ~40%** during 'Fear' classifications to preserve capital, responding to their measured win-rate cliff edge.
- **Strategy Idea 2 - 'Volatility Amplification'**: High-frequency algorithmic archetypes ('Heavy Scalpers' cluster) should be paramaterized to dynamically **increase trade execution frequency** during 'Greed' regimes. Expanding volatility and thicker retail order books inherently boost their baseline probability matrix without adding directional exposure risk.
