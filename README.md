# Data Science Analytics Intern Assignment - Primetrade.ai

## Setting up the Environment

You can easily explore this analysis step-by-step using the provided Jupyter Notebook.

**Prerequisites**:
- Python 3.8+
- Requirements included in `requirements.txt`

**Installation**:
1. Clone this repository to your local machine.
2. Open a terminal in the folder and run: 
   ```bash
   pip install -r requirements.txt
   ```
3. **(Bonus Check) Launch the Interactive Dashboard**:
   ```bash
   streamlit run app.py
   ```
   *This loads a full exploratory web app encompassing charts, K-Means inferences, and live KPIs.*

4. **Review the Core Notebook**:
   ```bash
   jupyter notebook
   ```
4. Open `Trader_Analysis.ipynb` and run all cells sequentially. 

---

## Short Write-up

### 1. Methodology
- **Data Load & Preparation**: Imported the Hyperliquid Trade Data (211k rows) and the historical Crypto Fear & Greed index. Datestamps were unified into a daily index. 
- **Feature Engineering**: Compiled daily statistical aggregates containing `Daily_PnL`, `Win_Rate`, `Avg_Trade_Size`, `Total_Trades`, and `LS_Ratio` (Long/Short ratio). Due to the explicit absence of numerical "Leverage", the `Avg_Trade_Size` serves as our primary sizing/risk proxy.
- **Segmentation**: Classified broad market sentiment into **Fear**, **Greed**, and **Neutral** using substring masks. Traders were classified into groups such as **Frequent vs Infrequent** (>10 trades/day). 
- **Bonus Modeling**: We achieved behavioral archetyping via **K-Means Clustering**, reducing trader multi-dimensional traits into 3 fundamental behaviors (Scalpers/HFT, Whales, Cautious Retail).

### 2. Key Insights
1. **Divergent Profitability in Extremes**: `Win_Rate` and overall `Daily_PnL` hit their highest margin during **Greed** days ($\sim$ 38.6% vs 32.9% in Fear). This implies the abundance of retail/liquidity leads to greater trend momentum exploitation.
2. **Behavioral Scale-Down on Fear**: Average Trade Size surprisingly jumps on fear days, hinting at larger liquidation spikes or whale repositioning rather than regular user growth. However, Long/Short ratio dramatically biases short during Fear.
3. **Frequent Scalpers Outperform the Macro**: "Frequent" traders maintain over a 38% win rate relatively unphased by heavy sentiment drops, whereas "Infrequent" (directional/casual) traders get chopped out when sentiment crashes to Extreme Fear (averaging negative PnL).

### 3. Strategy Recommendations (Actionable Output)
Based on quantitative evidence:
- **Strategy Idea 1: The "Infrequent Pivot"**: Casual/Directional traders (those trading $\le$ 10 times a day) should have **hard-coded size reductions** by ~40% during 'Fear' classifications to preserve capital, as their win rates drop off a cliff edge (from >30% in Greed to 27% in Fear). 
- **Strategy Idea 2: Scalper Volatility Amplification**: "Frequent" profiles actually witness stable win rates. A market-making/mean-reversion algorithmic setup should geometrically increase transaction frequency during 'Greed' days to exploit thicker spreads, capturing maximal volume. 
