import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_algorithms import NumPyMinimumEigensolver

# -------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------
st.set_page_config(page_title="Quantum-Inspired Portfolio Optimization")

st.title("Quantum-Inspired Portfolio Optimization")
st.write("A working application using real stock market data.")

# -------------------------------------------------
# User Inputs
# -------------------------------------------------
all_stocks = ["AAPL", "GOOG", "MSFT", "AMZN", "META", "TSLA", "NVDA"]

k = st.slider("Number of assets to select", 1, 5, 3)
lambda_risk = st.slider("Risk Aversion (λ)", 0.1, 1.5, 0.5)

# -------------------------------------------------
# Data Collection with Error Handling
# -------------------------------------------------
st.info("Fetching real stock market data...")

data = yf.download(
    all_stocks,
    period="1y",
    auto_adjust=True,
    progress=False
)

# Use only stocks that downloaded successfully
data = data["Close"].dropna(axis=1)

valid_stocks = list(data.columns)

if len(valid_stocks) < 2:
    st.error("Not enough stock data available. Please try again later.")
    st.stop()

# -------------------------------------------------
# Data Processing
# -------------------------------------------------
returns = data.pct_change(fill_method=None).dropna()

mu = returns.mean().values
sigma = returns.cov().values

# Validate user input
if k > len(valid_stocks):
    st.error("Selected number of assets exceeds available stock data.")
    st.stop()

# -------------------------------------------------
# Optimization
# -------------------------------------------------
if st.button("Optimize Portfolio"):

    qp = QuadraticProgram("Portfolio Optimization")

    for i in range(len(mu)):
        qp.binary_var(name=f"x{i}")

    qp.maximize(
        linear={f"x{i}": mu[i] for i in range(len(mu))},
        quadratic={
            (f"x{i}", f"x{j}"): -lambda_risk * sigma[i][j]
            for i in range(len(mu)) for j in range(len(mu))
        }
    )

    qp.linear_constraint(
        linear={f"x{i}": 1 for i in range(len(mu))},
        sense="==",
        rhs=k,
        name="asset_limit"
    )

    solver = NumPyMinimumEigensolver()
    optimizer = MinimumEigenOptimizer(solver)

    result = optimizer.solve(qp)

    selected_stocks = [
        valid_stocks[i]
        for i in range(len(mu))
        if result.x[i] == 1
    ]

    # -------------------------------------------------
    # Output
    # -------------------------------------------------
    st.success("Optimized Portfolio Generated")

    st.write("### Selected Stocks")
    st.write(selected_stocks)

    # Plot expected returns
    fig, ax = plt.subplots()
    ax.bar(valid_stocks, mu)
    ax.set_title("Expected Returns of Available Stocks")
    ax.set_ylabel("Expected Return")
    ax.set_xlabel("Stocks")
    plt.xticks(rotation=45)

    st.pyplot(fig)
