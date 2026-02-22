import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from scipy.stats import gaussian_kde

# App title
st.set_page_config(page_title="3D Risk Density Surface Engine", layout="wide")
st.title("3D Risk Density Surface Engine")

# Sidebar controls
default_conf = 0.95
default_sims = 5000
confidence = st.sidebar.slider("Confidence Level", 0.90, 0.999, default_conf, 0.001)
sim_size = st.sidebar.slider("Simulation Size", 1000, 50000, default_sims, 1000)


st.sidebar.markdown("---")
st.sidebar.header("Simulation Parameters")
mean_return = st.sidebar.slider("Mean Return (%)", -5.0, 15.0, 5.0, 0.1) / 100
volatility = st.sidebar.slider("Volatility (%)", 1.0, 50.0, 15.0, 0.1) / 100

np.random.seed(42)
returns = np.random.normal(loc=mean_return, scale=volatility, size=sim_size)

window = 50 if sim_size > 1000 else max(5, sim_size // 100)
rolling_vol = pd.Series(returns).rolling(window=window, min_periods=1).std().values
mean_vol = np.nanmean(rolling_vol[np.isfinite(rolling_vol)])
finite_vol = np.nan_to_num(rolling_vol, nan=mean_vol, posinf=mean_vol, neginf=mean_vol)

df = pd.DataFrame({
    'Return': returns,
    'Volatility': finite_vol
})

values = np.vstack([df['Return'], df['Volatility']])
kde = gaussian_kde(values)

ret_grid = np.linspace(df['Return'].min(), df['Return'].max(), 60)
vol_grid = np.linspace(df['Volatility'].min(), df['Volatility'].max(), 60)
RET, VOL = np.meshgrid(ret_grid, vol_grid)
positions = np.vstack([RET.ravel(), VOL.ravel()])
Z = kde(positions).reshape(RET.shape)

surface = go.Surface(
	x=RET, y=VOL, z=Z,
	colorscale='RdBu',  # blue to red
	reversescale=True,
	colorbar=dict(title='Risk Density'),
	showscale=True,
	opacity=0.95
)
layout = go.Layout(
	title="Risk Density Surface",
	scene=dict(
		xaxis_title='Return',
		yaxis_title='Volatility',
		zaxis_title='Risk Density',
		camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
	),
	margin=dict(l=0, r=0, b=0, t=40),
	autosize=True,
)
fig = go.Figure(data=[surface], layout=layout)


# Streamlit Plotly chart
st.plotly_chart(fig, use_container_width=True)

# --- Risk Metrics Panel ---
# Value at Risk (VaR)
var = np.percentile(returns, (1 - confidence) * 100)
# Conditional Value at Risk (CVaR)
cvar = returns[returns <= var].mean()
# Tail probability (probability of loss worse than VaR)
tail_prob = np.mean(returns <= var)

st.markdown("---")
st.header("Risk Metrics")
col1, col2, col3 = st.columns(3)
col1.metric("VaR", f"{var:.4f}")
col2.metric("CVaR", f"{cvar:.4f}")
col3.metric("Tail Probability", f"{tail_prob:.4%}")

