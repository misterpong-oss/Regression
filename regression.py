# app.py
# Streamlit app: spreadsheet-like data capture + multivariate linear & nonlinear regression
#
# Install:
#   pip install streamlit pandas numpy statsmodels scipy matplotlib
#
# Run:
#   streamlit run app.py

import io
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import statsmodels.api as sm
from scipy.optimize import curve_fit


# -----------------------------
# Models
# -----------------------------
G_DEFAULT = 9.81  # m/s^2


def projectile_airtime(v: np.ndarray, theta_deg: np.ndarray, h: np.ndarray, g: float = G_DEFAULT) -> np.ndarray:
    """
    Physics baseline (no drag, flat reference): 
    t = (v sinθ + sqrt((v sinθ)^2 + 2 g h)) / g
    Works for h >= 0; also valid for negative h as long as discriminant stays >= 0.
    """
    theta = np.deg2rad(theta_deg)
    v_y = v * np.sin(theta)
    disc = v_y**2 + 2.0 * g * h
    # Guard: if disc < 0 due to bad data, clip to NaN
    out = np.full_like(v_y, np.nan, dtype=float)
    ok = disc >= 0
    out[ok] = (v_y[ok] + np.sqrt(disc[ok])) / g
    return out


def nonlinear_model(params, v, theta_deg, h):
    """
    Flexible physics-informed nonlinear form:
        t = (a * v*sinθ + sqrt((a*v*sinθ)^2 + b*h)) / c
    where a, b, c are fitted.
    This captures systematic deviations from ideal projectile (drag, posture, slope effects) without overfitting too much.
    """
    a, b, c = params
    theta = np.deg2rad(theta_deg)
    term = a * v * np.sin(theta)
    disc = term**2 + b * h
    disc = np.maximum(disc, 0.0)
    return (term + np.sqrt(disc)) / c


def nonlinear_model_curvefit(X, a, b, c):
    v, theta_deg, h = X
    return nonlinear_model((a, b, c), v, theta_deg, h)


# -----------------------------
# Helpers
# -----------------------------
@dataclass
class FitResult:
    name: str
    yhat: np.ndarray
    residuals: np.ndarray
    rmse: float
    mae: float
    r2: float
    details: str


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return (np.nan, np.nan, np.nan)
    y = y_true[mask]
    yhat = y_pred[mask]
    resid = y - yhat
    rmse = float(np.sqrt(np.mean(resid**2)))
    mae = float(np.mean(np.abs(resid)))
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return rmse, mae, r2


def validate_df(df: pd.DataFrame) -> tuple[bool, list[str]]:
    required = ["v_mps", "theta_deg", "h_m", "airtime_s"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return False, [f"Missing required columns: {missing}"]
    issues = []
    for c in required:
        if not pd.api.types.is_numeric_dtype(df[c]):
            issues.append(f"Column '{c}' is not numeric.")
    return (len(issues) == 0), issues


def make_default_df(n: int = 15) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "jump_id": list(range(1, n + 1)),
            "v_mps": np.nan,
            "theta_deg": np.nan,
            "h_m": np.nan,
            "airtime_s": np.nan,
            "notes": [""] * n,
        }
    )


def plot_scatter(y_true, y_pred, title: str):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    fig = plt.figure()
    plt.scatter(y_true[mask], y_pred[mask])
    if mask.sum() >= 2:
        mn = float(np.min([np.min(y_true[mask]), np.min(y_pred[mask])]))
        mx = float(np.max([np.max(y_true[mask]), np.max(y_pred[mask])]))
        plt.plot([mn, mx], [mn, mx])
    plt.xlabel("Observed airtime (s)")
    plt.ylabel("Predicted airtime (s)")
    plt.title(title)
    st.pyplot(fig, clear_figure=True)


def plot_residuals(y_pred, resid, title: str):
    mask = np.isfinite(y_pred) & np.isfinite(resid)
    fig = plt.figure()
    plt.scatter(y_pred[mask], resid[mask])
    plt.axhline(0)
    plt.xlabel("Predicted airtime (s)")
    plt.ylabel("Residual (observed - predicted) (s)")
    plt.title(title)
    st.pyplot(fig, clear_figure=True)


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Ski Jump Airtime Regression Lab", layout="wide")

st.title("Ski Jump Airtime Regression Lab")
st.write(
    "Capture jump data in a spreadsheet-like table, then run **multivariate linear regression** and "
    "**physics-informed nonlinear regression** on airtime."
)

with st.sidebar:
    st.header("Data")
    n_rows = st.number_input("Initial rows", min_value=5, max_value=500, value=25, step=5)
    g_value = st.number_input("Gravity g (m/s²) for theory prediction", min_value=5.0, max_value=12.0, value=9.81, step=0.01)

    st.divider()
    st.header("Models to run")
    run_linear = st.checkbox("Linear: airtime ~ v + theta + h", value=True)
    run_linear_sin = st.checkbox("Linear: airtime ~ v*sin(theta) + h", value=True)
    run_theory = st.checkbox("Theory (no-fit): projectile formula", value=True)
    run_nonlinear = st.checkbox("Nonlinear fit: (a*v*sinθ + sqrt((a*v*sinθ)^2 + b*h))/c", value=True)

    st.divider()
    st.header("Export")
    export_name = st.text_input("Export CSV filename", value="ski_jump_data.csv")


# Session state for data
if "df" not in st.session_state:
    st.session_state.df = make_default_df(int(n_rows))

# File uploader
uploaded = st.file_uploader("Upload CSV (must include v_mps, theta_deg, h_m, airtime_s)", type=["csv"])
if uploaded is not None:
    try:
        df_up = pd.read_csv(uploaded)
        # If jump_id missing, add
        if "jump_id" not in df_up.columns:
            df_up.insert(0, "jump_id", range(1, len(df_up) + 1))
        # Ensure notes exists
        if "notes" not in df_up.columns:
            df_up["notes"] = ""
        st.session_state.df = df_up
        st.success("Loaded CSV.")
    except Exception as e:
        st.error(f"Could not read CSV: {e}")

# If user changes row count, allow reset
col_reset, col_keep = st.columns([1, 3])
with col_reset:
    if st.button("Reset table to blank"):
        st.session_state.df = make_default_df(int(n_rows))
with col_keep:
    st.caption("Tip: You can paste from Excel/Sheets directly into the table.")

st.subheader("Data Table (edit cells)")
df_edit = st.data_editor(
    st.session_state.df,
    use_container_width=True,
    num_rows="dynamic",
    column_config={
        "jump_id": st.column_config.NumberColumn("jump_id", help="Unique identifier", required=False),
        "v_mps": st.column_config.NumberColumn("v_mps", help="Takeoff speed (m/s)"),
        "theta_deg": st.column_config.NumberColumn("theta_deg", help="Takeoff angle (degrees)"),
        "h_m": st.column_config.NumberColumn("h_m", help="Height difference takeoff→landing (m)"),
        "airtime_s": st.column_config.NumberColumn("airtime_s", help="Measured airtime (s)"),
        "notes": st.column_config.TextColumn("notes", help="Optional notes (wind, posture, slope, etc.)"),
    },
)

# Persist edits
st.session_state.df = df_edit

ok, issues = validate_df(st.session_state.df)
if not ok:
    for msg in issues:
        st.warning(msg)

# Clean numeric arrays for fitting
df = st.session_state.df.copy()
for c in ["v_mps", "theta_deg", "h_m", "airtime_s"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Keep rows with y present for fitting
fit_mask = np.isfinite(df["airtime_s"].to_numpy())
df_fit = df.loc[fit_mask].copy()

st.write(f"Rows with airtime available (used for fitting): **{len(df_fit)}** / {len(df)}")

if len(df_fit) < 5:
    st.info("Enter at least ~5 airtime rows to run regressions.")
    st.stop()

y = df_fit["airtime_s"].to_numpy(dtype=float)
v = df_fit["v_mps"].to_numpy(dtype=float)
theta = df_fit["theta_deg"].to_numpy(dtype=float)
h = df_fit["h_m"].to_numpy(dtype=float)

# Run models
results: list[FitResult] = []

if run_linear:
    try:
        X = df_fit[["v_mps", "theta_deg", "h_m"]].to_numpy(dtype=float)
        X = sm.add_constant(X, has_constant="add")
        model = sm.OLS(y, X, missing="drop").fit()
        yhat = model.predict(X)
        resid = y - yhat
        rmse, mae, r2 = metrics(y, yhat)
        results.append(
            FitResult(
                name="Linear: t ~ v + θ + h",
                yhat=yhat,
                residuals=resid,
                rmse=rmse,
                mae=mae,
                r2=r2,
                details=str(model.summary()),
            )
        )
    except Exception as e:
        st.error(f"Linear regression failed: {e}")

if run_linear_sin:
    try:
        vsin = v * np.sin(np.deg2rad(theta))
        X = np.column_stack([vsin, h])
        X = sm.add_constant(X, has_constant="add")
        model = sm.OLS(y, X, missing="drop").fit()
        yhat = model.predict(X)
        resid = y - yhat
        rmse, mae, r2 = metrics(y, yhat)
        results.append(
            FitResult(
                name="Linear (physics-inspired): t ~ v·sinθ + h",
                yhat=yhat,
                residuals=resid,
                rmse=rmse,
                mae=mae,
                r2=r2,
                details=str(model.summary()),
            )
        )
    except Exception as e:
        st.error(f"Physics-inspired linear regression failed: {e}")

if run_theory:
    yhat = projectile_airtime(v, theta, h, g=float(g_value))
    resid = y - yhat
    rmse, mae, r2 = metrics(y, yhat)
    results.append(
        FitResult(
            name=f"Theory (no-fit): projectile airtime with g={g_value:.2f}",
            yhat=yhat,
            residuals=resid,
            rmse=rmse,
            mae=mae,
            r2=r2,
            details="No fitted parameters. Uses the standard projectile airtime equation (no air drag).",
        )
    )

if run_nonlinear:
    try:
        # initial guesses
        # a ~ 1, b ~ 2*g (matches discriminant form), c ~ g
        p0 = (1.0, 2.0 * float(g_value), float(g_value))
        bounds = ([0.01, 0.0, 0.01], [10.0, 1000.0, 50.0])
        popt, pcov = curve_fit(
            nonlinear_model_curvefit,
            (v, theta, h),
            y,
            p0=p0,
            bounds=bounds,
            maxfev=20000,
        )
        yhat = nonlinear_model(popt, v, theta, h)
        resid = y - yhat
        rmse, mae, r2 = metrics(y, yhat)
        a, b, c = popt
        details = (
            "Fitted parameters:\n"
            f"  a = {a:.6g}\n"
            f"  b = {b:.6g}\n"
            f"  c = {c:.6g}\n\n"
            "Covariance matrix (pcov):\n"
            f"{pcov}"
        )
        results.append(
            FitResult(
                name="Nonlinear fit: (a*v*sinθ + sqrt((a*v*sinθ)^2 + b*h))/c",
                yhat=yhat,
                residuals=resid,
                rmse=rmse,
                mae=mae,
                r2=r2,
                details=details,
            )
        )
    except Exception as e:
        st.error(f"Nonlinear regression failed: {e}")

# -----------------------------
# Display results
# -----------------------------
st.subheader("Model comparison")
if not results:
    st.warning("No models were run. Enable at least one model in the sidebar.")
    st.stop()

summary_rows = []
for r in results:
    summary_rows.append(
        {"Model": r.name, "RMSE (s)": r.rmse, "MAE (s)": r.mae, "R²": r.r2}
    )

summary_df = pd.DataFrame(summary_rows).sort_values(by="RMSE (s)", ascending=True)
st.dataframe(summary_df, use_container_width=True)

# Choose model to inspect
model_names = [r.name for r in results]
selected = st.selectbox("Inspect model", model_names, index=0)
sel = next(r for r in results if r.name == selected)

col1, col2 = st.columns(2)
with col1:
    plot_scatter(y, sel.yhat, f"Observed vs Predicted — {sel.name}")
with col2:
    plot_residuals(sel.yhat, sel.residuals, f"Residuals — {sel.name}")

st.subheader("Model details")
st.text(sel.details)

# Add predictions back to full table (including rows without airtime, if possible)
st.subheader("Add predictions to table")
if st.button("Compute predictions for ALL rows (where inputs exist)"):
    df_all = df.copy()
    v_all = df_all["v_mps"].to_numpy(dtype=float)
    th_all = df_all["theta_deg"].to_numpy(dtype=float)
    h_all = df_all["h_m"].to_numpy(dtype=float)

    pred = np.full(len(df_all), np.nan, dtype=float)
    mask_inputs = np.isfinite(v_all) & np.isfinite(th_all) & np.isfinite(h_all)

    if sel.name.startswith("Linear: t ~ v +"):
        Xall = df_all.loc[mask_inputs, ["v_mps", "theta_deg", "h_m"]].to_numpy(dtype=float)
        Xall = sm.add_constant(Xall, has_constant="add")
        # Refit on fitted data for simplicity and correctness with selected model type
        Xfit = df_fit[["v_mps", "theta_deg", "h_m"]].to_numpy(dtype=float)
        Xfit = sm.add_constant(Xfit, has_constant="add")
        m = sm.OLS(y, Xfit, missing="drop").fit()
        pred[mask_inputs] = m.predict(Xall)

    elif sel.name.startswith("Linear (physics-inspired)"):
        vsin_all = v_all * np.sin(np.deg2rad(th_all))
        Xall = np.column_stack([vsin_all[mask_inputs], h_all[mask_inputs]])
        Xall = sm.add_constant(Xall, has_constant="add")
        vsin_fit = v * np.sin(np.deg2rad(theta))
        Xfit = np.column_stack([vsin_fit, h])
        Xfit = sm.add_constant(Xfit, has_constant="add")
        m = sm.OLS(y, Xfit, missing="drop").fit()
        pred[mask_inputs] = m.predict(Xall)

    elif sel.name.startswith("Theory (no-fit)"):
        pred[mask_inputs] = projectile_airtime(v_all[mask_inputs], th_all[mask_inputs], h_all[mask_inputs], g=float(g_value))

    elif sel.name.startswith("Nonlinear fit"):
        # Refit to retrieve parameters (keeps code simple and reproducible)
        p0 = (1.0, 2.0 * float(g_value), float(g_value))
        bounds = ([0.01, 0.0, 0.01], [10.0, 1000.0, 50.0])
        popt, _ = curve_fit(
            nonlinear_model_curvefit,
            (v, theta, h),
            y,
            p0=p0,
            bounds=bounds,
            maxfev=20000,
        )
        pred[mask_inputs] = nonlinear_model(popt, v_all[mask_inputs], th_all[mask_inputs], h_all[mask_inputs])

    df_all[f"pred_airtime_{selected[:24].replace(' ', '_')}"] = pred
    st.session_state.df = df_all
    st.success("Predictions added as a new column in the table above.")

# Export CSV
st.subheader("Export")
csv_bytes = st.session_state.df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download CSV",
    data=csv_bytes,
    file_name=export_name,
    mime="text/csv",
)

st.caption(
    "Column units: v_mps (m/s), theta_deg (degrees), h_m (m), airtime_s (s). "
    "For IB Math IA: report measurement uncertainty (fps timing, scaling error, angle error) and analyze residuals."
)