def plot_feature_importance(model, feature_names, top_n=10, save_path=None):
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices])
    plt.title("Top Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_shap_summary(model, X, save_path=None):
    import shap
    import matplotlib.pyplot as plt
    from matplotlib import colorbar as mcolorbar
    from matplotlib import font_manager as fm
    FONT_SIZE = 15
    plt.style.use("default")  # Clean white background
    drop_cols = [col for col in X.columns if col.lower() in ["imei", "assetid", "assetcode"]]
    X_plot = X.drop(columns=drop_cols) if drop_cols else X
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_plot)
    # Only plot for class 1 if binary classification
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values = shap_values[1]
    fig_width, fig_height = 10, max(6, 0.6 * X_plot.shape[1])
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    shap.summary_plot(
        shap_values, X_plot, show=False, plot_size=(fig_width, fig_height),
        color_bar=True, plot_type="dot"
    )
    # Style to match template
    plt.title("SHAP Feature Importance Summary", fontsize=FONT_SIZE+7, fontweight="bold", pad=18, loc='center')
    plt.xlabel("SHAP value (impact on model output)", fontsize=FONT_SIZE, fontweight="bold", labelpad=10)
    # Remove unwanted y-axis label ("Feature") if present
    ax = plt.gca()
    ax.set_ylabel("")
    ax.tick_params(axis='x', labelsize=FONT_SIZE)
    ax.tick_params(axis='y', labelsize=FONT_SIZE, pad=6)
    for label in ax.get_yticklabels():
        label.set_fontsize(FONT_SIZE)
        label.set_fontweight('normal')
    ax.set_facecolor('white')
    # Color bar styling
    cb = None
    for c in fig.axes:
        if isinstance(c, mcolorbar.Colorbar):
            cb = c
            break
    if cb:
        cb.set_label('Feature value')
        label = cb.ax.yaxis.label
        label.set_fontsize(FONT_SIZE)
        label.set_fontweight('bold')
        cb.ax.tick_params(labelsize=FONT_SIZE)
        cb.ax.set_yticklabels(['Low', 'High'])
        cb.ax.yaxis.set_label_position('right')
    # Remove grid, center content
    ax.grid(False)
    xlims = ax.get_xlim()
    ax.set_xlim(xlims[0] - 0.05 * (xlims[1] - xlims[0]), xlims[1] + 0.05 * (xlims[1] - xlims[0]))
    # Add interpretation hint below x-axis
    hint = "Higher SHAP value = greater impact on prediction. Right: increases risk, Left: decreases risk."
    plt.figtext(0.5, 0.01, hint, wrap=True, horizontalalignment='center', fontsize=FONT_SIZE, color='dimgray')
    plt.tight_layout(rect=(0, 0.03, 1, 0.90))  # leave even more space at the top
    plt.subplots_adjust(top=0.82)  # further ensure title and feature names are not cut off
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', transparent=True, dpi=150)
    plt.show()

def plot_forecast(series, forecast, time_col=None, title="Forecast vs Actual", save_path=None):
    import matplotlib.pyplot as plt
    import pandas as pd
    plt.figure(figsize=(14,6))
    plt.plot(series.index, series.values, label="Actual")
    if time_col is None:
        if isinstance(series.index, pd.DatetimeIndex):
            freq = pd.infer_freq(series.index)
            if freq is not None:
                forecast_index = pd.date_range(start=series.index[-1], periods=len(forecast)+1, freq=freq)[1:]
            else:
                # Try to use the median time delta
                if len(series.index) > 1:
                    deltas = series.index[1:] - series.index[:-1]
                    median_delta = pd.Series(deltas).median()
                    forecast_index = [series.index[-1] + median_delta * (i+1) for i in range(len(forecast))]
                else:
                    forecast_index = range(len(series.index), len(series.index)+len(forecast))
        else:
            forecast_index = range(len(series.index), len(series.index)+len(forecast))
    else:
        forecast_index = forecast.index
    import numpy as np
    import pandas as pd
    # Ensure forecast_index is a pandas Index for plotting
    if isinstance(forecast_index, list):
        if isinstance(forecast_index[0], pd.Timestamp):
            forecast_index = pd.DatetimeIndex(forecast_index)
        else:
            forecast_index = pd.Index(forecast_index)
    plt.plot(forecast_index, forecast.values, label="Forecast", linestyle="--")
    # Expand x-axis to show more future timeline
    import matplotlib.dates as mdates
    ax = plt.gca()
    if isinstance(series.index, pd.DatetimeIndex) and isinstance(forecast_index, pd.DatetimeIndex):
        right = forecast_index[-1] + (forecast_index[-1] - forecast_index[0])
        left_num = float(mdates.date2num(series.index[0]))
        right_num = float(mdates.date2num(right))
        ax.set_xlim(left_num, right_num)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=30)
    elif isinstance(series.index, pd.DatetimeIndex):
        left_num = float(mdates.date2num(series.index[0]))
        right_num = float(mdates.date2num(series.index[-1]))
        ax.set_xlim(left_num, right_num)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
"""
Visualization utilities for EDA and reporting.
"""

import matplotlib.pyplot as plt
import seaborn as sns

def plot_timeseries(df, x, y, title="Time Series", save_path=None):
    plt.figure(figsize=(10,5))
    sns.lineplot(data=df, x=x, y=y)
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_rul_distribution(df, rul_col="RUL", save_path=None):
    plt.figure(figsize=(8,5))
    sns.histplot(df[rul_col], bins=30, kde=True)
    plt.title("RUL Distribution")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
# HTML report generator
def generate_html_report(summary, plot_paths, alerts_path=None, output_path="reports/report.html"):
    import os
    html = f"""
    <html><head><title>Predictive Maintenance Report</title></head><body>
    <h1>Predictive Maintenance Report</h1>
    <h2>Summary</h2>
    <pre>{summary}</pre>
    <h2>Plots</h2>
    """
    for desc, path in plot_paths.items():
        # Use relative path from report.html to figures
        rel_path = os.path.relpath(path, os.path.dirname(output_path))
        html += f'<h3>{desc}</h3><img src="{rel_path}" width="700"><br>'
    if alerts_path:
        rel_alerts = os.path.relpath(alerts_path, os.path.dirname(output_path))
        html += f'<h2>Alerts</h2><a href="{rel_alerts}">Download Alerts CSV</a>'
    html += "</body></html>"
    with open(output_path, "w") as f:
        f.write(html)


#     2. Failure Probability Time Series
# After model training, use model.predict_proba(X) to get failure probabilities. Add a function to plot these over time for each asset:
def plot_failure_probability(df, model, feature_cols, time_col, id_col):
    X = df[feature_cols]
    probs = model.predict_proba(X)[:, 1]
    df = df.copy()
    df['failure_prob'] = probs
    for asset, group in df.groupby(id_col):
        plt.figure(figsize=(10, 4))
        plt.plot(group[time_col], group['failure_prob'], label='Failure Probability')
        plt.axhline(0.5, color='red', linestyle='--', label='Warning Threshold')
        plt.title(f"Failure Probability Over Time - Asset {asset}")
        plt.xlabel(time_col)
        plt.ylabel("Failure Probability")
        plt.legend()
        plt.tight_layout()
        plt.show()

# 3. RUL Distribution
# You already have plot_rul_distribution(df). To highlight at-risk assets, you can add:
def plot_rul_at_risk(df, id_col, rul_col="RUL", threshold=24):
    at_risk = df[df[rul_col] < threshold]
    plt.figure(figsize=(8, 5))
    sns.histplot(at_risk[rul_col], bins=20, color='red', label='At Risk (<24h)')
    sns.histplot(df[rul_col], bins=30, color='blue', alpha=0.3, label='All')
    plt.title("RUL Distribution (At Risk Highlighted)")
    plt.legend()
    plt.show()

# 4. Alert Generation
# Generate a table of assets/timestamps with high failure probability or low RUL:
def generate_alerts(df, id_col, time_col, prob_col='failure_prob', rul_col='RUL', prob_thresh=0.5, rul_thresh=24):
    alerts = df[(df[prob_col] > prob_thresh) | (df[rul_col] < rul_thresh)]
    return alerts[[id_col, time_col, prob_col, rul_col]]

# 5. Case Studies
# For a given asset, plot sensor trends leading up to a predicted failure:
def plot_case_study(df, asset_id, time_col, sensor_cols, failure_col):
    asset_df = df[df['AssetId'] == asset_id].sort_values(time_col)
    fig, axs = plt.subplots(len(sensor_cols), 1, figsize=(10, 3*len(sensor_cols)), sharex=True)
    for i, col in enumerate(sensor_cols):
        axs[i].plot(asset_df[time_col], asset_df[col])
        axs[i].set_title(f"{col} over time")
        axs[i].axvline(asset_df[asset_df[failure_col]==1][time_col].min(), color='red', linestyle='--', label='Failure')
        axs[i].legend()
    plt.tight_layout()
    plt.show()


def plot_cycle_gantt(cycle_summary, save_path=None):
    """Plot a Gantt chart of cycles (start/end times)."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, ax = plt.subplots(figsize=(12, max(4, int(0.4*len(cycle_summary)))))
    for i, row in cycle_summary.iterrows():
        ax.barh(i, (row['end_time']-row['start_time']).total_seconds()/60, left=row['start_time'], height=0.6)
    ax.set_yticks(range(len(cycle_summary)))
    ax.set_yticklabels([f"Cycle {int(cid)}" for cid in cycle_summary['cycle_id']])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    plt.xlabel('Time')
    plt.ylabel('Cycle')
    plt.title('Cycle Timeline (Gantt Chart)')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_concrete_per_cycle(cycle_summary, save_path=None):
    """Bar chart: Concrete delivered per cycle."""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12,5))
    plt.bar(cycle_summary['cycle_id'], cycle_summary['concrete_delivered'])
    plt.xlabel('Cycle')
    plt.ylabel('Concrete Delivered')
    plt.title('Concrete Delivered per Cycle')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_cycle_duration_vs_output(cycle_summary, save_path=None):
    """Scatter: Cycle duration vs. concrete delivered."""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,6))
    plt.scatter(cycle_summary['duration_s']/60, cycle_summary['concrete_delivered'])
    plt.xlabel('Cycle Duration (min)')
    plt.ylabel('Concrete Delivered')
    plt.title('Cycle Duration vs. Concrete Delivered')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_daily_concrete(cycle_summary, save_path=None):
    """Bar chart: Total concrete delivered per day."""
    import matplotlib.pyplot as plt
    daily = cycle_summary.copy()
    daily['date'] = daily['start_time'].dt.date
    daily_sum = daily.groupby('date')['concrete_delivered'].sum().reset_index()
    plt.figure(figsize=(10,5))
    plt.bar(daily_sum['date'], daily_sum['concrete_delivered'])
    plt.xlabel('Date')
    plt.ylabel('Total Concrete Delivered')
    plt.title('Daily Concrete Delivery')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()