from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_fetcher import fetch_stock_data, fetch_wikipedia_views
from model_pipeline import create_lagged_features, train_chronological_model
from sentiment_engine import analyze_sentiment, fetch_news_headlines

# --- Page Configuration ---
st.set_page_config(
    page_title="Kassandra ML Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .section-caption {
        color: rgba(150, 150, 160, 0.95);
        font-size: 0.92rem;
        margin-top: -0.4rem;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Custom": ("TSLA", "Tesla,_Inc."),
    "Tesla (TSLA)": ("TSLA", "Tesla,_Inc."),
    "Apple (AAPL)": ("AAPL", "Apple_Inc."),
    "NVIDIA (NVDA)": ("NVDA", "Nvidia"),
    "Microsoft (MSFT)": ("MSFT", "Microsoft"),
    "Amazon (AMZN)": ("AMZN", "Amazon_(company)"),
}

FEATURE_DESCRIPTIONS = {
    "Prev_Close": "Previous trading day's closing price (t-1)",
    "Prev_Volume": "Previous trading day's share volume (t-1)",
    "Prev_Wiki_Views": "Previous day's English Wikipedia article pageviews (t-1)",
    "MA_7_Close": "7-day rolling average of lagged closing prices",
    "MA_14_Close": "14-day rolling average of lagged closing prices",
}


def run_pipeline(
    ticker: str,
    wiki_title: str,
    start_date: str,
    end_date: str,
    train_ratio: float,
    max_news: int,
) -> dict:
    """Execute data fetching, sentiment analysis, feature engineering, and model training."""
    articles = fetch_news_headlines(ticker, max_results=max_news)
    titles = [a["title"] for a in articles]
    sentiment_summary = analyze_sentiment(titles)

    headline_rows = []
    for article in articles:
        item_sent = analyze_sentiment([article["title"]])
        headline_rows.append(
            {
                "Headline": article["title"],
                "Published": article["pub_date"] or "N/A",
                "Score": item_sent["compound"],
                "Sentiment": item_sent["label"],
            }
        )

    stock_df = fetch_stock_data(ticker, start_date, end_date)
    wiki_df = fetch_wikipedia_views(wiki_title, start_date, end_date)

    dataset = create_lagged_features(stock_df, wiki_df)
    if len(dataset) < 20:
        raise ValueError(
            f"Only {len(dataset)} valid trading rows remain after lagging/rolling windows. "
            "Please select a wider date range (at least 60+ days recommended)."
        )

    model, results_df, metrics, features = train_chronological_model(
        dataset, train_ratio=train_ratio
    )

    latest_feature_row = dataset[features].tail(1)
    next_day_forecast = float(model.predict(latest_feature_row)[0])

    return {
        "ticker": ticker,
        "wiki_title": wiki_title,
        "start_date": start_date,
        "end_date": end_date,
        "train_ratio": train_ratio,
        "sentiment_summary": sentiment_summary,
        "headline_rows": headline_rows,
        "stock_df": stock_df,
        "wiki_df": wiki_df,
        "dataset": dataset,
        "model": model,
        "results_df": results_df,
        "metrics": metrics,
        "features": features,
        "next_day_forecast": next_day_forecast,
    }


# --- Header ---
st.title("📈 Kassandra ML: Market Prediction Engine")
st.markdown(
    '<p class="section-caption">'
    "Chronological machine learning pipeline combining historical equity prices, "
    "Wikipedia public-attention signals, and live VADER news sentiment."
    "</p>",
    unsafe_allow_html=True,
)

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Pipeline Parameters")

    preset_choice = st.selectbox(
        "Quick Preset",
        options=list(PRESETS.keys()),
        index=1,
        help="Select a popular company preset or choose 'Custom' to enter any ticker and Wikipedia slug.",
    )
    default_ticker, default_wiki = PRESETS[preset_choice]

    ticker = (
        st.text_input(
            "Stock Ticker",
            value=default_ticker,
            help="Yahoo Finance ticker symbol (e.g. TSLA, AAPL, NVDA, BTC-USD).",
        )
        .strip()
        .upper()
    )
    wiki_title = st.text_input(
        "Wikipedia Article Slug",
        value=default_wiki,
        help="Exact English Wikipedia page title from the URL (e.g. Tesla,_Inc. for en.wikipedia.org/wiki/Tesla,_Inc.).",
    ).strip()

    st.divider()
    st.subheader("📅 Date & Model Settings")

    end_date_default = datetime.today().date()
    start_date_default = end_date_default - timedelta(days=365)

    start_date_obj = st.date_input(
        "Start Date",
        value=start_date_default,
        help="Beginning of historical window. At least 90 days is recommended for rolling features and train/test splitting.",
    )
    end_date_obj = st.date_input(
        "End Date",
        value=end_date_default,
        help="End of historical window.",
    )

    train_pct = st.slider(
        "Chronological Train Split (%)",
        min_value=60,
        max_value=90,
        value=80,
        step=5,
        help="Percentage of earliest trading days used for training; remaining recent days form the unseen test set.",
    )
    max_news = st.slider(
        "News Headlines to Analyze",
        min_value=5,
        max_value=30,
        value=15,
        step=5,
        help="Number of recent Google News RSS headlines scored with NLTK VADER.",
    )

    run_clicked = st.button(
        "🚀 Run ML Pipeline",
        type="primary",
        use_container_width=True,
    )

# --- Execution ---
if run_clicked:
    if not ticker:
        st.error("Please enter a valid stock ticker symbol.")
    elif start_date_obj >= end_date_obj:
        st.error("Start Date must be earlier than End Date.")
    else:
        with st.status(f"Running Kassandra ML Pipeline for **{ticker}**...", expanded=True) as status:
            try:
                st.write("1/3 Fetching live news headlines & computing VADER sentiment...")
                st.write("2/3 Downloading Yahoo Finance market data & Wikimedia pageviews...")
                st.write("3/3 Engineering lagged features & training chronological Random Forest...")
                pipeline_output = run_pipeline(
                    ticker=ticker,
                    wiki_title=wiki_title,
                    start_date=start_date_obj.strftime("%Y-%m-%d"),
                    end_date=end_date_obj.strftime("%Y-%m-%d"),
                    train_ratio=train_pct / 100.0,
                    max_news=max_news,
                )
                st.session_state["pipeline_output"] = pipeline_output
                status.update(
                    label=f"Pipeline completed for {ticker}!",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:  # noqa: BLE001
                status.update(label="Pipeline failed", state="error", expanded=True)
                st.error(f"Execution error: {exc}")

# --- Dashboard Display ---
output = st.session_state.get("pipeline_output")

if output is None:
    st.info(
        "👈 Configure your ticker, Wikipedia article slug, and date range in the sidebar, "
        "then click **Run ML Pipeline** to generate predictions and diagnostics."
    )

    st.subheader("🧭 How the Engine Works")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("#### 1. Market & Attention Data")
        st.caption(
            "Fetches daily closing prices & trading volume via **yfinance**, paired with "
            "daily English Wikipedia pageviews via the **Wikimedia REST API**."
        )
    with c2:
        st.markdown("#### 2. Leakage-Free Features")
        st.caption(
            "Shifts all predictors by `t-1` (`Prev_Close`, `Prev_Volume`, `Prev_Wiki_Views`) "
            "and computes 7-day & 14-day rolling averages so no future data leaks into training."
        )
    with c3:
        st.markdown("#### 3. Chronological Training")
        st.caption(
            "Splits the time series strictly in chronological order and trains a "
            "**RandomForestRegressor** (100 trees) evaluated on unseen recent trading days."
        )
    with c4:
        st.markdown("#### 4. Live News Sentiment")
        st.caption(
            "Retrieves recent **Google News RSS** headlines for the ticker and scores them "
            "using **NLTK VADER** (`-1.0` Bearish to `+1.0` Bullish)."
        )
else:
    results_df = output["results_df"].copy()
    dataset = output["dataset"]
    metrics = output["metrics"]
    sentiment = output["sentiment_summary"]
    model = output["model"]
    features = output["features"]
    wiki_df = output["wiki_df"]
    active_ticker = output["ticker"]

    if wiki_df.empty:
        st.warning(
            f"Wikipedia pageview data for `{output['wiki_title']}` could not be retrieved "
            "(check the article slug spelling). `Prev_Wiki_Views` was filled with `0`."
        )

    latest_date = results_df.index[-1].strftime("%Y-%m-%d")
    latest_actual = float(results_df["Actual_Close"].iloc[-1])
    latest_predicted = float(results_df["Predicted_Close"].iloc[-1])
    pred_error = latest_predicted - latest_actual
    next_day_forecast = output["next_day_forecast"]
    forecast_delta = next_day_forecast - latest_actual
    forecast_pct = (forecast_delta / latest_actual) * 100 if latest_actual else 0.0

    # --- Top KPI Row ---
    st.subheader(f"🎯 Executive Summary — {active_ticker}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        label=f"Latest Actual Close ({latest_date})",
        value=f"${latest_actual:,.2f}",
        help="Most recent closing price in the unseen test set.",
    )
    k2.metric(
        label=f"Model Backtest ({latest_date})",
        value=f"${latest_predicted:,.2f}",
        delta=f"{pred_error:+.2f} vs actual",
        delta_color="off",
        help="Model's prediction for the latest test date compared against the actual close.",
    )
    k3.metric(
        label="⚡ Next-Day Live Forecast (t+1)",
        value=f"${next_day_forecast:,.2f}",
        delta=f"{forecast_delta:+.2f} ({forecast_pct:+.2f}%)",
        help="Out-of-sample forecast for the next trading day using the most recent lagged features.",
    )
    k4.metric(
        label="📰 Live News Sentiment (VADER)",
        value=f"{sentiment['compound']:+.3f}",
        delta=sentiment["label"],
        delta_color="normal" if sentiment["compound"] >= 0 else "inverse",
        help="Average VADER compound score across recent Google News headlines (range: -1.0 to +1.0).",
    )

    st.divider()

    tab_forecast, tab_insights, tab_sentiment, tab_data = st.tabs(
        [
            "📈 Forecast & Performance",
            "🧠 Feature Insights & Attention",
            "📰 Live News Sentiment",
            "🔍 Raw Data & Export",
        ]
    )

    # --- Tab 1: Forecast & Performance ---
    with tab_forecast:
        split_idx = int(len(dataset) * output["train_ratio"])
        train_count = split_idx
        test_count = len(results_df)
        train_range = f"{dataset.index[0].strftime('%Y-%m-%d')} → {dataset.index[split_idx - 1].strftime('%Y-%m-%d')}"
        test_range = f"{results_df.index[0].strftime('%Y-%m-%d')} → {results_df.index[-1].strftime('%Y-%m-%d')}"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Test RMSE",
            f"${metrics['RMSE']:,.2f}",
            help="Root Mean Squared Error on the unseen test set. Lower is better.",
        )
        m2.metric(
            "Test MAPE",
            f"{metrics['MAPE (%)']:.2f}%",
            help="Mean Absolute Percentage Error on the unseen test set. Lower is better.",
        )
        m3.metric(
            "Training Samples",
            f"{train_count} days",
            help=f"Chronological training window: {train_range}",
        )
        m4.metric(
            "Test Samples",
            f"{test_count} days",
            help=f"Unseen evaluation window: {test_range}",
        )

        show_mas = st.checkbox(
            "Overlay 7-Day & 14-Day Moving Averages",
            value=True,
            help="Displays the lagged 7-day and 14-day rolling close averages used as model features.",
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=results_df.index,
                y=results_df["Actual_Close"],
                mode="lines+markers",
                name="Actual Close",
                line=dict(color="#38bdf8", width=2.5),
                marker=dict(size=5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=results_df.index,
                y=results_df["Predicted_Close"],
                mode="lines+markers",
                name="Predicted Close",
                line=dict(color="#fb923c", width=2.2, dash="dash"),
                marker=dict(size=5),
            )
        )

        if show_mas:
            test_features = dataset.loc[results_df.index]
            fig.add_trace(
                go.Scatter(
                    x=test_features.index,
                    y=test_features["MA_7_Close"],
                    mode="lines",
                    name="7-Day MA (lagged)",
                    line=dict(color="#a78bfa", width=1.4, dash="dot"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=test_features.index,
                    y=test_features["MA_14_Close"],
                    mode="lines",
                    name="14-Day MA (lagged)",
                    line=dict(color="#34d399", width=1.4, dash="dot"),
                )
            )

        next_day_est_date = results_df.index[-1] + pd.Timedelta(days=1)
        fig.add_trace(
            go.Scatter(
                x=[next_day_est_date],
                y=[next_day_forecast],
                mode="markers+text",
                name="Next-Day Forecast (t+1)",
                text=[f"${next_day_forecast:,.2f}"],
                textposition="top center",
                marker=dict(color="#facc15", size=12, symbol="star"),
            )
        )

        fig.update_layout(
            title=f"{active_ticker}: Actual vs. Predicted Closing Price (Unseen Test Set)",
            xaxis_title="Date",
            yaxis_title="Price (USD)",
            template="plotly_dark",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=470,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            f"Training Window: `{train_range}` ({train_count} trading days) | "
            f"Test Window: `{test_range}` ({test_count} trading days)"
        )

    # --- Tab 2: Feature Insights & Attention ---
    with tab_insights:
        col_imp, col_desc = st.columns([3, 2])

        importance_df = pd.DataFrame(
            {
                "Feature": features,
                "Importance": model.feature_importances_,
                "Description": [FEATURE_DESCRIPTIONS.get(f, "") for f in features],
            }
        ).sort_values("Importance", ascending=True)

        with col_imp:
            fig_imp = go.Figure(
                go.Bar(
                    x=importance_df["Importance"],
                    y=importance_df["Feature"],
                    orientation="h",
                    marker_color="#38bdf8",
                    text=[f"{v:.1%}" for v in importance_df["Importance"]],
                    textposition="outside",
                )
            )
            fig_imp.update_layout(
                title="Random Forest Feature Importances",
                xaxis_title="Relative Importance",
                yaxis_title="Feature",
                template="plotly_dark",
                height=340,
                xaxis=dict(range=[0, max(importance_df["Importance"]) * 1.2]),
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        with col_desc:
            st.markdown("#### 🛡️ Temporal Leakage Prevention")
            st.write(
                "Every predictor is shifted by at least one day (`t-1`) before predicting "
                "day `t`'s closing price. Rolling averages (`MA_7_Close`, `MA_14_Close`) are "
                "also computed strictly on lagged closes."
            )
            st.dataframe(
                importance_df.sort_values("Importance", ascending=False)[
                    ["Feature", "Description"]
                ],
                hide_index=True,
                use_container_width=True,
            )

        st.subheader("🌐 Stock Price vs. Wikipedia Public Attention")
        fig_attn = make_subplots(specs=[[{"secondary_y": True}]])
        fig_attn.add_trace(
            go.Scatter(
                x=dataset.index,
                y=dataset["Target_Close"],
                name="Close Price (USD)",
                line=dict(color="#38bdf8", width=2),
            ),
            secondary_y=False,
        )
        fig_attn.add_trace(
            go.Bar(
                x=dataset.index,
                y=dataset["Prev_Wiki_Views"],
                name="Lagged Wikipedia Views",
                marker_color="rgba(251, 146, 60, 0.45)",
            ),
            secondary_y=True,
        )
        fig_attn.update_layout(
            title=f"{active_ticker} Closing Price vs. `{output['wiki_title']}` Daily Pageviews",
            template="plotly_dark",
            hovermode="x unified",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_attn.update_yaxes(title_text="Price (USD)", secondary_y=False)
        fig_attn.update_yaxes(title_text="Wikipedia Pageviews", secondary_y=True)
        st.plotly_chart(fig_attn, use_container_width=True)

    # --- Tab 3: Live News Sentiment ---
    with tab_sentiment:
        st.subheader(f"📰 Google News RSS Sentiment Breakdown for {active_ticker}")
        st.caption(
            "Scored with NLTK VADER. Compound scores range from -1.0 (strongly bearish) "
            "to +1.0 (strongly bullish); values between -0.05 and +0.05 are classified as Neutral."
        )

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Overall Label", sentiment["label"])
        s2.metric("Avg Compound", f"{sentiment['compound']:+.4f}")
        s3.metric("Positive Ratio", f"{sentiment['pos']:.1%}")
        s4.metric("Negative Ratio", f"{sentiment['neg']:.1%}")

        headline_rows = output["headline_rows"]
        if headline_rows:
            headlines_df = pd.DataFrame(headline_rows)
            st.dataframe(
                headlines_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Score": st.column_config.NumberColumn(
                        "VADER Score", format="%+.4f"
                    ),
                },
            )
        else:
            st.info("No recent Google News headlines were returned for this query.")

    # --- Tab 4: Raw Data & Export ---
    with tab_data:
        eval_df = results_df.copy()
        eval_df["Error ($)"] = (eval_df["Predicted_Close"] - eval_df["Actual_Close"]).round(2)
        eval_df["Abs Error (%)"] = (
            (eval_df["Error ($)"].abs() / eval_df["Actual_Close"]) * 100
        ).round(2)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                label="⬇️ Download Test Predictions (CSV)",
                data=eval_df.to_csv().encode("utf-8"),
                file_name=f"{active_ticker}_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                label="⬇️ Download Full Feature Matrix (CSV)",
                data=dataset.to_csv().encode("utf-8"),
                file_name=f"{active_ticker}_features.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.subheader("Unseen Test Set Predictions (Latest 15 Days)")
        st.dataframe(eval_df.tail(15).sort_index(ascending=False), use_container_width=True)

        with st.expander("View Engineered Feature Matrix (Latest 15 Days)"):
            st.dataframe(dataset.tail(15).sort_index(ascending=False), use_container_width=True)