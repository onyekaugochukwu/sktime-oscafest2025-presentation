import streamlit as st
import pandas as pd
import numpy as np

# sktime imports
from sktime.utils.plotting import plot_series
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.model_selection import temporal_train_test_split, ForecastingGridSearchCV, SlidingWindowSplitter
from sktime.forecasting.ets import AutoETS
from sktime.forecasting.theta import ThetaForecaster
from sktime.forecasting.naive import NaiveForecaster
from sktime.performance_metrics.forecasting import mean_absolute_percentage_error

# --- Page Configuration ---
st.set_page_config(
    page_title="Retail Forecaster",
    page_icon="🥐",
    layout="wide"
)

# --- Data Loading ---
@st.cache_data
def generate_data():
    """Loads croissant sales data from a CSV file and prepares it for sktime."""
    try:
        # Step 1: Read the CSV and tell pandas to treat the 'date' column as dates
        df = pd.read_csv('croissant.csv', parse_dates=['date'])
        
        # Step 2: Set the 'date' column as the DataFrame's index
        df = df.set_index('date')
        
        # Step 3: Select just the 'croissant_sales' column to create a pandas Series
        y = df['croissant_sales'] 
        
        # Step 4: Convert the DatetimeIndex to a PeriodIndex with daily frequency ('D').
        y.index = y.index.to_period('D')
        
        return y
    except FileNotFoundError:
        st.error("Error: `croissant.csv` not found. Please make sure the file is in the same folder as `app.py`.")
        return None
    except KeyError:
        st.error("Error: CSV file must contain a 'date' column and a 'croissant_sales' column.")
        return None

# --- Main Application ---
st.title("🥐 The Retail Forecaster")
st.markdown("From Guesswork to Growth. Let's predict future croissant sales!")

y = generate_data()

# Only run the rest of the app if the data was loaded successfully
if y is not None:
    y_train, y_test = temporal_train_test_split(y, test_size=30)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    st.subheader("Historical Croissant Sales")
    fig, ax = plot_series(y_train.tail(365*2), labels=["Past Sales"])
    st.pyplot(fig)

    # --- Sidebar for Controls ---
    st.sidebar.header("Forecasting Controls")
    approach = st.sidebar.radio(
        "Choose Your Approach",
        ["Level 1: The Craftsman", "Level 2: The Foreman", "Level 3: The Optimizer"],
        captions=["Manually select one model.", "Automatically compare models.", "Fine-tune for best performance."]
    )

    # --- FORECASTING LOGIC ---
    if approach == "Level 1: The Craftsman":
        st.sidebar.markdown("You are in full control. Pick a specific tool for the job.")
        model_choice = st.sidebar.selectbox("Choose a model", ["AutoETS", "ThetaForecaster", "NaiveForecaster (Seasonal)"])

        if st.sidebar.button("Forecast!", type="primary"):
            # --- Add a subheader for the forecast section ---
            st.subheader(f"Craftsman's Forecast: Using `{model_choice}`")
            
            if model_choice == "AutoETS":
                forecaster = AutoETS(auto=True, sp=7, n_jobs=-1)
            elif model_choice == "ThetaForecaster":
                forecaster = ThetaForecaster(sp=7)
            else:
                forecaster = NaiveForecaster(strategy="last", sp=7)
            
            with st.spinner("Fitting model and making prediction..."):
                forecaster.fit(y_train)
                y_pred = forecaster.predict(fh)
                mape = mean_absolute_percentage_error(y_test, y_pred, symmetric=False)

            st.metric("Forecast Accuracy (MAPE)", f"{mape:.2%}", help="Mean Absolute Percentage Error. Lower is better!")
            fig, ax = plot_series(y_train.tail(90), y_test, y_pred, labels=["Past Sales", "Actual Sales", "Forecast"])
            ax.set_title("Forecast vs Actual Sales (Next 30 Days)")
            st.pyplot(fig)

    elif approach == "Level 2: The Foreman":
        st.sidebar.markdown("You are the foreman. Let's make our best models compete to find the winner.")
        if st.sidebar.button("Run the Competition!", type="primary"):
            st.subheader("The Forecasting Battle Royale!")
            
            forecasters_to_compare = {
                "AutoETS": AutoETS(auto=True, sp=7, n_jobs=-1),
                "Theta": ThetaForecaster(sp=7),
                "Naive (Seasonal)": NaiveForecaster(strategy="last", sp=7)
            }
            
            results, predictions = {}, {}
            with st.spinner("Training and comparing all models... This might take a moment."):
                for name, forecaster in forecasters_to_compare.items():
                    forecaster.fit(y_train)
                    y_pred = forecaster.predict(fh)
                    predictions[name] = y_pred
                    results[name] = mean_absolute_percentage_error(y_test, y_pred, symmetric=False)
            
            winner_name = min(results, key=results.get)
            st.success(f"🏆 **And the winner is... The `{winner_name}` model!**")
            
            cols = st.columns(len(results))
            for i, (name, mape) in enumerate(results.items()):
                cols[i].metric(f"{name} MAPE", f"{mape:.2%}")

            fig, ax = plot_series(y_train.tail(90), y_test, labels=["Past Sales", "Actual Sales"])
            for name, y_pred in predictions.items():
                plot_series(y_pred, labels=[f"Forecast ({name})"], ax=ax)
            ax.set_title("All Forecasts vs Actual Sales")
            st.pyplot(fig)

    elif approach == "Level 3: The Optimizer":
        st.sidebar.markdown("You are the optimizer. Let's fine-tune a model to get the absolute best performance.")
        
        # --- Add a selectbox to choose the model to optimize ---
        model_to_tune_choice = st.sidebar.selectbox(
            "Choose a model to optimize", 
            ["AutoETS", "ThetaForecaster"]
        )

        if st.sidebar.button("Find Best Settings & Forecast!", type="primary"):
            st.subheader(f"Optimizing the `{model_to_tune_choice}` Model")

            # --- Dynamically set the model and tuning grid ---
            if model_to_tune_choice == "AutoETS":
                st.markdown("We'll test different combinations of error, trend, and seasonality.")
                forecaster_to_tune = AutoETS(auto=False, sp=7, n_jobs=-1) 
                param_grid = {
                    "error": ["add", "mul"],
                    "trend": ["add", "mul", None],
                    "seasonal": ["add", "mul", None]
                }
                # Baseline for comparison is the default auto model
                forecaster_base = AutoETS(auto=True, sp=7, n_jobs=-1)
                base_model_name = "Default AutoETS"

            elif model_to_tune_choice == "ThetaForecaster":
                st.markdown("We'll test different seasonal periods (`sp`) to see which works best.")
                forecaster_to_tune = ThetaForecaster()
                param_grid = {"sp": [1, 7, 14, 30]} # Test: no seasonality, weekly, bi-weekly, monthly
                # Baseline for comparison is the default Theta model with weekly seasonality
                forecaster_base = ThetaForecaster(sp=7)
                base_model_name = "Default Theta"

            cv = SlidingWindowSplitter(initial_window=int(len(y_train) * 0.8), window_length=30)
            tuner = ForecastingGridSearchCV(
                forecaster_to_tune,
                cv=cv,
                param_grid=param_grid,
                scoring=mean_absolute_percentage_error
            )
            
            with st.spinner(f"Fine-tuning the {model_to_tune_choice} model... This is the 'magic' part!"):
                # Get score of the default baseline model
                forecaster_base.fit(y_train)
                y_pred_base = forecaster_base.predict(fh)
                mape_base = mean_absolute_percentage_error(y_test, y_pred_base)
                
                # Run the tuning
                tuner.fit(y_train)
                y_pred_tuned = tuner.predict(fh)
                mape_tuned = mean_absolute_percentage_error(y_test, y_pred_tuned)

            st.info(f"**Best Settings Found:** `{tuner.best_params_}`")

            col1, col2 = st.columns(2)
            # --- Use dynamic name for the baseline model metric ---
            col1.metric(f"Accuracy of {base_model_name}", f"{mape_base:.2%}")
            col2.metric("Accuracy AFTER Tuning", f"{mape_tuned:.2%}", delta=f"{(mape_base-mape_tuned):.2%}", delta_color="inverse")

            fig, ax = plot_series(y_train.tail(90), y_test, y_pred_tuned, labels=["Past Sales", "Actual Sales", "Tuned Forecast"])
            ax.set_title(f"Optimized {model_to_tune_choice} Forecast vs Actual Sales")
            st.pyplot(fig)
