

# A Spatio-Temporal GCN-LSTM Framework for Pickup Probability Prediction and Sequential Route Recommendation in Ride-Hailing Services

This repository contains the data and Python scripts I used for my paper *A Spatio-Temporal GCN-LSTM Framework for Pickup Probability Prediction and Sequential Route Recommendation in Ride-Hailing Services*, with Ruchi Gupta.

## Requirements

For this project, I use the following Python packages (installed inside `tf39_env`):

1. [**NetworkX**](https://networkx.org/) for building and studying the origin-destination region graph.
2. **TensorFlow** (`tensorflow.compat.v1`, with `tf.disable_eager_execution()`) — deep learning backend for the GCN-LSTM model, written in TF1-style graph/session code (placeholders, `tf.nn.dynamic_rnn`, `LSTMCell`).
3. **NumPy** for tensor construction and array operations.
4. **pandas** for loading and aggregating the raw ride CSVs and the demand/supply/pickup matrices.
5. **scikit-learn** (`sklearn.metrics.mean_absolute_error`) for the test MAE and historical-mean baseline comparison.
6. **SciPy** (`scipy.sparse`) for the sparse-matrix utilities used by the GCN.
7. **Matplotlib** for the training/validation loss curve and the OD graph plot.

## Description

Vacant ride-hailing drivers have to repeatedly decide where to search next for a passenger. I built a two-stage framework to answer that question using real trip data from the Ola ride-hailing platform in Bengaluru, India.

**Stage 1 — Pickup probability prediction.** A Graph Convolutional Network (GCN) builds a spatial graph directly from historical origin-destination trip flows across 50 Bengaluru regions, rather than from road-network topology. Two parallel LSTM branches then model short-term (hourly) and long-term (daily) demand patterns on top of the GCN's spatial features, producing a predicted pickup probability for every region, one hour ahead.

**Stage 2 — Sequential route recommendation.** A depth-first search generates candidate multi-hop routes over a sparsified version of the OD graph. Each candidate is scored with an expected-profit criterion that combines the predicted pickup probability, historical regional fares, and travel cost. A destination-capacity coordination rule then spreads recommendations across regions so multiple drivers aren't repeatedly steered toward the same hotspot (*recommendation overload*).

I trained and evaluated this on roughly 50,000 Bengaluru Ola bookings aggregated into hourly demand/supply/pickup-probability snapshots across 50 regions. The GCN-LSTM predictor reaches a test MAE of 0.4095, against 0.4112 for a historical-mean baseline. Across 150 simulated sequential driver queries, the recommendation module produces route utility scores between 0.825 and 1.066 (mean 0.993) and distributes recommendations across all 50 regions.

This repository includes three folders, **data**, **script**, and **results**.

## Data files

The **data** folder contains the raw and processed data I use. Specifically, the folder contains the following data files:

1. Raw ride bookings: `Bengaluru_Ola.csv` / `Bengaluru_Ola__version_1_.xlsb` — 49,999 records covering January 2024, with pickup/drop location, timestamps, booking status, fare, and driver/customer details.
2. Area-to-node mapping: `mapping.csv` — 50 rows mapping Area-1 … Area-50 to Node_ID 0–49.
3. Origin-destination adjacency matrix: `Adjacency_matrix.csv` — 50×50 historical trip-count matrix between regions.
4. Average fare per region: `average_values_per_node.csv` — average booking value, average ride distance, and trip count per node.
5. Hourly demand/supply/pickup-probability matrices: `Demand_matrix.csv`, `Supply_matrix.csv`, `PickupProb_matrix.csv` — 721 rows × 50 regions.
6. Model input tensors: `Sample_input_india.npy` (721, 50, 3), `X_India.npy` (720, 50, 3), `Y_India.npy` (720, 50).

   ```python
   # To reconstruct the model input tensor provided with this repository, please run the following code
   demand = pd.read_csv("Demand_matrix.csv").iloc[:, 1:].to_numpy()
   supply = pd.read_csv("Supply_matrix.csv").iloc[:, 1:].to_numpy()
   pickup = pd.read_csv("PickupProb_matrix.csv").iloc[:, 1:].to_numpy()

   tensor = np.stack([demand, supply, pickup], axis=-1)
   np.save("Sample_input_India.npy", tensor)

   x = tensor[:-1]
   y = tensor[1:, :, 2]
   np.save("X_India.npy", x)
   np.save("Y_India.npy", y)
   ```
7. Cached day/hour history-window indices: `day_T720_d3_h4_i0-…-23_b{begin}_e{end}` and `hour_T720_d3_h4_i0-…-23_b{begin}_e{end}` — four splits each (`b0_e20` train, `b20_e23` validation, `b23_e30` test, `b0_e30` full span), matching the 408/72/168/648 sample counts in Table 3 of the paper.

## Script files

The **script** folder contains the core scripts I use for data processing, prediction, and route optimization.

1. Tensor construction: `create_tensor.py` builds `Sample_input_India.npy` from the three matrix CSVs; `Create_label.py` splits it into `X_India.npy` / `Y_India.npy`.
2. Windowing and splitting: `myutil_india.py` (`get_split_idx`, `generate_time_slices`, `part_data_time_slice`); `generate_indices.py` caches the results to the `day_.../hour_...` files.
3. GCN-LSTM model definition: `inits.py`, `layers.py`, `metrics.py`, `models.py`, and the shared (mostly legacy) `utils.py`.
4. Pickup probability prediction: `gcn_lstm_india.py` / `gcn_lstm_india_testing.py`. The summary of model output is shown in the **results** folder.
5. Route optimization: `sequential_route_recommendation.py`. The sample result is shown in the **results** folder.
6. `tests/` — `test_generate_time_slices.py`, `test_myutil_india.py`, `test_part_data_time_slice.py`.

### A note on imports / how to run this

`gcn_lstm_india_testing.py` mixes two import styles: `from myutil_india import (...)` (a plain sibling-file import) and `from gcn.inits import glorot, zeros` (a package-style import, which only works if the parent of `gcn/` is also on `sys.path`). So I run it either as:

- `python -m gcn.gcn_lstm_india_testing` from inside `script/` (the parent of `gcn/`), **or**
- with `PYTHONPATH` set to include `script/`, running `python script/gcn/gcn_lstm_india_testing.py` directly.

## Results

The **results** folder holds whatever `gcn_lstm_india_testing.py` writes out:

1. Training/validation loss curve: `loss_curve.png`.
2. Test-set predictions: `gcn_lstm_predictions.csv` — also what `sequential_route_recommendation.py` reads in as `pickup_prob`.
3. Baseline comparison: `baseline_comparison.csv` (`historical_mean` vs. `gcn_lstm`).
4. Per-run hyperparameter/MAE log: `summary_result_of_<model>_<timestamp>.csv`.

## Running the pipeline

1. `create_tensor.py` → `Sample_input_India.npy` (skip if it's already in `data/`).
2. `Create_label.py` → `X_India.npy`, `Y_India.npy` (skip if already there).
3. `python -m gcn.gcn_lstm_india_testing` (from `script/`) → trains the model, writes everything in [Results](#results).
4. `sequential_route_recommendation.py` → point it at `mapping.csv`, `Adjacency_matrix.csv`, `average_values_per_node.csv`, and the `results/gcn_lstm_predictions.csv` from step 3, then run it interactively.
