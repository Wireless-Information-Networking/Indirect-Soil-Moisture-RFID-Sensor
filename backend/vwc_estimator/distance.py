import pandas as pd, numpy as np

beta, a, depth = 0.48736, 3.9830, 0.15

test_csv = "pipeline_results/regular_model/03_vwc_estimator/alpha_wet_vwc_test.csv"
df = pd.read_csv(test_csv)
D, vwc = df["distance"].values, df["vwc"].values

for dd_cm in [-20.0, 20.0]:
    dd = dd_cm / 100.0
    d_alpha = 40.0 * beta * np.log10((D + dd) / D) / (17.372 * depth)
    dvwc    = vwc * (np.exp(d_alpha / a) - 1)
    print(f"dd = {dd_cm:+.0f} cm ? mean |?VWC| = {np.mean(np.abs(dvwc)):.3f} %VWC, "
          f"max = {np.max(np.abs(dvwc)):.3f} %VWC")