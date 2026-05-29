import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Amplifier ─────────────────────────────────────────────────────────────────

amp = pd.read_csv(
    "amp.txt",
    sep="\t",
    header=0,
    names=["vin", "vout"],
)
amp = amp.apply(pd.to_numeric, errors="coerce").dropna()

vin  = amp["vin"].values
vout = amp["vout"].values

with np.errstate(divide="ignore", invalid="ignore"):
    gain = np.where(vin != 0, vout / vin, np.nan)

# Crop the initial high-gain transient (output offset at small Vin blows up
# the ratio). Keep only the stable operating region.
gain_mask  = np.isfinite(gain) & (gain <= np.nanpercentile(gain, 99))
mean_gain  = np.nanmean(gain[gain_mask])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Transfer characteristic
ax1.plot(vin, vout, color="red", linewidth=2.0, label="Transfer characteristic")
ax1.set_xlabel("$V_{in}$ [V]")
ax1.set_ylabel("$V_{out}$ [V]")
ax1.set_title("Amplifier Transfer Characteristic")
ax1.legend()
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.margins(0)

# Voltage gain (cropped)
ax2.plot(vin[gain_mask], gain[gain_mask], color="blue", linewidth=2.0,
         label="Voltage gain $V_{out}/V_{in}$")
ax2.axhline(mean_gain, color="black", linestyle="--", linewidth=1.2,
            label=f"Mean gain = {mean_gain:.2f}")
ax2.set_xlabel("$V_{in}$ [V]")
ax2.set_ylabel("Gain  $V_{out}/V_{in}$")
ax2.set_title("Voltage Gain vs $V_{in}$")
ax2.legend()
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.margins(0)

fig.tight_layout()
fig.savefig("amplifier_plots.pdf", bbox_inches="tight", dpi=600)
print("Saved amplifier_plots.pdf")


# ── Filter (Bode magnitude) ───────────────────────────────────────────────────

def parse_mag_db(s):
    m = re.search(r'\(([-\d.e+]+)dB', str(s))
    return float(m.group(1)) if m else np.nan

filt_raw = pd.read_csv(
    "filter_response.txt",
    sep="\t",
    header=0,
    names=["freq", "tf"],
    encoding="latin-1",
)

freq   = pd.to_numeric(filt_raw["freq"], errors="coerce").values
mag_db = np.array([parse_mag_db(v) for v in filt_raw["tf"]])

mask = np.isfinite(freq) & np.isfinite(mag_db) & (freq > 0)
freq, mag_db = freq[mask], mag_db[mask]

passband_max = mag_db[0]
cutoff_level = passband_max - 3.0

crossings = np.where(np.diff(np.sign(mag_db - cutoff_level)))[0]
if len(crossings):
    idx = crossings[0]
    f0, f1 = freq[idx], freq[idx + 1]
    g0, g1 = mag_db[idx], mag_db[idx + 1]
    fc = np.exp(np.log(f0) + (cutoff_level - g0) / (g1 - g0) * (np.log(f1) - np.log(f0)))
else:
    fc = None

fig2, ax = plt.subplots(figsize=(6, 4))

ax.semilogx(freq, mag_db, color="red", linewidth=2.0, label="$|H(f)|$")
ax.axhline(cutoff_level, color="gray", linestyle=":", linewidth=1.0,
           label=f"{cutoff_level:.1f} dB")

if fc is not None:
    ax.axvline(fc, color="black", linestyle="--", linewidth=1.2,
               label=f"$f_c$ = {fc:.2f} Hz")

ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("Gain [dB]")
ax.set_title("Filter Response")
ax.legend()
ax.grid(True, which="both", linestyle="--", alpha=0.5)
ax.xaxis.set_major_formatter(ticker.LogFormatterSciNotation())
ax.set_xlim(freq.min(), freq.max())

fig2.tight_layout()
fig2.savefig("filter_bode.pdf", bbox_inches="tight", dpi=600)
print(f"Saved filter_bode.pdf  (fc ≈ {fc:.2f} Hz)" if fc else "Saved filter_bode.pdf")
