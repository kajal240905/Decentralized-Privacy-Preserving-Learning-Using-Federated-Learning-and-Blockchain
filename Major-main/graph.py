import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "matplotlib is not installed. Install it with: pip install matplotlib"
    ) from exc


methods = [
    "GRU-FL", 
    "PBFL +\nSingle Mask", 
    "Full PBFL", 
    "PBFL +\nDouble Mask",
    "Adaptive client\nselection+pbfl\nsingle masking"
]

mae  = [0.758921, 0.410752, 0.404459,  0.758921, 0.421940]
mse  = [0.989926, 0.197549, 0.196783,  0.989926, 0.202117]
rmse = [0.994950, 0.444465, 0.443602, 0.994950, 0.449575]

x = np.arange(len(methods))
width = 0.25

# Figure size thoda bada kiya hai (width=10) taaki labels horizontal fit ho jayein
plt.figure(figsize=(10, 6))

plt.bar(x - width, mae, width, label="MAE")
plt.bar(x, mse, width, label="MSE")
plt.bar(x + width, rmse, width, label="RMSE")

plt.xlabel("Methods")
plt.ylabel("Error")
plt.title("Comparison of FL Methodologies")

# Yahan rotation=0 kar diya hai
plt.xticks(x, methods, rotation=0, fontsize=9) 
plt.legend()

plt.tight_layout()
plt.savefig("fl_comparison_horizontal.png", dpi=200)
print("Graph saved as fl_comparison_horizontal.png")

plt.show()