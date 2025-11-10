import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import ast
import os
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, confusion_matrix

csv_path = os.path.join("..", "evaluation_scripts", "final_results", "Run1_Expert_Sa.csv")
df = pd.read_csv(csv_path)

df = df[df["window_size"] <= 3700]

df = df[df["machine"] == "all_machines"]

best_entry = df.loc[df['1_f1-score'].idxmax()]

#y_true = np.array(ast.literal_eval(best_entry["solution"]))
y_pred = np.array(ast.literal_eval(best_entry["prediction"]))

print(y_pred)

f1 = best_entry["1_f1-score"]
precision = best_entry["1_precision"]
recall = best_entry["1_recall"]
print(f"[INFO] F1={f1:.3f}, Precision={precision:.3f}, Recall={recall:.3f}")
print(f"[INFO] window_size={best_entry['window_size']}, lambda={best_entry['lambda']}, type={best_entry['type']}, cluster={best_entry['cluster']}")

#load windows with labels
data_suffix = "cluster1_machines8_window375_stride187_features20_Expert_test.npy"
data_path = f"../Data/processed/vectors/{data_suffix}"
data = np.load(data_path)
print(data.shape)

#extract anomaly labels of feature vectors
#y_true = data[:, -1].astype(int)
y_true = np.array(ast.literal_eval(best_entry["solution"]))

#calculate metrics
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1-Score:  {f1:.3f}\n")



#Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Oranges")
plt.title(f"Confusion Matrix (F1 = {f1:.3f})")
plt.tight_layout()
plt.savefig("plots/Metrics_bestResult/confusionMatrix.png")
plt.show()

#Timeline-Plot
window_id = np.arange(len(y_true))
plt.figure(figsize=(14, 4))
#plt.plot(window_id, y_true, label="True Anomaly Label", color="black", linestyle="--", alpha=0.7)
#plt.plot(window_id, y_pred, label="Predicted Anomaly", color="#FF8C42", alpha=0.7)
#plt.step(window_id, y_true, where="mid", label="True Anomaly Label", color="black", linestyle="--", alpha=0.7)
#plt.step(window_id, y_pred, where="mid", label="Predicted Anomaly", color="#FF8C42", alpha=0.7)
#plt.scatter(window_id[y_pred == 1], y_pred[y_pred == 1], color="#FF8C42", s=10, alpha=0.6, label="Predicted Anomaly (dots)")
plt.bar(window_id, y_true, width=1.0, alpha=0.3, color="black", label="True Anomaly Label")
plt.bar(window_id, y_pred, width=1.0, alpha=0.3, color="#FF8C42", label="Predicted Anomaly")

plt.xlabel("Window Index")
plt.ylabel("Anomaly (0 / 1)")
plt.title("Anomaly Prediction over Time")
plt.legend()
plt.tight_layout()
plt.grid(True)
plt.savefig("plots/Metrics_bestResult/TimelineAnomalies.png")
plt.show()