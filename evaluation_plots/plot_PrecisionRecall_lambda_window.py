import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

csv_path = os.path.join("..", "evaluation_scripts", "final_results", "Run1_Expert_Sa.csv")
df = pd.read_csv(csv_path)
df = df[df["window_size"] <= 3700]

df = df[df["machine"] == "all_machines"]

best_entry = df.loc[df['1_f1-score'].idxmax()]

#find best Lamda and window size (highest F1 Score)
best_lambda = best_entry['lambda']
best_window_size = best_entry['window_size']


#window sizes in data set 
window_sizes = df['window_size'].unique()
lambdas = sorted(df['lambda'].unique())


precision_color = "#FFA85C"
recall_color = "#FC6508" 

#Precision & Recall vs. Lambda with best window size
df_best_ws = df[df["window_size"] == best_window_size]
plt.figure(figsize=(10, 5))
sns.lineplot(data=df_best_ws, x="lambda", y="1_precision", label="Precision", marker="o", color=precision_color)
sns.lineplot(data=df_best_ws, x="lambda", y="1_recall", label="Recall", marker="o", color=recall_color)
plt.title(f"Precision & Recall vs Lambda (window_size = {int(best_window_size)})", fontsize=14)
plt.xlabel("Lambda")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/Precision_Recall/precision_recall_vs_lambda_best_windowsize.png")
plt.show()

#Precision & Recall vs. window size with best lambda
df_best_lambda = df[df["lambda"] == best_lambda]
plt.figure(figsize=(10, 5))
sns.lineplot(data=df_best_lambda, x="window_size", y="1_precision", label="Precision", marker="o", color=precision_color)
sns.lineplot(data=df_best_lambda, x="window_size", y="1_recall", label="Recall", marker="o", color=recall_color)
plt.title(f"Precision & Recall vs Window Size (lambda = {int(best_lambda)})", fontsize=14)
plt.xlabel("Window Size")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/Precision_Recall/precision_recall_vs_windowsize_best_lambda.png")
plt.show()

#3D-Plot: Lambda, Window size, Precision & Recall
fig = plt.figure(figsize=(12, 6))

# Precision
ax1 = fig.add_subplot(121, projection='3d')
sc1 = ax1.scatter(df["lambda"], df["window_size"], df["1_precision"], c=df["1_precision"], cmap="Oranges", s=50)
ax1.set_title("3D Plot: Lambda vs Window Size vs Precision")
ax1.set_xlabel("Lambda")
ax1.set_ylabel("Window Size")
ax1.set_zlabel("Precision")
fig.colorbar(sc1, ax=ax1, label='Precision')

# Recall
ax2 = fig.add_subplot(122, projection='3d')
sc2 = ax2.scatter(df["lambda"], df["window_size"], df["1_recall"], c=df["1_recall"], cmap="Oranges", s=50)
ax2.set_title("3D Plot: Lambda vs Window Size vs Recall")
ax2.set_xlabel("Lambda")
ax2.set_ylabel("Window Size")
ax2.set_zlabel("Recall")
fig.colorbar(sc2, ax=ax2, label='Recall')

plt.tight_layout()
plt.savefig("plots/Precision_Recall/3dplot_precision_recall_lambda_windowsize.png")
plt.show()

