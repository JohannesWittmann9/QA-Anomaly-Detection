import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

csv_path = os.path.join("..", "evaluation_scripts", "final_results", "Run1_Expert_Sa.csv")
#csv_path = os.path.join("..", "evaluation_scripts", "results", "SA_wi_3280_3300_1_la_0.0_35.0_1.0_ty_4_1QUBO_NoCustomPre.csv") 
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

#Plot style
sns.set(style="whitegrid")
orange1 = "#FF8C42"  # dunkleres Orange
orange2 = "#FFA85C" 

#Plot 1: F1 vs. Lamda with best window size
df_best_ws = df[df['window_size'] == best_window_size]

plt.figure(figsize=(10, 5))
sns.lineplot(data=df_best_ws, x="lambda", y="1_f1-score", marker="o", color=orange1)
plt.title(f"F1-Score vs. Lambda (window_size = {int(best_window_size)})")
plt.xlabel("Lambda")
plt.ylabel("F1-Score")
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/F1/f1_vs_lambda_best_window_size.png")
plt.show()

#Plot2: F1 vs. window size with best Lamda
df_best_lambda = df[df["lambda"] == best_lambda]

plt.figure(figsize=(8, 5))
sns.lineplot(data=df_best_lambda, x="window_size", y="1_f1-score", marker="o", color=orange2)
plt.title(f"F1-Score vs. Window Size (λ = {int(best_lambda)})")
plt.xlabel("Window Size")
plt.ylabel("F1-Score")
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/F1/f1_vs_windowsize_best_lambda.png")
plt.show()


print(f"[INFO] Best solution has Lamda = {best_lambda}")


sns.set(style="whitegrid")
orange_palette = sns.color_palette("Oranges", n_colors=5)

pivot = df.pivot_table(values='1_f1-score', index='window_size', columns='lambda')

#Heatmap: Lambda vs. Window size
plt.figure(figsize=(14, 8))
sns.heatmap(
    pivot,
    cmap="Oranges",
    cbar_kws={'label': 'F1-Score'}
)
plt.title("Heatmap of F1-Score: Lambda vs Window Size", fontsize=14)
plt.xlabel("Lambda")
plt.ylabel("Window Size")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("plots/F1/f1_heatmap_lambda_vs_windowsize_clean.png")
plt.show()

#Scatterplot_ Lambda vs. F1 (colors = window sizes)
custom_oranges = ["#FF8C42", "#FF9933", "#FFAA33", "#FFB347", "#FFA07A"]

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="lambda",
    y="1_f1-score",
    hue="window_size",
    palette=custom_oranges,
    s=100
)
plt.title("F1-Score vs Lambda (Farben = Window Size)", fontsize=14)
plt.xlabel("Lambda")
plt.ylabel("F1-Score")
plt.legend(title="Window Size")
plt.tight_layout()
plt.savefig("plots/F1/f1_scatter_lambda_windowsize_custom_orange.png")
plt.show()

#3D-Plot: Lambda, window size, F1 score
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(df["lambda"], df["window_size"], df["1_f1-score"], c=df["1_f1-score"], cmap="Oranges", s=50)
ax.set_xlabel("Lambda")
ax.set_ylabel("Window Size")
ax.set_zlabel("F1-Score")
ax.set_title("3D Plot of F1-Score over Lambda and Window Size")
fig.colorbar(sc, label="F1-Score", shrink=0.5)
plt.tight_layout()
plt.savefig("plots/F1/3dplot_lambda_windowsize_f1.png")
plt.show()