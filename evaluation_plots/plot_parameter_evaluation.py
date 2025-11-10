import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap

#use for plot 1
#csv_path = os.path.join("..", "evaluation_scripts", "final_results", "Run1_Expert_SA.csv")

#use for plot 6
#csv_path = os.path.join("..", "evaluation_scripts", "final_results", "Run2_SA.csv")

#user for plot 2-5
csv_path = os.path.join("..", "evaluation_scripts", "archive_results", "Run1_AllCombined.csv")


df = pd.read_csv(csv_path)
df = df[df["window_size"] <= 3700]
df = df[df["machine"] == "all_machines"]
save_plots = True

df['window_size'] = pd.to_numeric(df['window_size'], errors='coerce')
df['lambda'] = pd.to_numeric(df['lambda'], errors='coerce')
df['1_f1-score'] = pd.to_numeric(df['1_f1-score'], errors='coerce')
df['num_features'] = pd.to_numeric(df['num_features'], errors='coerce')
df['type'] = pd.to_numeric(df['type'], errors='coerce')
df['cluster'] = pd.to_numeric(df['cluster'], errors='coerce')

#Plot style
sns.set(style="whitegrid")
orange1 = "#FF8C42"
orange2 = "#FFA85C"
custom_oranges =[
    "#E2B59B",
    "#AC7749",
    "#F18D4E",
    "#FF6F00", 
    "#D93701",  
    
]

custom_oranges_cmap = LinearSegmentedColormap.from_list(
    "beautiful_oranges", custom_oranges, N=256
)

best_entry = df.loc[df['1_f1-score'].idxmax()]

#find best Lamda and window size (highest F1 Score)
best_lambda = best_entry['lambda']
best_window_size = best_entry['window_size']

print(f"[INFO] Best solution: Lambda = {best_lambda}, Window Size = {best_window_size}")

#Plot 1: F1 vs. window size with best Lambda
df_best_lambda = df[df["lambda"] == best_lambda]
plt.figure(figsize=(8, 5))
sns.lineplot(data=df_best_lambda, x="window_size", y="1_f1-score", marker="o", color=orange2)
plt.title(f"F1-Score vs. Window Size (λ = {int(best_lambda)})")
plt.xlabel("Window Size")
plt.ylabel("F1-Score")
plt.grid(True)
plt.tight_layout()
if save_plots:
    plt.savefig("plots/Parameter_evaluation/f1_vs_windowsize_best_lambda.png")
plt.show()

#Plot 2: Boxplot - F1 distribution by type 
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x="type", y="1_f1-score", palette="Oranges")
plt.title("F1-Score Distribution via Type (2=PCA, 3=UMAP, 4=Korrelation)")
plt.xlabel("Type")
plt.ylabel("F1-Score")
plt.tight_layout()
if save_plots:
    plt.savefig("plots/Parameter_evaluation/f1_boxplot_typen.png")
plt.show()

#Plot 3: Scatterplot: window size vs. F1 by type
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x="window_size", y="1_f1-score", hue="type", palette=custom_oranges_cmap)
plt.title("Influence of window size on F1 score")
plt.xlabel("Window Size")
plt.ylabel("F1-Score")
plt.legend(title="Type")
plt.tight_layout()
if save_plots:
    plt.savefig("plots/Parameter_evaluation/f1_scatter_windowsize_typen.png")
plt.show()

#Plot 4: Heatmap Type vs Cluster 
pivot = df.pivot_table(values='1_f1-score', index='type', columns='cluster')
plt.figure(figsize=(10, 6))
sns.heatmap(pivot, cmap=custom_oranges_cmap, annot=True, fmt=".2f", cbar_kws={'label': 'F1-Score'})
plt.title("F1-Score via Type and Cluster")
plt.xlabel("Cluster")
plt.ylabel("Type")
plt.tight_layout()
if save_plots:
    plt.savefig("plots/Parameter_evaluation/f1_heatmap_typ_cluster.png")
plt.show()

#Plot 5: Lineplot- F1 vs. window size by type
plt.figure(figsize=(10, 6))
sns.lineplot(data=df, x="window_size", y="1_f1-score", hue="type", palette=custom_oranges_cmap, estimator="mean", marker="o")
plt.title("F1 score via window size (aggregated per type)")
plt.xlabel("Window Size")
plt.ylabel("Ø F1-Score")
plt.tight_layout()
if save_plots:
    plt.savefig("plots/Parameter_evaluation/f1_lineplot_windowsize_by_typ.png")
plt.show()

#Plot 6: 3D Plot F1 vs. window size vs. features
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(df["window_size"], df["num_features"], df["1_f1-score"],
                c=df["1_f1-score"], cmap=custom_oranges_cmap, s=60)
ax.set_xlabel("Window Size")
ax.set_ylabel("Number Features")
ax.set_zlabel("F1-Score")
ax.set_title("3D Plot: F1 vs. Window Size vs. Features")
fig.colorbar(sc, label="F1-Score", shrink=0.5)
plt.tight_layout()
if save_plots:
    plt.savefig("plots/Parameter_evaluation/f1_3dplot_window_features.png")
plt.show()



