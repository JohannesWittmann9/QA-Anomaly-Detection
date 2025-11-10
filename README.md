# Quantum Annelaing Anomaly Detection 🔬⚛️ 

## 🧠 Overview

This repository presents a novel unsupervised anomaly detection framework for cloud system monitoring data. The approach combines graph-based modeling of structural similarities with Quadratic Unconstrained Binary Optimization (QUBO), enabling scalable and structure-aware detection of anomalies in high-dimensional, unlabeled time series data.

Designed for compatibility with both classical and quantum solvers, the method is benchmarked against standard baselines and demonstrates superior performance in recall and balanced accuracy.

## 🚀 Key Features

- **Graph-Based Modeling**: Constructs similarity graphs over time-windowed feature vectors to capture contextual and structural dependencies.
- **QUBO Optimization**: Formulates anomaly assignment as a QUBO problem, balancing sparsity and label consistency.
- **Solver Flexibility**: Compatible with Simulated Annealing and Quantum Annealing (e.g., D-Wave systems).
- **Unsupervised Learning**: No labeled data required; ideal for dynamic, noisy, and heterogeneous environments.
- **Benchmarking**: Compared against Isolation Forest, K-Means, and a Quantum Autoencoder.

## 📊 Methodology

1. **Preprocessing**: Time series data is segmented into windows and transformed into feature vectors.
2. **Graph Construction**: Cosine similarity is used to build a weighted graph representing structural relationships.
3. **QUBO Formulation**: Anomaly detection is framed as a global optimization problem using QUBO.
4. **Optimization**: Solved using classical (Simulated Annealing) and quantum (Quantum Annealing) techniques.
5. **Evaluation**: Performance assessed using precision, recall, F1 score, balanced accuracy, and confusion matrices.

## 📦 Dataset

<img src="./screenshots/dataset.png" alt="Dataset" width="100%"/>

We conduct our experiments using the publicly available Server Machine Dataset (SMD) [1]. It contains five weeks of data from 28 different machines, collected from a large
internet company. With its size and scope, SMD is one of the biggest datasets for anomaly detection in multivariate time series (MVT). The machines are grouped into three clusters,
each consisting of 38 dimensions and an overall anomaly ratio of 4.16%. Describing anomalies in a more detailed fashion, we notice anomaly lengths are highly skewed (Mean = 90.1,
Median = 11.0, SD = 238.3), indicating the presence of rare but extremely long anomalies.

## 📈 Results

<img src="./screenshots/comparison_baselines.png" alt="Baseline Comparison" width="100%"/>

Notably, while SA currently provides the best overall trade off between precision and recall, QA achieves highly competitive results and offers a viable alternative- particularly
when recall and balanced accuracy are the top priorities. This suggests that QUBO-based methods are not only viable for anomaly detection, but may also be promising candidates
for low-latency or constrained-computation settings, where quantum annealers could provide hardware acceleration.
Despite some performance variance across individual machines due to differing anomaly patterns, QA consistently detects anomalies well, indicating good generalizability across
heterogeneous systems. The strong performance of QA without solver-specific tuning highlights the potential of QUBO
based anomaly detection as a scalable and future-proof solution, especially as quantum hardware continues to improve.


![Machine comparison](./screenshots/comparison_machines.png)

These results indicate that QA can match SA on machines with clearer patterns but may be more sensitive to noise
if subtle signal variations, highlighting the importance of per-machine feature behavior and anomaly density. Notably,
several machines show that tuning hyperparameter, such as  window size or the number of features, can yield improved
results, especially when they are aligned with the machine’s anomaly density or feature structure. This suggests that a one
size-fits-all configuration may not be optimal. At the same time, our findings demonstrate that our QUBO-based approach
can significantly outperform classical baselines on individual machines.

## 🧮 Technologies Used

- Python (for preprocessing and classical solvers)
- D-Wave Ocean SDK (for quantum annealing)
- Scikit-learn (for baseline models)
- NumPy, Pandas, Matplotlib (for data handling and visualization)

## 🧪 Getting Started

1. Clone the repository:
```bash
   git clone https://github.com/JohannesWittmann9/QA-Anomaly-Detection.git
   cd QA-Anomaly-Detection
```

You can install the required libraries using:
```bash
pip install -r requirements.txt
```

## General Information
The two scripts [classical simulated annealing](run_classical_sim_annealing.py) and [quantum annealing](run_quantum_sim_annealing.py)
everything can be computed and results in a csv with the results. How to run those two scripts is mentioned below.
But to gain a better overview of the other parts used in the scripts, section [Script Component Breakdown](#script-component-breakdown)

## Classical Simulated Annealing QUBO Optimizer

This script performs **simulated annealing** on a QUBO (Quadratic Unconstrained Binary Optimization) matrix, with the goal of finding the best solution by tuning the `lambda` parameter over a specified range.

### What It Does

- Generates QUBO matrices for different values of `lambda`
- Runs simulated annealing for each matrix
- Evaluates each solution with a custom metric
- Prints results and highlights the best one
- Returns csv with the results

### How to run

```bash
python run_classical_sim_annealing.py --lambda_min 0.1 --lambda_max 1.0 --lambda_step 0.1

```
You can change the values to your liking.

Results are saved to a csv file in [results](./evaluation_scripts/results)

There are more options available which are not required:

Additionally, you can specify the '--full_results' parameter (0 for False, 1 for True, Default 0) to see the results for all the different machines selected.
See this example of how to activate the functionality:
```bash
python run_classical_sim_annealing.py --lambda_min 0.1 --lambda_max 1.0 --lambda_step 0.1 --full_results 1

```
By specifying the '--separate_qubos' parameter (0 for False, 1 for True, Default 0), you can create separate models for each machine. By selecting 1, preprocessing for each machine will be custom. You do not need to set '--full_results' to see the results for all the different machines selected, that will happen automatically.
**Note**: If you did not set this flag previously, you might want to delete the vector files in `data/processed/vectors`, for you configuration if you have run this configuration before. This is because the preprocessing will be different for each machine, and the files will not be compatible with the new configuration.
See this example of how to activate the functionality:
```bash
python run_classical_sim_annealing.py --lambda_min 1 --lambda_max 5 --lambda_step 1 --separate_qubos 1

```

Two more options are available:
- multiple_seeeds (Wether the simulated annealing runs with more multiple seeds)
- simulation (A simulation with Dwave is used, instead of neal)
All those parameters need to be set with 0 or 1.


## Quantum Annealing QUBO Optimizer
This script performs **quantum annealing** on a QUBO (Quadratic Unconstrained Binary Optimization) matrix, with the goal of finding the best solution by tuning the `lambda` parameter over a specified range.

### How to run

```bash
python run_quantum_annealing.py --lambda_min 0.1 --lambda_max 1.0 --lambda_step 0.1

```

The script is the same as the [classical simulated annealing script](./run_classical_sim_annealing.py), but it does not 
have the options:
- multiple seeds &
- simulation

## Classical Baselines
### Baseline Execution
To execute a classical baseline, you need to run the command in the Classical_Baselines folder
```
cd Classical_Baselines
python classical_baselines.py 
```

You can select your vector files and baseline type with command-line arguments:

We use the same values as process data to customize the sliding window size, stride, number of features, feature extraction method, cluster selection and number of machines using command-line arguments:

- `--window_size`: Size of the sliding window (default: 100)
- `--stride`: Step size between windows (default: 50)
- `--num_features`: Number of features to extract (default: 20)
- `--type`: Feature extraction method: (default: 1)
  - `1`: Correlation
  - `2`: PCA
  - `3`: UMAP
  - `4`: Expert interpretation labels 
- `--cluster`: Cluster number (1, 2, or 3) (default: 1)
- `--num_machines`: Number of machines in the cluster: 1-8 for cluster1, 1-9 for cluster2, 1-11 for cluster3 (default: 8)

> **Note:** When choosing option `1` (Correlation), only test data will be evaluated because labels are required for correlation analysis.
> **Note:** Clusters are viewed as seperate datasets, and therefore can not be combined

- `--baseline`: Select the baseline type from the following options: (default: classic)
  - "classic": kmeans and isolation_forest
  - "naive": radom classifier and always normal classifier 
  - "all": (executes all possible baselines)

<!-- > **Note:** The `--file_name` should not include the file extension. The script will automatically append the appropriate extensions for train and test files. -->


**Example usage:**
```
python Classical_Baselines/classical_baselines.py --window_size 100 --stride 50 --num_features 20 --type 2 --cluster 2 --num_machines 5 --baseline all
```

## Logger
The Logger class is responsible for recording experiment metadata, configurations, system information, metrics, 
and errors in a structured JSON file. It helps ensure reproducibility and simplifies debugging and result tracking.
The logger can be found [here](./utils/logger.py).  

## Script Component Breakdown

### Data Preparation
To process the data, you need to run the following command:
```
cd data
python processData.py
```
<!-- This will create the necessary .npy files in the `Data/processed/vectors` directory. -->

You can customize the sliding window size, stride, number of features, feature extraction method, cluster selection and number of machines using command-line arguments:

- `--window_size`: Size of the sliding window (default: 100)
- `--stride`: Step size between windows (default: 50)
- `--num_features`: Number of features to extract (default: 20)
- `--type`: Feature extraction method: (default: 1)
  - `1`: Correlation
  - `2`: PCA
  - `3`: UMAP
  - `4`: Expert interpretation labels 
- `--cluster`: Cluster number (1, 2, or 3) (default: 1)
- `--num_machines`: Number of machines in the cluster: 1-8 for cluster1, 1-9 for cluster2, 1-11 for cluster3 (default: 8)

> **Note:** When choosing option `1` (Correlation), only test data will be evaluated because labels are required for correlation analysis.
> **Note:** Clusters are viewed as seperate datasets, and therefore can not be combined


**Example usage:**
```sh
python data/processData.py --window_size 200 --stride 75 --num_features 20 --type 2 --cluster 2 --num_machines 5
```

#### Output Files
After running the script, you will find the NumPy files (`.npy`) in `data/processed/vectors`.

These files are automatically named to include the **window size**, **stride size**, **number of features**, and **feature extraction type** (e.g., PCA, UMAP, Expert features, or correlation).  
This makes it easy to identify the configuration used for each file.

> **Test data files** will include the anomaly labels as the last column in each row.

**Example output filename:**
```
window100_stride50_features20_PCA_test.npy
```

### Generating QUBO
#### Similarity Matrix
To get the QUBO we first need to get the similarity matrix.
The similarity matrix can be calculated with the function [similarity_matrix_generator](./evaluation_scripts/similarity_matrix_generator/similarity_matrix_generator.py#L13)

#### QUBO
After the similarity matrix, we can calculate the QUBO matrix. 
There are two function. One is for the quantum run and one for the classical one.
The classical qubo generation can be found [here](./evaluation_scripts/qubo_generator/qubo_generator.py). The
qubo generatoin for the quantum run can be found [here](./quantum/qubo_generator_luna.py)

#### Checking Embedding
To check if the qubo matrix can be optimized on quantum hardware we used the function [check_embedding](./quantum/check_embedding.py)
which return a boolean.

#### Solvers
We used Neal from D-Wave for the classical solver and for quantum we used the Quantum Annealing Algorithm from D-Wave.

### Results
Results can are in csv file format and can be found in the directory [final_results](./evaluation_scripts/final_results).

## Evaluation
For the evaluation we created a few python files to generate plots. The results of the plots and the scripts can be found 
under [evaluation_plots](./evaluation_plots).

## Contribution

This project was in our practical course _Quantum Computing Programming_ at _LMU_.

## References

[1] Ya Su, Youjian Zhao, Chenhao Niu, Rong Liu, Wei Sun, and Dan Pei.
 Robust anomaly detection for multivariate time series through stochastic
 recurrent neural network. In Proceedings of the 25th ACM SIGKDD
 international conference on knowledge discovery & data mining, pages
 2828–2837, 2019.




