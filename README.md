# Edge Benchmark — Heterogeneous Graph Computing

Experimental benchmarking framework for evaluating graph algorithms on heterogeneous CPU/GPU architectures, with a focus on embedded computing, algorithmic performance and resource constraints.

Developed as an individual engineering project at **INSA Hauts-de-France**, this work explores parallel graph processing on the NVIDIA Jetson Nano platform, inspired by the paper *Analysis of Parallel Graph Applications* (ICPADS 2024).

## Project objectives

Graph algorithms involve irregular memory access patterns, dynamic workloads and data dependencies, making their efficient parallelization a challenging problem.

The main objectives of this project are to:

- Implement and evaluate graph algorithms across CPU and GPU architectures.
- Investigate the impact of different algorithmic execution strategies.
- Explore adaptive workload distribution between CPU and GPU.
- Analyze execution time, memory usage and computational resource consumption.
- Identify performance bottlenecks and limitations on resource-constrained embedded hardware.

## Experimental platform

The primary target platform is the **NVIDIA Jetson Nano Developer Kit**, an embedded computing platform combining an ARM CPU and a CUDA-capable GPU.

| Component | Specification |
|---|---|
| CPU | Quad-core ARM Cortex-A57 |
| GPU | NVIDIA Maxwell — 128 CUDA cores |
| Memory | 4 GB LPDDR4, shared between CPU and GPU |
| Operating system | Linux / NVIDIA JetPack |
| Programming language | Python |
| CPU computing | NumPy, SciPy |
| GPU computing | PyTorch, PyTorch Geometric, torch-scatter |

Additional benchmark results obtained on a desktop computer are included in the repository.

## Algorithm implementations

Three graph algorithms are investigated:

| Algorithm | Description |
|---|---|
| BFS — Breadth-First Search | Graph traversal and shortest paths in unweighted graphs |
| SSSP — Single-Source Shortest Path | Iterative distance relaxation, evaluated here with unit-weight edges |
| PageRank | Iterative computation of node importance within a graph |

The benchmarking framework explores several execution strategies:

- **Push / Pull:** propagation or collection of information between vertices.
- **Topology-driven / Data-driven:** global graph processing versus active workload processing.
- **Synchronous / Asynchronous:** different approaches to iterative updates.
- **CPU / GPU / Hybrid:** comparison of computational backends.

These strategies are explored through experimental implementations. Some configurations share the same underlying implementation.

### Adaptive CPU/GPU execution

An experimental hybrid BFS implementation explores dynamic workload distribution based on the size of the active frontier.

The execution strategy uses a configurable threshold, set to 5% of the total number of vertices in the original implementation:

- Small frontier: CPU execution.
- Large frontier: GPU execution, when CUDA is available.
- Return to CPU execution when the frontier becomes smaller.

This approach investigates the trade-off between GPU parallelism, execution overhead, synchronization and workload size.

## Benchmarking and performance analysis

The project includes an automated benchmarking framework designed to collect and analyze experimental performance metrics.

The main features include:

- Automated execution of algorithm configurations.
- Execution time measurement.
- Memory usage and CPU utilization monitoring.
- Graph traversal and iteration metrics.
- Power consumption monitoring on NVIDIA Jetson.
- Python profiling using `cProfile`.
- CSV and Excel result exports.
- Jupyter Notebook-based data analysis and visualization.
- Configurable execution timeouts.

### Datasets

Experiments were conducted using real-world graph datasets with different sizes and topological characteristics.

| Dataset | Graph type |
|---|---|
| CA-GrQc | Scientific collaboration network |
| Email-Eu-core | Email communication network |
| roadNet-PA | Road network |
| web-Google | Web hyperlink network |

The datasets originate from the [Stanford Network Analysis Project (SNAP)](https://snap.stanford.edu/data/).

Their diversity makes it possible to investigate how graph size, connectivity and topology influence algorithmic performance.

### Experimental observations

Historical benchmark results highlight several challenges associated with heterogeneous graph computing:

- GPU execution can provide substantial performance improvements for workloads suitable for tensor-based parallel processing.
- CPU execution remains relevant for workloads with limited parallelism.
- Graph topology and memory access patterns influence execution efficiency.
- Memory constraints can limit GPU processing on embedded platforms.
- Software implementation choices significantly affect measured CPU/GPU performance differences.

Historical benchmark results and profiling data are available in the repository.

These results represent exploratory comparisons between implementations rather than isolated measurements of hardware acceleration.

## Getting started

### Prerequisites

- Python 3.9 or later, as specified in the original project.
- NumPy and SciPy.
- PyTorch and PyTorch Geometric.
- Compatible CUDA-enabled PyTorch installation for GPU execution.

For NVIDIA Jetson devices, use PyTorch packages compatible with the installed JetPack, CUDA and ARM64 environment.

The original software environment may require platform-specific dependency versions.

### Installation

Clone the repository and create a virtual environment:

```bash
git clone <repository-url>
cd edge_benchmark

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

GPU-related dependencies may require a separate installation depending on the target platform.

### Run a single benchmark

CPU execution:

```bash
python main.py \
    --graph datasets/CA-GrQc.edgelist \
    --algorithm bfs \
    --backend cpu
```

GPU execution:

```bash
python main.py \
    --graph datasets/CA-GrQc.edgelist \
    --algorithm bfs \
    --backend gpu
```

Hybrid BFS execution:

```bash
python main.py \
    --graph datasets/CA-GrQc.edgelist \
    --algorithm bfs \
    --backend hyb
```

### Run automated benchmarks

```bash
python main.py \
    --benchmark-all \
    --backend gpu \
    --export-csv results_gpu.csv \
    --profile \
    --timeout 200
```

The benchmarking framework iterates over the datasets and supported algorithm configurations.

### Command-line options

| Option | Description |
|---|---|
| `--graph` | Input graph file (`.edgelist`, `.mtx`, `.txt`) |
| `--algorithm` | Algorithm selection: `bfs`, `sssp`, `pagerank` |
| `--backend` | Execution backend: `cpu`, `gpu`, `hyb` |
| `--source` | Source vertex for traversal algorithms |
| `--benchmark-all` | Run automated benchmark configurations |
| `--export-csv` | Output CSV file |
| `--profile` | Generate Python profiling data |
| `--energy` | Enable Jetson power monitoring |
| `--timeout` | Execution timeout in seconds |
| `--force-mp-timeout` | Force multiprocessing-based timeout handling |

## Results visualization

The `Notebook.ipynb` Jupyter Notebook provides tools for exploring and visualizing benchmark results.

Historical CSV files, Excel summaries and profiling data are included to document the original experiments.

## Repository structure

```text
edge_benchmark/
├── algos_cpu/       # NumPy / SciPy implementations
├── algos_gpu/       # PyTorch-based GPU implementations
├── algos_hybrid/    # Adaptive CPU/GPU BFS prototype
├── datasets/        # Graph datasets
├── history/         # Historical benchmark results
├── pstats/          # Python profiling data
├── utils/           # Graph loading and resource monitoring
├── main.py          # CLI and benchmark orchestration
├── Notebook.ipynb   # Experimental data analysis
├── requirements.txt
└── README.md
```

## Scope and known limitations

This repository is preserved as an academic research prototype.

- CPU and GPU implementations use different computational approaches and optimization levels. Reported speedups should not be interpreted as pure hardware acceleration.
- Numerical equivalence between algorithm variants requires further validation, particularly for directed graphs.
- Benchmark methodology could be improved through explicit CUDA synchronization, consistent metric aggregation and more controlled experimental conditions.
- The hybrid BFS implementation is exploratory and requires further validation of state synchronization and memory usage.
- GPU computation relies on CUDA-enabled PyTorch operations rather than custom CUDA C++ kernels.

The original NVIDIA Jetson Nano platform is no longer available. Consequently, the historical experimental results have not been revalidated on the original hardware.

## Future perspectives

Potential extensions of this work include:

- Optimized native C++ CPU implementations.
- Multithreaded execution using OpenMP.
- Native CUDA kernel development.
- Automated numerical validation against reference implementations.
- Improved sparse graph representations and memory management.
- More rigorous performance and energy efficiency comparisons.

## References

- *Analysis of Parallel Graph Applications* — ICPADS 2024.
- [Stanford Network Analysis Project — Graph Datasets](https://snap.stanford.edu/data/)
- [NVIDIA Jetson](https://developer.nvidia.com/embedded-computing)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [PyTorch Geometric Documentation](https://pytorch-geometric.readthedocs.io/)
- [SciPy Sparse Arrays and Matrices](https://docs.scipy.org/doc/scipy/reference/sparse.html)

---

**Academic engineering project — INSA Hauts-de-France**

Scientific computing · Graph algorithms · Heterogeneous computing · Embedded systems · Performance analysis
