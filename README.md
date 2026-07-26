# Transportation Network Clustering with Optimal Transport

This repository implements a transportation network clustering method that combines graph topology and node-level attributes using optimal transport-based methods. The project focuses on partitioning urban mobility networks such as Châteaubourg and London by integrating structural information with traffic and speed characteristics.

## Main functionalities

- Preprocessing of raw transportation data into structured graph and attribute representations.
- Construction of spatial and attribute-based distance matrices.
- Computation of affinity matrices and snake-based graph representations.
- Clustering with spectral methods and semi-relaxed Fused Gromov-Wasserstein (srFGW).
- Evaluation of clustering quality through connectivity, modularity, silhouette, and variance-based metrics.
- Example notebooks that reproduce experiments (located in top-level).

## Project goal

The goal of this project is to study how transportation networks can be partitioned by jointly considering:

- geometric or topological structure
- attributes (traffic profiles, speed distributions, etc.)

## Repository layout

- `data/`: raw and processed datasets for the Châteaubourg and London case studies.
- `src/transportation_otgp/`: Python package implementing the core workflow.
  - `graph.py`: graph and affinity matrix utilities.
  - `snake.py`: snake construction and similarity computation.
  - `clustering.py`: clustering methods such as FGW and spectral clustering.
  - `evaluation.py`: partition evaluation utilities.
- `preprocessing.ipynb`: notebook for preparing and transforming raw data into distance representations.
- `representations.ipynb`: notebook for building and inspecting representations.
- `use_cases.ipynb`: main notebook for experiments on Châteaubourg and London.
- `output/`: generated plots and exported figures.

## Requirements

This project is tested with Python 3.10+.

Install the dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Notable dependencies: numpy, scipy, pandas, scikit-learn, networkx, matplotlib, seaborn, POT (`ot`), dtaidistance, dtw.

## Usage

The main analysis workflow is organized around the notebooks:

1. Run `preprocessing.ipynb` to build graph and attribute representations.
2. Use `representations.ipynb` to inspect the resulting matrices and embeddings.
3. Run `use_cases.ipynb` for clustering experiments and evaluation.

## Data

The project uses two main case studies:

- Châteaubourg: road network with traffic and speed attributes.
- London: bike-sharing station network with flow and duration attributes.

The data are stored under the `data/` directory, with raw inputs in `data/raw/` and processed matrices in `data/processed/`.

### Downloading raw data

The notebooks expect the raw data to be available under `data/raw/`.

- Châteaubourg data: download the required files from the corresponding Zenodo repository : https://zenodo.org/records/21602918.
- London bike-sharing data: the raw files under `data/raw/tfl-bike-details/` should be downloaded from the Transport for London cycling data portal for the year 2024, under the stated license: https://tfl.gov.uk/corporate/terms-and-conditions/transport-data-service.
  You can access the data portal here: https://cycling.data.tfl.gov.uk/#!usage-stats%2F
- The file `livecyclehireupdates.xml` can be downloaded directly from: https://tfl.gov.uk/tfl/syndication/feeds/cycle-hire/livecyclehireupdates.xml

Once downloaded, place the files in the corresponding folders so that the notebooks can read them from `data/raw/`.
