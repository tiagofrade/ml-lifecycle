# ML lifecycle

Three small projects that follow a model through its life: keeping track of it, training it within a compute budget, and serving it under load.

| | Question | Stack |
|---|---|---|
| [1. Model registry](1-model-registry) | Which model is this, what data was it trained on, and which one should I pick? | scikit-learn, pandas |
| [2. Transfer learning](2-transfer-learning) | How does freezing a pretrained network affect accuracy and training time? | PyTorch, torchvision |
| [3. Model serving](3-model-serving) | How far do batching and caching push a single inference server? | FastAPI, asyncio, PyTorch |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Model serving

A text classifier on 20 Newsgroups: one shared sentence encoder (`all-MiniLM-L6-v2`) feeding four interchangeable heads (logistic regression, random forest, gradient boosting and an MLP).

```
POST /predict → queue → micro-batch → prediction cache → embedding cache → encoder → heads
```

The same server runs in three configurations, so each optimization can be measured separately:

| `SERVING_MODE` | What it adds |
|---|---|
| `baseline` | One request at a time |
| `batching` | Up to 16 requests per batch, waiting at most 50 ms, plus an LRU cache keyed by (model, text) |
| `sharing` | An LRU cache of embeddings keyed by text, shared by all heads, and in-batch deduplication |

**Results**

![Mean and p95 latency against request rate](3-model-serving/results/latency.png)

<details>
<summary>All measurements</summary>

| Repeated | RPS | Configuration | Mean (ms) | p95 (ms) | Texts encoded / requests |
|---|---|---|---|---|---|
| 0% | 1 | baseline | 58 | 121 | 29 / 29 |
| 0% | 1 | batching | 98 | 138 | 29 / 29 |
| 0% | 1 | sharing | 108 | 151 | 29 / 29 |
| 0% | 5 | baseline | 44 | 106 | 167 / 167 |
| 0% | 5 | batching | 143 | 235 | 167 / 167 |
| 0% | 5 | sharing | 126 | 210 | 167 / 167 |
| 0% | 10 | baseline | 83 | 203 | 317 / 317 |
| 0% | 10 | batching | 159 | 333 | 317 / 317 |
| 0% | 10 | sharing | 146 | 292 | 317 / 317 |
| 0% | 20 | baseline | 405 | 922 | 601 / 601 |
| 0% | 20 | batching | 197 | 333 | 601 / 601 |
| 0% | 20 | sharing | 190 | 332 | 601 / 601 |
| 0% | 30 | baseline | 7933 | 14288 | 903 / 903 |
| 0% | 30 | batching | 243 | 403 | 903 / 903 |
| 0% | 30 | sharing | 238 | 394 | 903 / 903 |
| 10% | 1 | baseline | 61 | 128 | 29 / 30 |
| 10% | 1 | batching | 109 | 140 | 30 / 30 |
| 10% | 1 | sharing | 106 | 146 | 30 / 30 |
| 10% | 5 | baseline | 44 | 103 | 164 / 164 |
| 10% | 5 | batching | 123 | 188 | 162 / 164 |
| 10% | 5 | sharing | 113 | 195 | 159 / 164 |
| 10% | 10 | baseline | 85 | 195 | 319 / 319 |
| 10% | 10 | batching | 146 | 260 | 306 / 319 |
| 10% | 10 | sharing | 138 | 238 | 296 / 319 |
| 10% | 20 | baseline | 601 | 1120 | 599 / 599 |
| 10% | 20 | batching | 206 | 357 | 572 / 599 |
| 10% | 20 | sharing | 190 | 323 | 549 / 599 |
| 10% | 30 | baseline | 8392 | 15427 | 914 / 914 |
| 10% | 30 | batching | 245 | 391 | 865 / 914 |
| 10% | 30 | sharing | 238 | 399 | 829 / 914 |
| 20% | 1 | baseline | 41 | 89 | 29 / 30 |
| 20% | 1 | batching | 105 | 140 | 30 / 30 |
| 20% | 1 | sharing | 100 | 135 | 29 / 30 |
| 20% | 5 | baseline | 49 | 118 | 159 / 159 |
| 20% | 5 | batching | 127 | 201 | 155 / 159 |
| 20% | 5 | sharing | 119 | 193 | 144 / 159 |
| 20% | 10 | baseline | 76 | 185 | 321 / 321 |
| 20% | 10 | batching | 147 | 258 | 293 / 321 |
| 20% | 10 | sharing | 140 | 257 | 272 / 321 |
| 20% | 20 | baseline | 815 | 1595 | 617 / 617 |
| 20% | 20 | batching | 185 | 315 | 552 / 617 |
| 20% | 20 | sharing | 183 | 314 | 512 / 617 |
| 20% | 30 | baseline | 8976 | 17198 | 913 / 913 |
| 20% | 30 | batching | 236 | 385 | 796 / 913 |
| 20% | 30 | sharing | 228 | 380 | 747 / 913 |

</details>

Encoder on a laptop GTX 1050, one 30-second run per point. Two baseline requests failed, both at 1 request per second (one each at 10% and 20% repeated); latencies cover successful requests only.

**Design notes**

- Load is open-loop: requests arrive at Poisson times whether or not the server keeps up, so queueing shows up in the latency.
- Every text outside the hot pool is used once, and caches are cleared before each run. A 0% repeat rate really means no repeats.
- The queue is FIFO and unbounded: under overload, requests wait rather than fail. A production version should cap it and return 503.
- Batching trades latency at low load for capacity: in these runs it was slower up to 10 requests per second and faster from 20.
- Embedding sharing encoded up to 7% fewer texts than batching alone, but its latency gain was no larger than the gap between the two with 0% repeats, where they do the same work. That makes it indistinguishable from noise here.

```bash
cd 3-model-serving
python scripts/train_models.py    # trains the four heads
python scripts/benchmark.py       # all configurations, about 25 minutes or more
python scripts/plot_results.py
pytest                            # no downloads needed
```

To run just the server: `SERVING_MODE=sharing uvicorn server:create_app --factory`

## 2. Transfer learning

ResNet18 on 10,000 CIFAR-10 images, 5 epochs, comparing training from scratch, full fine-tuning, three freeze depths and mixed precision.

**Results**

| Run | Accuracy | Training time | Inference (100 images) | Trainable parameters | Seeds |
|---|---|---|---|---|---|
| `scratch_run` | 59.6% ± 4.5 | 524 s | 260 ms | 11,181,642 | 3 |
| `ft_full` | 77.0% ± 5.4 | 508 s | 237 ms | 11,181,642 | 3 |
| `freeze_early` | 84.0% ± 0.6 | 330 s | 242 ms | 11,024,138 | 3 |
| `freeze_mid` | 86.2% ± 1.6 | 233 s | 243 ms | 8,398,858 | 3 |
| `frozen_linear` | 85.2% ± 0.4 | 199 s | 241 ms | 5,130 | 3 |
| `ft_full_amp` | 77.2% ± 5.1 | 423 s | 236 ms | 11,181,642 | 3 |

Mean ± standard deviation over seeds, on a laptop GTX 1050. The GPU was running slower during the first two runs (seed 0 of `scratch_run` and `ft_full`), which inflates the average training time of both by a few percent, and the inference time of `scratch_run`.

**Design notes**

- BatchNorm layers in frozen blocks stay in eval mode during training, so they keep their ImageNet statistics.
- Each configuration runs with several seeds, because differences of one or two points can be noise.

```bash
cd 2-transfer-learning
python scripts/prepare_data.py
python scripts/run_all.py         # 6 configurations x 3 seeds, resumable
python scripts/evaluate.py
```

## 1. Model registry

A file-based registry on the Titanic dataset: three dataset versions, twelve models, and a JSON record for each with hyperparameters, metrics, timings and lineage (which model it was derived from, and how).

**Results**

| Model | Data | CV accuracy | Test accuracy | Training time |
|---|---|---|---|---|
| Decision tree (depth 3) | v2 | 82.3% | 77.9% | 3 ms |
| Logistic regression | v3 | 81.6% | 77.9% | 8 ms |
| SVM | v2 | 81.5% | 77.1% | 23 ms |
| Gradient boosting | v3 | 81.3% | 78.2% | 115 ms |
| Gradient boosting | v2 | 81.0% | 77.1% | 123 ms |
| Logistic regression (C=0.01) | v2 | 80.4% | 75.9% | 5 ms |
| Logistic regression | v2 | 79.4% | 77.1% | 5 ms |
| Random forest | v2 | 79.2% | 78.6% | 156 ms |
| KNN | v2 | 79.0% | 75.9% | 5 ms |
| Random forest | v3 | 78.9% | 76.7% | 193 ms |
| Decision tree (depth 10) | v2 | 76.0% | 79.0% | 3 ms |
| Logistic regression | v1 | 69.0% | 67.2% | 49 ms |

With a training budget of 0.1 s, the selection rule picks a decision tree of depth 3. Adding `sex` and `embarked` (v1 to v2) takes logistic regression from 69.0% to 79.4%, a bigger gain than any change of algorithm on the same data.

**Design notes**

- Models are selected on 5-fold cross-validation. The test split is only used for reporting.
- All dataset versions share the same train/test rows, and missing values are filled using the training split only.

```bash
cd 1-model-registry
python scripts/00_setup.py
python scripts/01_dataset_versioning.py
python scripts/02_train_and_register.py
python scripts/03_model_selection.py --budget 0.1
```

Data: [Titanic, OpenML 40945](https://www.openml.org/d/40945).

<sub>Based on coursework for [Machine Learning Model Management and Inference](https://github.com/deem-teaching/MLMMI) (SS26).</sub>
