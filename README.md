# CS595 — Cache Optimization Using Transformer Architectures

A lightweight **iTransformer-based cache management system** for coordinated placement across a three-tier **DRAM / SSD / NVMe** hierarchy.

This project was developed for **CS 595 — Scalable Computing for AI** at Illinois Institute of Technology.

**Student:** Chandra Sekhar Punugoti  
**PhD Lead:** Neeraj Rajesh  
**Course:** CS 595 — Scalable Computing for AI  
**Semester:** Fall 2026

---

## Project Overview

Modern high-performance computing systems often use multiple memory and storage tiers because the fastest memory cannot hold the entire working set.

A cache-management policy must continuously decide:

- where a block should be placed,
- whether it should be promoted,
- whether it should be demoted,
- and which block should be evicted when capacity is limited.

Traditional policies such as LRU use simple rules based mainly on recency.

This project investigates whether a very small Transformer-based model can use recent I/O history to make coordinated multi-tier cache decisions while keeping inference overhead practical.

The project evolved from a standard Transformer prototype into a lightweight **337-parameter inverted Transformer (iTransformer)** implemented in Rust using the Candle framework.

---

## Project Evolution

The project was developed in several stages.

### Stage 1 — Standard Transformer

The initial implementation used a small standard Transformer.

A time-series dataset was first used to verify:

- sequence-window generation,
- normalization,
- self-attention,
- training,
- prediction,
- and inference-throughput measurement.

The standard Transformer used approximately:

- **625 parameters**
- embedding dimension = 8
- 2 attention heads
- feed-forward dimension = 16

Its best measured throughput was approximately:

**44.4K predictions/second**

---

### Stage 2 — Model Reduction

Smaller standard-Transformer configurations were evaluated to reduce inference cost.

Although reducing the number of parameters improved computational efficiency, aggressive shrinking also reduced useful predictive behavior.

This motivated a structural redesign rather than simply making the original Transformer narrower.

---

### Stage 3 — Inverted Transformer

The final model uses an **inverted Transformer architecture**.

Instead of treating the 32 historical time positions as Transformer tokens, the model treats the **eight I/O variables as tokens**.

Standard attention:

```text
32 history positions
32 × 32 = 1,024 attention entries
```

Inverted attention:

```text
8 variable tokens
8 × 8 = 64 attention entries
```

Therefore, the attention matrix is:

**16× smaller**

The final model contains:

```text
337 parameters
~1.32 KiB FP32 weights
```

---

## Final Model Configuration

```text
History length:       32
Input variables:      8

D_MODEL:              4
Attention heads:      1
Head dimension:       4
Feed-forward size:    8

Training batch size:  32
Epochs:               20
Learning rate:        0.001
Optimizer:            AdamW
Loss:                 Binary Cross-Entropy with Logits
```

---

## Input Features

Each sample contains the previous **32 accesses** for eight I/O variables.

The model input shape is:

```text
[batch, 8, 32]
```

The eight variables are:

1. Inter-arrival time
2. Request I/O size
3. File-offset change
4. Prior cache-hit state
5. Disk I/O size
6. Disk time
7. Simulated latency
8. Flash-cache state

The 32-value history of each variable is projected into a four-dimensional embedding before attention.

---

## iTransformer Architecture

The input is transformed as:

```text
[B, 8, 32]
      |
      v
History projection
32 -> 4
      |
      v
[B, 8, 4]
      |
      v
Q / K / V projections
      |
      v
8 x 8 self-attention
      |
      v
Output projection
      |
      v
Residual + LayerNorm
      |
      v
Feed-forward network
4 -> 8 -> 4
      |
      v
Residual + LayerNorm
      |
      v
Flatten
8 x 4 = 32
      |
      v
Prediction head
32 -> 1
      |
      v
Sigmoid
      |
      v
0-1 cache score
```

The attention calculation follows:

```text
Q = XWQ
K = XWK
V = XWV

Attention(Q,K,V) =
softmax(QK^T / sqrt(dk)) V
```

with:

```text
dk = 4
```

---

## Training

The model is trained using supervised learning.

The binary target is the trace's `cache_hit` value:

```text
0 = cache miss
1 = cache hit
```

Training configuration:

```text
Epochs:       20
Batch size:   32
Optimizer:    AdamW
Learning rate: 0.001
Loss:         Binary Cross-Entropy with Logits
```

In the latest recorded run, training loss decreased from approximately:

```text
Epoch 1:   0.617036
Epoch 20:  0.506177
```

---

## Dataset

The cache experiment uses a shard of the **Thesios storage I/O trace**.

Expected trace file:

```text
20240115_data-00000-of-00100
```

Dataset statistics used in the final experiment:

```text
Valid READ requests:        78,446
Files/blobs with READs:     10,440
Generated samples:          11,416

Training samples:            9,132
Test samples:                2,284

Training hits:               6,568
Training misses:             2,564

Test hits:                   2,132
Test misses:                   152
```

The train/test split is chronological so that future requests are not randomly mixed into the training data.

---

## Cache Simulator

The final model is connected to a three-tier cache simulator.

The hierarchy used in the main evaluation is:

```text
DRAM:   512 KiB
SSD:      2 MiB
NVMe:     4 MiB
```

Total modeled cache capacity:

```text
6.5 MiB
```

The reduced capacity is intentional because larger capacities produced too little eviction pressure to meaningfully compare cache policies.

---

## Cache Placement Policy

The iTransformer produces a score between 0 and 1.

The score is mapped to storage tiers using thresholds.

For the best configuration in the latest run:

```text
Score >= 0.85
    -> DRAM

0.55 <= Score < 0.85
    -> SSD

Score < 0.55
    -> NVMe
```

When capacity is exceeded:

```text
DRAM victim
    -> SSD

SSD victim
    -> NVMe

NVMe victim
    -> Eviction
```

Lower-scored blocks are preferred as victims.

Recency is used to break ties.

---

## Baseline

The main baseline is a three-tier **Least Recently Used (LRU)** policy.

For a fair comparison, both policies use:

```text
Same chronological test sequence
Same cache capacities
Same initial empty hierarchy
Same cache object representation
Same evaluation metrics
```

---

## Main Cache Results

The strongest final cache experiment produced:

| Metric | LRU | iTransformer |
|---|---:|---:|
| Hit ratio | 84.54% | 84.54% |
| Miss ratio | 15.46% | 15.46% |
| Byte-miss ratio | 40.87% | 40.87% |
| Evictions | 277 | 144 |
| Tier-to-tier data moved | 47.93 MiB | 31.94 MiB |

The iTransformer therefore maintained the same measured cache effectiveness while reducing:

```text
Evictions:
277 -> 144
48.01% reduction
```

and:

```text
Tier-to-tier data movement:
47.93 MiB -> 31.94 MiB
33.35% reduction
```

The main conclusion is therefore not that the Transformer universally beats LRU.

Instead:

**The lightweight learned policy matched LRU-level hit behavior in this experiment while substantially reducing internal cache movement.**

---

## Threshold Sweep

The following DRAM/SSD threshold pairs were evaluated:

```text
0.70 / 0.40
0.75 / 0.45
0.80 / 0.50
0.85 / 0.55
0.90 / 0.60
```

Latest results:

| DRAM Threshold | SSD Threshold | Hit % | Byte Miss % | Evictions | Data Moved |
|---:|---:|---:|---:|---:|---:|
| 0.70 | 0.40 | 84.54 | 40.87 | 149 | 37.86 MiB |
| 0.75 | 0.45 | 84.54 | 40.87 | 151 | 36.51 MiB |
| 0.80 | 0.50 | 84.54 | 40.87 | 151 | 33.22 MiB |
| **0.85** | **0.55** | **84.54** | **40.87** | **144** | **31.94 MiB** |
| 0.90 | 0.60 | 84.54 | 40.87 | 144 | 34.48 MiB |

The latest run therefore selected:

```text
DRAM threshold = 0.85
SSD threshold  = 0.55
```

---

## Throughput Benchmark

The model was benchmarked on CPU using an optimized Rust release build.

| Batch Size | Predictions/sec | us/score | ms/batch |
|---:|---:|---:|---:|
| 1 | 9,876 | 101.255 | 0.101 |
| 4 | 29,114 | 34.348 | 0.137 |
| 8 | 47,349 | 21.120 | 0.169 |
| 16 | 73,637 | 13.580 | 0.217 |
| 32 | 99,047 | 10.096 | 0.320 |
| 64 | 117,442 | 8.515 | 0.540 |
| 128 | 142,900 | 6.998 | 0.888 |
| **256** | **167,661** | **5.964** | **1.514** |

Peak measured throughput:

```text
167,661 score predictions/sec
```

Compared with the earlier standard Transformer:

```text
Standard Transformer:   ~44.4K predictions/sec
iTransformer:            ~167.7K predictions/sec
```

This corresponds to approximately:

```text
3.8x higher peak throughput
```

---

## One-Million-Decision Target

A project goal was to investigate whether the model could approach approximately:

```text
1,000,000 score decisions/second
```

The current peak result is:

```text
167,661 predictions/second
```

or approximately:

```text
16.77% of the 1M target
```

The remaining gap is approximately:

```text
5.96x
```

These numbers represent model score throughput under the assumption that one score corresponds to one I/O decision.

They should not be interpreted as physical SSD or NVMe IOPS.

---

## Project Structure

```text
iTransformer/
│
├── src/
│   └── main.rs
│
├── Cargo.toml
├── Cargo.lock
├── README.md
├── .gitignore
│
└── 20240115_data-00000-of-00100
    # Dataset file required locally but not committed to GitHub
```

---

## Requirements

The project was developed using:

```text
Rust
Cargo
Candle
CSV crate
```

Main Rust dependencies include:

```toml
candle-core = "0.11.0"
candle-nn = "0.11.0"
csv = "1.3"
```

---

## Running the Project

Install Rust if it is not already installed.

Check:

```powershell
rustc --version
cargo --version
```

Clone the repository:

```powershell
git clone https://github.com/punugotichandrasekhar/CS595-iTransformer-Cache-Optimization.git
```

Enter the project directory:

```powershell
cd CS595-iTransformer-Cache-Optimization
```

Place the required trace file in the project root:

```text
20240115_data-00000-of-00100
```

Then run:

```powershell
cargo run --release
```

The program will:

1. Load the I/O trace.
2. Generate 32-access history samples.
3. Normalize the input variables.
4. Train the 337-parameter iTransformer.
5. Evaluate classification diagnostics.
6. Run the score-threshold sweep.
7. Run the three-tier LRU baseline.
8. Compare cache-system metrics.
9. Benchmark inference throughput across batch sizes.

---

## Example Final Output

A successful run should contain sections similar to:

```text
iTransformer parameters: 337
Approximate FP32 weight size: 1.32 KB

Valid READ requests: 78446
Generated samples: 11416
Training samples: 9132
Test samples: 2284
```

followed by:

```text
ITRANSFORMER TEST RESULTS
```

```text
ITRANSFORMER SCORE-THRESHOLD SWEEP
```

```text
BEST PRACTICAL THRESHOLD CONFIGURATION
```

and:

```text
337-PARAMETER ITRANSFORMER THROUGHPUT BENCHMARK
```

---

## Important Notes

The current implementation has several experimental limitations:

- Training is initialized randomly, so exact scores can vary between runs.
- The threshold sweep was performed using the final test sequence.
- Some model features such as prior `cache_hit` and `from_flash_cache` originate from the source trace.
- Cache evaluation currently uses one trace shard.
- LRU is the primary completed baseline.
- Cache objects are represented using `filename + file_offset`.
- Request size is used as the cache-entry size.
- The simulator does not model complete physical DRAM/SSD/NVMe service latency.

Therefore, results should be interpreted as prototype-system measurements rather than universal cache-performance claims.

---

## Main Result

The final project demonstrates that a small inverted Transformer can substantially reduce model cost while maintaining useful cache behavior.

The final model:

```text
337 parameters
16x smaller attention matrix
~3.8x higher peak scoring throughput
84.54% hit ratio
48.01% fewer evictions than LRU
33.35% less tier-to-tier data movement than LRU
```

The central result is:

**A lightweight iTransformer can maintain LRU-level cache effectiveness on the evaluated trace while reducing internal cache movement and substantially improving inference throughput compared with the earlier standard Transformer.**

---

## Repository

GitHub:

https://github.com/punugotichandrasekhar/CS595-iTransformer-Cache-Optimization

---

## Author

**Chandra Sekhar Punugoti**

Master's in Artificial Intelligence  
Illinois Institute of Technology
