# What took time on Apple Silicon and NVIDIA?

We timed three different tasks. In every task the emulator and action sampling ran on the CPU. The accelerator setting selects the device for the PyTorch learning update. The visual victory was trained separately on the M2 CPU. These numbers describe the earlier experiments.

## 1. Elapsed time for a training process

[One row per run](../mesures/series/essais.csv) · [Timing by update](../mesures/series/mises-a-jour.csv) · [Evaluation history](../mesures/series/evaluations.csv) · [Input agreement](../mesures/series/appariement.csv) · [Medians](hardware.csv)

A fresh process made 300 updates. Four Snes9x workers each supplied 384 decisions per update, for 460,800 decisions and 13 deterministic checks per run. Three random seeds were common to all four configurations. A seed initializes a stream of random numbers. The four cases shared the initial actor and critic for each seed. The code sets the survival objective, a clockless observation, an opening jitter of up to 16 frames and the same shuffle schedule. See [the launcher](../perf_train.py) and [run ordering](../perf_series.py).

| Platform and update device | Seconds for the three seeds | Median decisions/s | Observed range |
|---|---|---:|---:|
| M2 CPU | 257.44, 257.14, 250.29 | 1,792 | 1,790–1,841 |
| M2 GPU via MPS | 326.32, 328.23, 294.87 | 1,412 | 1,404–1,563 |
| Intel CPU | 382.26, 380.17, 380.69 | 1,210 | 1,205–1,212 |
| NVIDIA GPU via CUDA | 411.08, 412.37, 409.96 | 1,121 | 1,117–1,124 |

The medians are descriptive. We included the twelve paired runs regardless of score. Four additional Mac runs are labelled unpaired. A [partial MPS run](../mesures/benchmarks/incomplete.json) stopped after 288 updates and was excluded. The 16 complete runs contain 4,800 updates and 208 evaluations. The actual starting batches match across devices. Only 134 of 900 groups of four inputs match by digest across all three seeds and 300 updates per seed. When a policy update alters future actions, its own training data change.

The raw per-run metric divides completed decisions by elapsed process time. The [analysis script](derive.py) takes the median of those ratios within each device. Individual time components include sample collection, moving the actor to the host, learning and evaluation checks. Startup and shutdown also count toward elapsed time. The medians of different components can come from different runs.

## 2. One PPO update on identical data

[Individual repetitions](../mesures/benchmarks/short-runs.csv) · [Group summaries](../mesures/benchmarks/short-summary.csv) · [Timing implementation](../perf_ppo.py) · [Fixed input preparation](../perf_fixture.py)

Filter to `suite=fixed` and `warmup=False`. Each large case uses the same 16 sequences of 512 decisions with five passes. Timings synchronize the accelerator. Early stopping on the divergence estimate is disabled in this test. Each entry below is the median of 12 measured runs.

| Update device | Groups of 512, 80 optimizer steps | Group of 8,192, 5 optimizer steps |
|---|---:|---:|
| M2 CPU | 143.45 ms | 96.22 ms |
| M2 MPS | 749.13 ms | 83.29 ms |
| Intel CPU | 724.05 ms | 433.69 ms |
| NVIDIA CUDA | 1,209.27 ms | 106.45 ms |

Within each column, devices do comparable optimization work. Between columns, the number of gradient updates changes. Larger groups change the learning dynamics. The rankings in this table cannot predict time to a particular score or game clear.

## 3. Short online measurements

In [the same file](../mesures/benchmarks/short-runs.csv), `suite=online` identifies short blocks of eight iterations with live sampling. Separate general-policy and segment cases and group by emulator worker count. Never pool a row timed without sample collection with one timed during live collection.

## Machines and scope

The Mac had an Apple M2 with four performance cores, four efficiency cores and a ten-core GPU. The Linux PC had a four-core, eight-thread Intel Core i7-3770 and an 8 GiB GeForce RTX 2060 SUPER. The paired experiments used Python 3.12.10, NumPy 2.6.0, PyTorch 2.7.1 and float32 on both hosts. PyTorch used one intra-op and one inter-op thread. The Mac also drove its desktop, while the PC was headless. The [recorded controls](../mesures/series/controles.json) describe the comparison environment. The default gameplay setup can use a different PyTorch build.

[Sensor samples](../mesures/benchmarks/sensors.csv) are grouped by trial. The release removes system timestamps, free-memory sizes and unrelated load information. Empty fields indicate that the corresponding probe was unavailable. GPU counters differ across macOS and Linux. In particular, NVIDIA board watts and Apple renderer utilization cannot be used to compare energy consumption. There is no measured joules-per-clear result.

## Verify the arithmetic locally

```sh
python3 research/derive.py
python3 research/appendix.py
```

These scripts read the archived measurements. Neither script starts an emulator, a new training job or a connection to another computer.

## Production lineage

The production campaigns were separate from the short tests and the paired hardware campaign. These start settings are transcribed from the project protocol. They describe how each branch was launched. The starting point did not prescribe the later schedule.

| Branch | General PPO checkpoint at launch | First target + guard | Exploratory workers |
|---|---|---:|---:|
| Early stage-one chain | M2 at 230,400 decisions | 56 + 42 | 4 × 3 trajectories |
| Focused timed route | M2 at 422,400 decisions | 50 + 38 | 4 × 3 trajectories |
| Visual route | M2 at 230,400 decisions | 45 + 28 | 4 × 2 trajectories |

The second campaign also used a PC-trained general actor at 1.44 million decisions and later the earlier M2 actor. The main and alternative timed campaigns shared the first 24,321 played decisions. [Main timed sessions](../mesures/production/campagne-sessions.csv), [alternative sessions](../mesures/production/alternative/campagne-sessions.csv) and [visual sessions](../mesures/production/reperes/campagne-sessions.csv) record changing exercises. Some early timed configuration fields are unavailable in the exported session tables. A blank field means unrecorded.

The [visual journal](../mesures/production/reperes/campagne-journal.jsonl) records the first update, progress snapshots, retries, acceptances and retreats. The [visual provenance file](../output/evidence/provenance-reperes.json) maps each retained actor to its selected update. It includes per-actor digests. Intermediate practice saves are not distributed.
