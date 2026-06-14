# MeanFlow and iMF on Fashion-MNIST

PyTorch experiments comparing MeanFlow and Improved MeanFlow (iMF) for
class-conditional, low-NFE generation on Fashion-MNIST.

The repository includes training, sampling, a dedicated classifier-feature
FashionMNIST-FID implementation, reproducible real-statistics validation, and
the final NFE 1/2/4 evaluation results.

## Results

All scores use 10,000 class-balanced generated images, seed `0`, CFG `4.25`,
and the same FashionMNIST classifier and test10k real statistics. Lower is
better.

| Model | Checkpoint | NFE 1 | NFE 2 | NFE 4 | Mean |
|---|---|---:|---:|---:|---:|
| iMF | `step_0152000.pt` | 10.4147 | **2.2964** | **1.0410** | **4.5840** |
| MeanFlow | `step_0166000.pt` | **10.3134** | 2.5885 | 1.2721 | 4.7247 |

Full machine-readable results and checkpoint hashes are available in
[`results/metrics.json`](results/metrics.json).

### Sample visualizations

The grids below are the best-checkpoint sample sheets produced during
evaluation, sourced from
[`logs/fashion_mnist_imf`](logs/fashion_mnist_imf) (iMF) and
[`logs/fashion_mnist_mf`](logs/fashion_mnist_mf) (MeanFlow). Each grid is a
class-conditional sample sheet with the same seed and CFG `4.25` as the FID
scores above:

- **Columns (10):** one per Fashion-MNIST class, left to right — T-shirt/top,
  Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.
- **Rows (8):** eight independent samples per class.
- **NFE (number of function evaluations):** how many sampling steps the model
  takes. NFE 1 is single-step generation; NFE 2 and 4 trade more compute for
  sharper, more coherent samples. Reading each row left to right shows how
  quality improves as the step budget grows.

At NFE 1 both models already produce recognizable garments, but fine structure
(straps, prints, sole detail) is softer; by NFE 4 textures and silhouettes are
noticeably crisper. This matches the FID trend in the table — both models
improve sharply from NFE 1 to NFE 2/4, with iMF leading at NFE 2 and 4 and
MeanFlow marginally ahead at NFE 1.

#### iMF

| NFE 1 | NFE 2 | NFE 4 |
|---|---|---|
| ![iMF NFE 1](results/imf/grid_nfe1.png) | ![iMF NFE 2](results/imf/grid_nfe2.png) | ![iMF NFE 4](results/imf/grid_nfe4.png) |

#### MeanFlow

| NFE 1 | NFE 2 | NFE 4 |
|---|---|---|
| ![MeanFlow NFE 1](results/meanflow/grid_nfe1.png) | ![MeanFlow NFE 2](results/meanflow/grid_nfe2.png) | ![MeanFlow NFE 4](results/meanflow/grid_nfe4.png) |

## Installation

Python 3.11 and a recent CUDA-enabled PyTorch build are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Fashion-MNIST is downloaded automatically to `data/` and is not stored in
Git.

## Training

Train iMF:

```bash
python train.py --config configs/fashion_mnist.py --run_suffix imf
```

Train the MeanFlow baseline:

```bash
python train.py --config configs/fashion_mnist_mf.py --run_suffix mf
```

Resume from a checkpoint:

```bash
python train.py \
  --config configs/fashion_mnist.py \
  --run_suffix imf \
  --resume path/to/step_0152000.pt
```

Multi-GPU training is supported through Accelerate:

```bash
accelerate launch --num_processes 2 \
  train.py --config configs/fashion_mnist.py --run_suffix imf
```

## FashionMNIST-FID

This project does not report standard Inception-FID. `FashionMNIST-FID` uses
the 128-dimensional pre-logits features of a fixed Fashion-MNIST classifier:

- classifier input: single-channel `32x32`, `float32`, range `[0, 1]`
- real distribution: complete Fashion-MNIST test set (10,000 images)
- fake distribution: class-balanced generated samples
- statistics and Frechet distance: `float64`
- released classifier acceptance threshold: at least 93% test accuracy

Train the feature classifier and evaluate a checkpoint:

```bash
python train_fid_classifier.py \
  --data_root data \
  --output logs/fashion_mnist_fid/classifier.pt

python evaluate.py \
  --ckpt path/to/checkpoint.pt \
  --config configs/fashion_mnist.py \
  --sample_steps 1 2 4 \
  --num_samples 10000 \
  --rebuild_real_stats
```

The convenience script trains the classifier when needed and evaluates all
requested checkpoints:

```bash
scripts/run_fashionmnist_fid.sh \
  --ckpt path/to/checkpoint.pt \
  --config configs/fashion_mnist.py
```

See [`FashionMNIST-FID 评估方案.md`](FashionMNIST-FID%20评估方案.md) for the
full metric contract and cache-validation rules.

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## Checkpoints

The selected generation checkpoints are about 226 MB each and exceed
GitHub's normal 100 MB Git object limit. They should be distributed as GitHub
Release assets rather than committed to the repository:

- iMF: `step_0152000.pt`
- MeanFlow: `step_0166000.pt`
- FashionMNIST-FID classifier: `classifier.pt`
- classifier-specific test10k real statistics

SHA256 values are recorded in [`results/metrics.json`](results/metrics.json).

## Project Layout

```text
configs/                    MeanFlow and iMF experiment configs
models/                     DiT generator and FID classifier
results/                    Final visualizations and metrics
scripts/                    Evaluation convenience scripts
tests/                      Metric and input-contract tests
train.py                    Generator training
train_fid_classifier.py     Feature-classifier training
evaluate.py                 Sampling and FashionMNIST-FID evaluation
fashion_mnist_fid.py        Metric implementation and cache validation
```

## References

- Jiarui Hai, [MeanFlow reference implementation](https://github.com/haidog-yaqub/MeanFlow)
- Geng et al., [Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447)
- Geng et al., [Improved Mean Flows: On the Challenges of Fastforward Generative Models](https://arxiv.org/abs/2512.02012)
- [Official iMeanFlow implementation](https://github.com/Lyy-iiis/imeanflow)

## License

MIT. This project builds on the MIT-licensed MeanFlow reference
implementation; see [`LICENSE`](LICENSE).
