# Canonical training-side split hashes

These hashes cover the ordered index arrays for `train_fit`, `probe_pool`, and
`val_sanity`. They are generated without constructing an official test loader:

```bash
python scripts/print_splits.py --dataset fmnist
python scripts/print_splits.py --dataset cifar10
python scripts/print_splits.py --dataset covertype
```

| Dataset | Training-pool size | SHA-256 |
|---|---:|---|
| Fashion-MNIST | 60000 | `4f02701d49602d24b8ff92d95ed0807406aeacfbdec6dd31e2fc954daa7cf748` |
| CIFAR-10 | 50000 | `7b8c763764d91bd5694754ece06816a534a72fb796ef0bf4f6678a25a9aa90c1` |
| Covertype | 464809 | `db7802845859eb022f85e16043cead331b20616af60878927938925165ff979d` |

Covertype has no publisher-defined train/test partition. Before applying the
three-way training-side split, BSF reserves a seeded, stratified 20% population
test partition. The choice and its validation are recorded as a level-2 decision.
