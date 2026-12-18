# Independent reproduction of the CelebA and BDD-OIA experiments

I reran your CelebA and BDD-OIA experiments (`docs/wiki/SECOND_DATASETS.md`) from scratch on a Linux machine (CelebA features on CUDA, BDD-OIA torch parts on CPU, since the scripts fall back to CPU when MPS is unavailable), with the same data and your scripts (only the CelebA feature device was changed). **All results reproduce.** Headline numbers match within 0.001 and every ranking is identical. The few remaining gaps most likely come from the hardware change and from step-shaped thresholds (isotonic calibration, near-tied tree splits). None affects a conclusion.

**Data.** CelebA: Hugging Face `flwrlabs/celeba`, same 4 shards as yours (17,134 / 6,623 / 6,654). BDD-OIA: the preprocessed release of [rsbench](https://unitn-sml.github.io/rsbench/) (Zenodo [11612556](https://zenodo.org/records/11612556), `BDD-OIA-preprocessed.zip`, md5 `cb6749f789fbd3b63ea12dc8ee6bc639`): 2048-d embeddings, official splits 16,082 / 2,270 / 4,572.

## Key numbers

| | Your run | Reproduction |
|---|---|---|
| CelebA, P(all \| reason) | 0.693 [0.682, 0.704] | 0.694 [0.683, 0.705] |
| CelebA, readers / teacher / tree | 0.890 / 0.879 / 0.875 | identical |
| BDD-OIA audit, pooled P(all) | 0.5343, n = 6,433 | 0.5337, n = 6,434 |
| BDD-OIA, independence ratio (pooled) | 1.003 | 1.003 |
| BDD-OIA, certified retrain (0.75 / 0.8 / 0.85) | 0.630 / 0.739 / 0.786 | 0.628 / 0.738 / 0.785 |
| BDD-OIA, label noise (ε = 0.05 → 0.3) | 0.485 / 0.439 / 0.355 / 0.279 | 0.485 / 0.440 / 0.355 / 0.279 |
| Methods: ours / erasure / top-k / random | 0.534 / 0.699 / 0.578 / 0.682 | 0.534 / 0.698 / 0.577 / 0.677 |
| Families: joint_mlp / sequential / seq_T / cbm | 0.622 / 0.542 / 0.534 / 0.513 | 0.631 / 0.550 / 0.534 / 0.512 |

The oracle gain, the MLP readers and the ladder also match. CelebA differs on only 7 of 6,654 test predictions.

## Notable gaps

- **joint_mlp (+0.009)**: it is the only model trained end to end by gradient descent, which is likely not bit-reproducible across CPU and MPS. Accuracy is unchanged, but the distilled stop tree differs. The confidence intervals overlap.
- **sequential, stop action (0.632 vs 0.598)**: the tree takes a different near-tied split.
- **B_cal curve**: its coverage points shift because the isotonic score is piecewise constant. Where the coverage levels line up, the values agree (0.650 vs 0.652 at 51%). The "0.681 at 31%" point in `SECOND_DATASETS.md` has no counterpart in my run.

## Suggestions

1. Your committed `bdd_oia_experiments.json` (n = 6,423) and `bdd_oia_audit.json` (n = 6,433) seem to come from different runs. Regenerating both in the same run would fix this.
2. In the paper, report B_cal at robust coverage levels (e.g. 51%, 5.5%) rather than 31%.

## Commands run

All commands were run from `grounded_vision/`.

**CelebA.** The stage scripts read and write in their own folder, so I copied them to `tmp/celeba_run/` and ran them there. The only edit is the device in stage B: `mps` was replaced by `cuda`.

```bash
python celeba_audit_stage_a_export.py train train-00000-of-00019.parquet train-00001-of-00019.parquet
python celeba_audit_stage_a_export.py valid valid-00000-of-00003.parquet
python celeba_audit_stage_a_export.py test  test-00000-of-00003.parquet
for s in train valid test; do python celeba_audit_stage_b_features.py $s; done
python celeba_audit_stage_c_audit.py
```

**BDD-OIA**

```bash
PYTHONPATH=bankexp python scripts/rsbench_bdd_audit.py
python scripts/rsbench_bdd_experiments.py --out results/run_indep/bdd_oia_experiments.json
python scripts/rsbench_bdd_methods.py --out results/run_indep/bdd_oia_methods.json
```

Full comparisons are available on request.