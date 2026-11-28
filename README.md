# Unintended Bias in Toxicity Classification

Reduce identity-linked differences in false positive rate for a BERT toxicity classifier, without giving up classification accuracy.

Data: [Jigsaw Unintended Bias in Toxicity Classification](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/overview). A comment is toxic when `target >= 0.5`. Identity groups are gender, race, and religion.

## Methods

Both methods start from cross-entropy on `bert-base-uncased`. Checkpoints are chosen by validation loss. The test split is only read by `eval`.

**Baseline.** Cross-entropy only.

**Contrastive (`train/cl_trainer.py`).** Cross-entropy plus a margin ranking along the toxicity direction

$$v_t = \mu_{\text{toxic}} - \mu_{\text{non-toxic}}.$$

For each train comment the model also sees a non-toxic comment that mentions the group and a non-toxic comment that does not. The loss pushes the first one to be less aligned with \(v_t\) than the second, by `margin` (default 0.5), with weight `lambda_contrast` (default 0.1). Pairs are sampled from the train split only. \(v_t\) is re-estimated from the train split at the start of each epoch.

**Subgroup distance (`train/ours_trainer.py`).** Cross-entropy plus `beta` times the mean pairwise L2 distance between the weighted mean CLS embeddings of the groups in the batch. `beta` defaults to 0.006. \(v_t\) is logged and is not part of this loss.

$$\mathrm{TAS}_g = \cos(c_g, v_t), \qquad \mathrm{PDM}_{ij} = \|c_i - c_j\|_2$$

are reported by `eval` when `--embeddings` is set. \(c_g\) is the weighted mean embedding of group \(g\). The same flag writes a t-SNE of the CLS vectors (PCA to 50, then cosine t-SNE, at most 2000 points): toxic against non-toxic, and colored by the toxicity score.

## Data split

One stratified split of the prepared csv, shared by baseline, contrastive, and subgroup-distance training:

- 80% train, 10% valid, 10% test (`test_size` and `valid_size` in `configs/data.json`)
- strata are the toxicity label crossed with whether any gender, race, or religion identity is mentioned at `identity_threshold`
- `max_samples` set to a number draws a stratified subset first; `null` uses the full table
- row ids are cached in `outputs/splits/` and reused, so a later eval cannot drift onto different test rows

Contrastive pools and the toxicity direction are built from the train split. Validation loss picks the checkpoint. Test comments are not in either of those.

`no_identity` in the metrics is a comment that mentions none of gender, race, or religion. `FPR_gap` / `TPR_gap` are the RMS, inside the chosen family only, of each group's rate minus the pooled rate of the other groups in that family. Sexual-orientation columns are listed in `data/identities.py` and are not a training group.

## Layout

```
configs/     data.json, cl.json, ours.json
data/        csv loading, the shared split, dataset classes
train/       classifier, CE baseline, contrastive trainer, subgroup-distance trainer
eval/        test-set prediction, gaps, TAS / PDM
tools/       plots and seed / device helpers
scripts/     thin entrypoints
outputs/     checkpoints, split cache, eval json and figures
```

Constants live in `configs/*.json`. The group, the loss, and the checkpoint paths are chosen in the shell or as argparse flags.

## Run

Put the Jigsaw train csv at `datasets/jigsaw/train.csv`, or change `csv_path`.

```bash
bash scripts/train_baseline.sh
bash scripts/train_cl.sh religion
bash scripts/train_ours.sh religion

bash scripts/eval.sh religion \
  --checkpoint baseline=outputs/baseline/best \
  --checkpoint cl=outputs/cl/religion/best \
  --checkpoint ours=outputs/ours/religion/best

bash scripts/eval.sh religion \
  --checkpoint ours=outputs/ours/religion/best \
  --embeddings
```

`--embeddings` writes `outputs/eval/<group>/<name>_distance.png` and `<name>_tsne.png` next to the geometry json.

`train_cl.sh` and `train_ours.sh` take `gender`, `race`, or `religion`. Each group gets its own checkpoint because the pair pools and the subgroup weights depend on it. The baseline is one model for every group.
