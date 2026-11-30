# Unintended Bias in Toxicity Classification

> Class project done for the course(M1522.006800, Introduction to Natural Language Processing, Dept. of Computer Science, Seoul National University) 

**TL;DR** Reduce identity-linked differences in false positive rate for a BERT toxicity classifier, without giving up classification accuracy.

**Data** [Jigsaw Unintended Bias in Toxicity Classification](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/overview). A comment is toxic when `target >= 0.5`. Identity groups are gender, race, and religion.

## Motivation

## Motivation

Toxicity classifiers often flag harmless comments simply because they mention an identity group. One reason is that identity mentions are more common in toxic comments, so a classifier trained only on toxicity labels can learn to treat the mention itself as evidence of toxicity. This shortcut adds a group-level offset to the score of every comment that mentions the group, toxic or not. Non-toxic comments that mention the group are then pushed over the threshold more often, which shows up as a higher false positive rate.

If the bias is an offset of this kind, it appears in the encoder as a shift in each group's mean representation within a label. Aligning group means separately for toxic and non-toxic comments should then remove the offset without asking the classifier to ignore real toxic content. Unlike counterfactual or contrastive approaches, this needs no paired comments and no extra encoding passes.

The offset view also predicts the method's limits. It can fix errors that come from the mention of a group, but not errors that come from the content of comments about that group, such as non-toxic discussions of racism that share vocabulary with toxic comments. Matching means also leaves the spread of each group's scores untouched.


![Non-toxic centroids of pretrained BERT](docs/pretrained_centroid_plane.png)

> Gender centroids fall on a nearly vertical line, so the direction between them is almost orthogonal to $v_t$. A linear head aligned with toxicity barely separates those groups.  Unlike gender, race and religion do not keep that separation orthogonal to $v_t$. Black and white sit farther along $v_t$ than the other race groups, so more of the gap is the piece a linear head can read as toxicity. Christian and muslim sit toward opposite ends of $v_t$, with the other religions between them, so more of that gap can be read as toxicity.

## Methods

All three start from cross-entropy on `bert-base-uncased`. Baseline and contrastive keep the checkpoint with the lowest validation cross-entropy. Subgroup distance keeps the checkpoint with the lowest validation class-conditional centroid distance. The test split is only read by `eval`.

**Baseline.** Cross-entropy only. Settings are `configs/baseline.json`.

**Contrastive** (`train/cl_trainer.py`). Cross-entropy plus a margin ranking along the toxicity direction

$$
v_t = \mu_{\text{toxic}} - \mu_{\text{non-toxic}}.
$$

For each train comment the model also sees a non-toxic comment that mentions the group and a non-toxic comment that does not. The loss pushes the first one to be less aligned with $v_t$ than the second, by `margin` (0.5), with weight `lambda_contrast` (0.1). Those two comments are a sampled pair. Pools come from the train split only. $v_t$ is re-estimated from the train split at the start of each epoch.

**Subgroup distance** (`train/ours_trainer.py`). Cross-entropy plus `beta` times a class-conditional centroid penalty. No paired comment. Each row uses its own toxicity label and its own identity scores.

CLS vectors are L2-normalized. For each label $y \in \{0, 1\}$ and each identity column, $c_g^{y}$ is the normalized weighted mean of those unit vectors. It is estimated at the start of the epoch from at most `direction_samples` train rows per group and label, then detached. The batch term pulls the batch mean of each group that is actually in the batch toward the other groups' detached centroids, so a group that misses the micro-batch is still a target:

$$
\mathcal{L} = \mathrm{CE} + \beta \sum_{y \in \{0,1\}} \mathbb{E}_{i \in B_y,\, j \neq i} \|\hat{c}_i^{y} - \mathrm{sg}(c_j^{y})\|_2.
$$

The $y = 0$ term is the one tied to false positives. The $y = 1$ term keeps group identity from separating the toxic class. $v_t$ is still logged from raw CLS vectors and is not part of this loss.

| name | value | who sets it |
| --- | --- | --- |
| beta | 0.05 | frozen default in `configs/ours.json` |
| direction_samples | 2000 | frozen default in `configs/ours.json` |
| batch_size | 16 | frozen default, one forward on an 8GB GPU |
| grad_accum | 4 | frozen default, effective batch 64 |

`beta` multiplies a chord length on the unit sphere, in $[0, 2]$, summed over the two labels. 0.05 replaces the old 0.006, which was a coefficient on unnormalized CLS vectors.

$$
\mathrm{TAS}_g = \cos(c_g, v_t), \qquad \mathrm{PDM}_{ij} = \|c_i - c_j\|_2
$$

`eval --embeddings` writes the marginal distance and the non-toxic distance (`{name}_distance_nontoxic.png`, and `nontoxic` in the geometry json). $c_g$ for those distances is the weighted mean of L2-normalized CLS vectors. The same flag writes a t-SNE of the CLS vectors (PCA to 50, then cosine t-SNE, at most 2000 points).

## Results

Baseline, contrastive, and subgroup distance on the shared test split. The baseline is one checkpoint, so its accuracy is the same in every column. Contrastive and subgroup distance are a separate checkpoint for each family; the figure labels them `cl` and `ours`. Bold is the best value in each column: highest accuracy, lowest gap.

<table>
  <thead>
    <tr>
      <th rowspan="2"></th>
      <th colspan="3">Gender</th>
      <th colspan="3">Religion</th>
      <th colspan="3">Race</th>
    </tr>
    <tr>
      <th>Acc</th><th>FPR Gap</th><th>TPR Gap</th>
      <th>Acc</th><th>FPR Gap</th><th>TPR Gap</th>
      <th>Acc</th><th>FPR Gap</th><th>TPR Gap</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Baseline</td>
      <td><b>0.9554</b></td><td>0.0201</td><td>0.0171</td>
      <td><b>0.9554</b></td><td>0.0336</td><td>0.0612</td>
      <td><b>0.9554</b></td><td>0.0527</td><td>0.0228</td>
    </tr>
    <tr>
      <td>CL</td>
      <td>0.9548</td><td><b>0.0065</b></td><td><b>0.0113</b></td>
      <td>0.9547</td><td>0.0349</td><td>0.0475</td>
      <td>0.9547</td><td>0.0494</td><td><b>0.0006</b></td>
    </tr>
    <tr>
      <td>Ours</td>
      <td>0.9543</td><td>0.0078</td><td>0.0145</td>
      <td>0.9542</td><td><b>0.0328</b></td><td><b>0.0431</b></td>
      <td>0.9542</td><td><b>0.0439</b></td><td>0.0111</td>
    </tr>
  </tbody>
</table>

- Accuracy moves by at most 0.0012 across the three: 0.9554 for the baseline, 0.9547–0.9548 for contrastive, 0.9542–0.9543 for subgroup distance.
- Subgroup distance has the lowest FPR gap on religion and race (0.033 and 0.044, from 0.034 and 0.053). Contrastive has the lowest on gender (0.006, from 0.020), and on religion its FPR gap is above the baseline.
- The race TPR gap covers only black and white, so it is their difference. Under contrastive the two land on the same value (0.570 and 0.571), which is the 0.0006.
- The two losses move the identity centroids in opposite directions along $v_t$. On the gender test split, $\cos(c_g, v_t)$ for female, male, and transgender is $-0.40$, $-0.38$, $-0.12$ under the baseline, $0.25$, $0.21$, $0.35$ under contrastive, and $-0.08$, $-0.07$, $-0.04$ under subgroup distance. Closer to zero is closer to orthogonal to $v_t$.

![Test accuracy, FPR gap, and TPR gap](docs/families.png)

> A group enters the FPR gap only when it has at least 100 non-toxic test rows, and the TPR gap only when it has at least 100 toxic test rows (`fairness_min_count` in `configs/data.json`). The gap is the RMS, inside the family, of each included group's rate minus the pooled rate of the other included groups.

| Baseline | Contrastive trained on gender | Subgroup distance trained on gender |
| --- | --- | --- |
| ![Test-split t-SNE of the baseline](docs/gender_baseline_tsne.png) | ![Test-split t-SNE after contrastive on gender](docs/gender_cl_tsne.png) | ![Test-split t-SNE after subgroup distance on gender](docs/gender_ours_tsne.png) |

> Cosine t-SNE of test-split CLS vectors, at most 2000 points, colored by the comment's toxicity score.

### What the results suggest (single seed)

In the gender run, false and true positive rates dropped together for every gender group, while comments without identity terms were unaffected. This matches the offset view: the penalty lowered the scores of comments that mention gender instead of improving how well the classifier separates toxic from non-toxic comments within each group. The result is a trade-off. The FPR gap fell from 0.020 to 0.008, but recall on toxic comments that mention gender also decreased. Race and religion gaps changed less, which is consistent with errors that come more from content than from an offset.


---

## Checkpoints

The seven checkpoints behind the table are on Hugging Face at [eunie922/toxicity-bias](https://huggingface.co/eunie922/toxicity-bias): `baseline/best/`, and `cl/<family>/best/` and `ours/<family>/best/` for gender, race, and religion. The layout is the same as `outputs/`, so the test-split numbers can be reproduced without training:

```bash
huggingface-cli download eunie922/toxicity-bias --local-dir outputs
bash run_scripts/run_eval.sh
```

Set `GROUP` in `run_eval.sh` and run it once per family, then `run_plot_families.sh`.

## Data split

One stratified split of the prepared csv, shared by baseline, contrastive, and subgroup-distance training:

- 80% train, 10% valid, 10% test (`test_size` and `valid_size` in `configs/data.json`)
- strata are the toxicity label crossed with whether any gender, race, or religion identity is mentioned at `identity_threshold`
- `max_samples` set to a number draws a stratified subset first; `null` uses the full table
- row ids are cached in `outputs/splits/` and reused, so a later eval cannot drift onto different test rows

Contrastive pools and the toxicity direction are built from the train split. The subgroup centroids are too. Validation chooses the checkpoint. Test comments are not in any of those.

`no_identity` in the metrics is a comment that mentions none of gender, race, or religion. `FPR_gap` / `TPR_gap` are the RMS, inside the chosen family only, of each group's rate minus the pooled rate of the other groups in that family. A group counts toward a rate only with at least `fairness_min_count` rows behind that rate, non-toxic rows for FPR and toxic rows for TPR. Every group is still listed under `subgroup` in the eval json. Sexual-orientation columns are listed in `data/identities.py` and are not a training group.

## Layout

```
configs/       data.json, baseline.json, cl.json, ours.json
data/          csv loading, the shared split, dataset classes
train/         classifier, CE baseline, contrastive, subgroup distance
eval/          test-set prediction, pretrained geometry, gaps, TAS / PDM
tools/         plots and seed / device helpers
run_scripts/   local entrypoints, one stage each
env.sh         output directory and the project interpreter
```

Checkpoints, eval json, and figures go to `outputs/` inside the checkout. `NLP_OUTPUT_ROOT` overrides that directory. Split caches stay under `outputs/splits/`. Training reads the csv once into memory, then tokenizes those strings. It does not reopen the file on each batch. Wandb is offline unless `WANDB_MODE` is changed, and its files stay under `outputs/wandb`. The project name is `toxicity-bias` unless `WANDB_PROJECT` is set. No wandb account is named in the repo. Each optimizer step logs `loss`, `grad_norm`, and `lr`. Each epoch logs `valid_loss` and `valid_acc`. The subgroup-distance runs also log `valid_spread` and `valid_FPR_gap`. Run names are `baseline`, `cl-<family>`, and `ours-<family>`.

## Run

Download the Kaggle train file and put it at `datasets/jigsaw/train.csv.gz`. `csv_path` in `configs/data.json` is that path, relative to the checkout. Create the interpreter once:

```bash
bash run_scripts/run_setup.sh
```

`FAMILIES` is the setting at the top of `run_train_cl.sh` and `run_train_ours.sh`. `GROUP` is the setting at the top of `run_eval.sh`. Bash already uses `GROUPS` for the user's unix groups, so the identity families are not stored under that name.

```bash
bash run_scripts/run_analyze.sh
bash run_scripts/run_geometry.sh

bash run_scripts/run_train_baseline.sh
bash run_scripts/run_train_cl.sh
bash run_scripts/run_train_ours.sh

bash run_scripts/run_eval.sh
bash run_scripts/run_plot_families.sh
```

`run_analyze.sh` plots identity base rates and does not load a model. `run_geometry.sh` embeds a stratified sample of the train split with pretrained BERT, before any finetuning, and writes `geometry/tsne.png`, `geometry/pretrained_centroid_plane.png`, plus, per family, `geometry/<family>_tsne_groups.png` and `geometry/<family>_distance_nontoxic.png`.

`run_train_cl.sh` and `run_train_ours.sh` run one family after another on the current machine. The baseline is one process. Micro-batches are sized for an 8GB GPU. `grad_accum` keeps the effective batch at 64 for baseline (16×4), contrastive (4×16), and subgroup distance (16×4). Contrastive uses micro-batch 4 because each step holds the anchor and both paired comments. One epoch encodes each training comment once for the baseline, three times for contrastive, and about twice for subgroup distance because that run trains for two epochs. A full Jigsaw train split is on the order of a day per run on one GPU of that size. Set `max_samples` in `configs/data.json` when a shorter run is enough.

`run_eval.sh` reads `GROUP` and compares the three checkpoints for that family. It also writes TAS, both distance matrices, and a t-SNE. Run it once per family. `run_plot_families.sh` then reads `eval/<family>/<method>.json` for every family in `FAMILIES` and writes `eval/families.png`, the figure above. It does not load a model.

--- 

### References

- Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., & Krishnan, D. (2020). Supervised Contrastive Learning. *Advances in Neural Information Processing Systems (NeurIPS)*. https://arxiv.org/abs/2004.11362
- Chi, J., Shand, W., Yu, Y., Chang, K.-W., Zhao, H., & Tian, Y. (2022). Conditional Supervised Contrastive Learning for Fair Text Classification. *Findings of the Association for Computational Linguistics: EMNLP 2022*, 2736–2756. https://arxiv.org/abs/2205.11485
