# Unintended Bias in Toxicity Classification 
### : analyzing and mitigating representational bias in toxicity models

SNU 2025 Fall / Introduction to NLP / Project codes

---

We aim to reduce unintended bias, especially focusing on deviation in FPR within certain identities mentioned in the texts, while preserving the classification accuracy. Our method focuses on diminishing identity representation in the embedding space with a simple regularization on the standard CE loss. 

Compared to the well-known contrastive learning method, this method does not require any pair dataset construction(which is apparently burdensome), and solely focues on the distance between mean embedding vectors of each subgroups. 

---

### Dataset

Unintended Bias in Toxicity Classification dataset provided by JIGSAW: https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/overview
```
# === Preprocess the original dataset & save ! ===

df = pd.read_csv(r"datasets/JIGSAW/train.csv")
ds = Dataset.from_pandas(df)
ds = toxic_preprocess(ds, None)
ds.save_to_disk("preprocessed_all")
```

### Evaluation metric 

We use a new metric to evaluate representation fairness in this dataset. \
Note that this dataset provides weights for each identity, indicating how strong the text is targeting certain identity groups. 

$$v_t = \mu_{toxic} - \mu_{non-toxic}$$
$$TAS_g = \cos (c_g, v_t)$$
$$PDM = ( ||c_i - c_j||_2)_{G \times G}$$

## Train  

- Loss : $L_{ce} + \frac{\lambda}{2} ||PDM||_F^2$


```
  # df = pd.read_csv(r"datasets/JIGSAW/train.csv")
  # print(df.head())
  
  df = load_from_disk("datasets/preprocessed_all")
  relig_ds = toxic_preprocess(df, "religion", False)
  # torch.sum(race_ds["weights"])
  trainer = FairToxic("bert-base-uncased", relig_ds)
  trainer.train(relig_ds, "fair_path/relig_001")
```

Here's the pipeline of overall evaluation. \
(check the fair.tools.py for details) 

### **1. Baseline: BERT - evaluation**

```
# === Split train/test dataset in baseline classifier === 

ds = load_from_disk("datasets/preprocessed_all")

processed = ds.train_test_split(test_size=0.2, seed=42)
train_ds = processed["train"]
test_ds = processed["test"]  # eval set
```


```

# === Infer predictions and add "preds" column === 

model_ckpt = "eunie922/bert-toxic-jigsaw"  # baseline classifier
# test_result = get_pred(test_ds, model_ckpt)
# test_result.save_to_disk("baseline_eval")  # save 


# === print eval metrics for each group  === 

test_result = load_from_disk("datasets/baseline_eval")  # load inferred baseline dataset
print("\n\n 1. GENDER \n\n")
gender_baseline, gender_dict = subgroup_eval(test_result, "gender", True, True)
get_gap(gender_dict)   # get FPR, TPR gaps 
print("\n\n 2. RELIGION \n\n")relig_baseline, relig_dict = subgroup_eval(test_result, "religion", True, True)
get_gap(relig_dict)
print("\n\n 3. RACE \n\n")
race_baseline, race_dict = subgroup_eval(test_result, "race", True, True)
get_gap(race_dict)
```

For embedding analysis, use ```id_emb_dist``` function. 

```
relig_dist = id_emb_dist(relig_baseline, "religion", model_ckpt, True)
print(relig_dist)
```



### **2. FAIR Train evaluation**

```
# df = load_from_disk("datasets/preprocessed_all")
relig_ds, no_id_ds = toxic_preprocess(df, "religion", False)
eval_ds = relig_ds.train_test_split(test_size=0.2, seed=2025)
eval_ds = concatenate_datasets([eval_ds["test"], no_id_ds])

model_ckpt = "fair_path/relig_001/best"
eval_pred = get_pred(eval_ds, model_ckpt, False)
relig_res, relig_metric = subgroup_eval(eval_pred, "religion", True, True)
```


--- 

## Appendix

We've first tried to use contrastive learning based on our observations using TAS(Toxicity Alignment Score). The code for this experiment is provided in ```contrastive_fair.py```. \
The script expects this path by default:
```
DATA_PATH = './datasets/train.csv'
SAVE_DIR = './datasets/outputs'
```

```
python contrastive_fair.py
```

**This will**

- Train a baseline BERT toxicity classifier (CE loss)
- Train a debiased model (CE + contrastive loss)
- Evaluate both on:
overall metrics (accuracy, precision, recall, F1, FPR, TPR)
subgroup metrics for race and religion
- Save:
    
    JSON results to `./datasets/outputs/{race,religion}/results_{group}.json`
    Plots (subgroup metrics, gap / range, pairwise heatmaps) to `./datasets/outputs/{race,religion}/*.png`
