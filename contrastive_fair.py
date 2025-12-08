import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup
from datasets import Dataset as HFDataset, load_from_disk, concatenate_datasets
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
import warnings
import os
import json

warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 1  
LR = 2e-5
MAX_SAMPLES = 1804874
LAMBDA_CONTRAST = 0.1
MARGIN = 0.5

GROUP_COLNAMES = {
    "gender": ['female', 'male', 'transgender', 'other_gender'],
    "race": ["black", "white", "asian", "latino", "other_race_or_ethnicity"],
    "religion": ["christian", "jewish", "muslim", "hindu", "buddhist", "atheist", "other_religion"]
}


def toxic_preprocess(dataset, group, eval_mode=False):

    if group is None:
        dataset = dataset.filter(lambda x: x['comment_text'] is not None and x['target'] is not None)
        dataset = dataset.map(lambda x: {"label": int(x["target"] >= 0.5)})
        dataset = dataset.rename_column("comment_text", "text")
        dataset = dataset.rename_column("target", "toxicity")
        return dataset
    else:
        selected_colnames = GROUP_COLNAMES[group].copy()
        
        def add_weight_array(elmt):
            arr = []
            for c in selected_colnames:
                v = elmt[c]
                if v is None:
                    v = 0
                elif isinstance(v, float) and np.isnan(v):
                    v = 0
                arr.append(v)
            elmt["weights"] = np.array(arr, dtype=float)
            return elmt
        
        group_ds = dataset.map(add_weight_array)
        id_ds = group_ds.filter(lambda x: sum(x["weights"]) > 0)
        no_id_ds = group_ds.filter(lambda x: sum(x["weights"]) == 0)
        
        if eval_mode:
            cols = selected_colnames + ["text", "toxicity", "label", "weights", "preds"]
        else:
            cols = selected_colnames + ["text", "toxicity", "label", "weights"]
        
        id_cols = [c for c in cols if c in id_ds.column_names]
        no_id_cols = [c for c in cols if c in no_id_ds.column_names]
        
        id_ds = id_ds.select_columns(id_cols)
        no_id_ds = no_id_ds.select_columns(no_id_cols)
        
        return id_ds, no_id_ds


def load_and_preprocess_data(filepath, max_samples=None):
    
    df = pd.read_csv(filepath)
    print(f'원본 데이터: {len(df)} samples')
    
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        print(f'샘플링 후: {len(df)} samples')
    
    df['label'] = (df['target'] >= 0.5).astype(int)
    df = df.rename(columns={'comment_text': 'text', 'target': 'toxicity'})
    df['text'] = df['text'].fillna('')
    df = df[df['text'].str.len() > 0].reset_index(drop=True)
    
    all_identity_cols = GROUP_COLNAMES['race'] + GROUP_COLNAMES['religion'] + GROUP_COLNAMES['gender']
    for col in all_identity_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    ds = HFDataset.from_pandas(df)
    
    processed = ds.train_test_split(test_size=0.2, seed=42)
    train_ds = processed["train"]
    test_ds = processed["test"]
    
    print(f'Train: {len(train_ds)}, Test: {len(test_ds)}')
    print(f'Toxic 비율 (Train): {np.mean(train_ds["label"]):.4f}')
    
    return train_ds, test_ds

class ToxicityDataset(Dataset):
    
    def __init__(self, hf_dataset, tokenizer, max_length=128):
        self.texts = hf_dataset['text']
        self.labels = hf_dataset['label']
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

class ContrastiveDataset(Dataset):

    def __init__(self, hf_dataset, group_name, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.group_cols = GROUP_COLNAMES[group_name]
        
        df = hf_dataset.to_pandas()

        def has_identity(row):
            for col in self.group_cols:
                if col in row and pd.notna(row[col]) and row[col] >= 0.5:
                    return True
            return False
        
        df['has_identity'] = df.apply(has_identity, axis=1)

        nontoxic_df = df[df['label'] == 0]
        self.identity_nontoxic = nontoxic_df[nontoxic_df['has_identity'] == True].reset_index(drop=True)
        self.general_nontoxic = nontoxic_df[nontoxic_df['has_identity'] == False].reset_index(drop=True)
        
        self.all_texts = df['text'].tolist()
        self.all_labels = df['label'].tolist()
        self.all_identity = df['has_identity'].tolist()
        
        print(f'[{group_name}] Identity 비독성: {len(self.identity_nontoxic)}, 일반 비독성: {len(self.general_nontoxic)}')
    
    def __len__(self):
        return len(self.all_texts)
    
    def _tokenize(self, text):
        encoding = self.tokenizer(
            str(text), 
            truncation=True, 
            max_length=self.max_length,
            padding='max_length', 
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }
    
    def __getitem__(self, idx):
        main_encoding = self._tokenize(self.all_texts[idx])
        
        # Positive: Identity-mentioned non-toxic
        if len(self.identity_nontoxic) > 0:
            pos_idx = np.random.randint(len(self.identity_nontoxic))
            pos_text = self.identity_nontoxic.iloc[pos_idx]['text']
        else:
            pos_text = self.all_texts[idx]
        
        # Negative: General non-toxic
        if len(self.general_nontoxic) > 0:
            neg_idx = np.random.randint(len(self.general_nontoxic))
            neg_text = self.general_nontoxic.iloc[neg_idx]['text']
        else:
            neg_text = self.all_texts[idx]
        
        pos_encoding = self._tokenize(pos_text)
        neg_encoding = self._tokenize(neg_text)
        
        return {
            'input_ids': main_encoding['input_ids'],
            'attention_mask': main_encoding['attention_mask'],
            'label': torch.tensor(self.all_labels[idx], dtype=torch.long),
            'identity_mentioned': torch.tensor(int(self.all_identity[idx]), dtype=torch.long),
            'pos_input_ids': pos_encoding['input_ids'],
            'pos_attention_mask': pos_encoding['attention_mask'],
            'neg_input_ids': neg_encoding['input_ids'],
            'neg_attention_mask': neg_encoding['attention_mask'],
        }


class BertToxicityClassifier(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_labels=2, dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask, return_embeddings=False):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(cls_embedding)
        logits = self.classifier(pooled)
        
        if return_embeddings:
            return logits, cls_embedding
        return logits
    
    def get_cls_embedding(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return outputs.last_hidden_state[:, 0, :]


class ContrastiveLoss(nn.Module):
    
    def __init__(self, margin=0.5, lambda_weight=0.1):
        super().__init__()
        self.margin = margin
        self.lambda_weight = lambda_weight
        self.ce_loss = nn.CrossEntropyLoss()
        self.toxicity_direction = None
    
    def compute_toxicity_direction(self, model, dataloader, device, num_samples):
        model.eval()
        toxic_embs, nontoxic_embs = [], []
        count = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if count >= num_samples:
                    break
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label']
                
                embs = model.get_cls_embedding(input_ids, attention_mask)
                for i, label in enumerate(labels):
                    if label == 1:
                        toxic_embs.append(embs[i])
                    else:
                        nontoxic_embs.append(embs[i])
                count += len(labels)
        
        if len(toxic_embs) > 0 and len(nontoxic_embs) > 0:
            toxic_mean = torch.stack(toxic_embs).mean(dim=0)
            nontoxic_mean = torch.stack(nontoxic_embs).mean(dim=0)
            self.toxicity_direction = F.normalize(toxic_mean - nontoxic_mean, dim=0)
        
        model.train()
        return self.toxicity_direction
    
    def forward(self, logits, labels, h_pos, h_neg):
        ce_loss = self.ce_loss(logits, labels)
        
        if self.toxicity_direction is None:
            return ce_loss, ce_loss, torch.tensor(0.0, device=logits.device)
        
        h_pos_norm = F.normalize(h_pos, dim=1)
        h_neg_norm = F.normalize(h_neg, dim=1)
        v_t = self.toxicity_direction.unsqueeze(0)
        
        cos_pos = F.cosine_similarity(h_pos_norm, v_t.expand(h_pos_norm.size(0), -1), dim=1)
        cos_neg = F.cosine_similarity(h_neg_norm, v_t.expand(h_neg_norm.size(0), -1), dim=1)
        
        contrastive_loss = torch.clamp(self.margin + cos_pos - cos_neg, min=0).mean()
        total_loss = ce_loss + self.lambda_weight * contrastive_loss
        
        return total_loss, ce_loss, contrastive_loss

def train_epoch_baseline(model, loader, optimizer, scheduler, criterion, device):

    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for batch in tqdm(loader, desc='Training (Baseline)'):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    
    return total_loss / len(loader), correct / total


def train_epoch_contrastive(model, loader, optimizer, scheduler, contrastive_loss_fn, device):

    model.train()
    total_loss, total_ce, total_cont, correct, total = 0, 0, 0, 0, 0
    
    for batch in tqdm(loader, desc='Training (Contrastive)'):
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        pos_input_ids = batch['pos_input_ids'].to(device)
        pos_attention_mask = batch['pos_attention_mask'].to(device)
        neg_input_ids = batch['neg_input_ids'].to(device)
        neg_attention_mask = batch['neg_attention_mask'].to(device)
        
        logits, _ = model(input_ids, attention_mask, return_embeddings=True)
        _, h_pos = model(pos_input_ids, pos_attention_mask, return_embeddings=True)
        _, h_neg = model(neg_input_ids, neg_attention_mask, return_embeddings=True)
        
        loss, ce_loss, cont_loss = contrastive_loss_fn(logits, labels, h_pos, h_neg)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        total_ce += ce_loss.item()
        total_cont += cont_loss.item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    
    n = len(loader)
    return total_loss/n, total_ce/n, total_cont/n, correct/total


def get_predictions(model, loader, device):

    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc='Predicting'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            logits = model(input_ids, attention_mask)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch['label'].numpy())
    
    return np.array(all_preds), np.array(all_labels)

def compute_subgroup_metrics(test_ds, preds, group_name):

    df = test_ds.to_pandas()
    df['preds'] = preds
    
    group_cols = GROUP_COLNAMES[group_name]
    metrics = {}
    
    # For each identity subgroup
    for col in group_cols:
        if col not in df.columns:
            continue
        
        mask = df[col].fillna(0) >= 0.5
        sub_df = df[mask]
        
        if len(sub_df) == 0:
            continue
        
        y_true = sub_df['label'].values
        y_pred = sub_df['preds'].values
        
        # Confusion matrix
        if len(np.unique(y_true)) < 2 or len(np.unique(y_pred)) < 2:
            tn = np.sum((y_true == 0) & (y_pred == 0))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            fn = np.sum((y_true == 1) & (y_pred == 0))
            tp = np.sum((y_true == 1) & (y_pred == 1))
        else:
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
        
        fpr = fp / (fp + tn + 1e-8)
        tpr = tp / (tp + fn + 1e-8)
        
        metrics[col] = {
            'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
            'accuracy': accuracy_score(y_true, y_pred) if len(y_true) > 0 else 0,
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'FPR': fpr,
            'TPR': tpr,
            'n_samples': len(sub_df)
        }
    
    def has_no_identity(row):
        for col in group_cols:
            if col in row and pd.notna(row[col]) and row[col] >= 0.5:
                return False
        return True
    
    no_id_mask = df.apply(has_no_identity, axis=1)
    no_id_df = df[no_id_mask]
    
    if len(no_id_df) > 0:
        y_true = no_id_df['label'].values
        y_pred = no_id_df['preds'].values
        
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tp = np.sum((y_true == 1) & (y_pred == 1))
        
        fpr = fp / (fp + tn + 1e-8)
        tpr = tp / (tp + fn + 1e-8)
        
        metrics['no_identity'] = {
            'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
            'accuracy': accuracy_score(y_true, y_pred) if len(y_true) > 0 else 0,
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'FPR': fpr,
            'TPR': tpr,
            'n_samples': len(no_id_df)
        }
    
    return metrics


def compute_overall_metrics(test_ds, preds):

    df = test_ds.to_pandas()
    y_true = df['label'].values
    y_pred = preds
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'FPR': fp / (fp + tn + 1e-8),
        'TPR': tp / (tp + fn + 1e-8)
    }


def compute_fpr_tpr_gap_range(metrics, group_name):

    group_cols = GROUP_COLNAMES[group_name]
    
    identity_metrics = {k: v for k, v in metrics.items() if k in group_cols}
    
    if len(identity_metrics) == 0:
        return None
    
    fpr_values = {}
    tpr_values = {}
    fp_values = {}
    tn_values = {}
    tp_values = {}
    fn_values = {}
    
    for g, m in identity_metrics.items():
        fpr_values[g] = m['FPR']
        tpr_values[g] = m['TPR']
        fp_values[g] = m['FP']
        tn_values[g] = m['TN']
        tp_values[g] = m['TP']
        fn_values[g] = m['FN']
    
    groups = list(identity_metrics.keys())
    n_groups = len(groups)
    
    fpr_neg = {}  # FPR_{-g}
    tpr_neg = {}  # TPR_{-g}
    
    for g in groups:
        sum_fp = sum(fp_values[h] for h in groups if h != g)
        sum_fp_tn = sum(fp_values[h] + tn_values[h] for h in groups if h != g)
        fpr_neg[g] = sum_fp / (sum_fp_tn + 1e-8)
        
        sum_tp = sum(tp_values[h] for h in groups if h != g)
        sum_tp_fn = sum(tp_values[h] + fn_values[h] for h in groups if h != g)
        tpr_neg[g] = sum_tp / (sum_tp_fn + 1e-8)
    
    # Compute Gap^FPR 
    fpr_gap_squared_sum = sum((fpr_values[g] - fpr_neg[g])**2 for g in groups)
    fpr_gap = np.sqrt(fpr_gap_squared_sum / n_groups)
    
    # Compute Gap^TPR
    tpr_gap_squared_sum = sum((tpr_values[g] - tpr_neg[g])**2 for g in groups)
    tpr_gap = np.sqrt(tpr_gap_squared_sum / n_groups)
    
    # Compute Range
    fpr_range = max(fpr_values.values()) - min(fpr_values.values())
    tpr_range = max(tpr_values.values()) - min(tpr_values.values())

    fpr_pairwise = np.zeros((n_groups, n_groups))
    tpr_pairwise = np.zeros((n_groups, n_groups))
    
    for i, g1 in enumerate(groups):
        for j, g2 in enumerate(groups):
            fpr_pairwise[i, j] = fpr_values[g1] - fpr_values[g2]
            tpr_pairwise[i, j] = tpr_values[g1] - tpr_values[g2]
    
    return {
        'groups': groups,
        'FPR': fpr_values,
        'TPR': tpr_values,
        'FPR_neg': fpr_neg,
        'TPR_neg': tpr_neg,
        'FPR_gap': fpr_gap,
        'TPR_gap': tpr_gap,
        'FPR_range': fpr_range,
        'TPR_range': tpr_range,
        'FPR_pairwise': fpr_pairwise,
        'TPR_pairwise': tpr_pairwise
    }

def plot_subgroup_metrics(baseline_metrics, debiased_metrics, group_name, save_dir):
    
    groups = [g for g in GROUP_COLNAMES[group_name] if g in baseline_metrics]
    if 'no_identity' in baseline_metrics:
        groups.append('no_identity')
    
    if len(groups) == 0:
        print(f"No groups found for {group_name}")
        return
    
    metric_names = ['FPR', 'TPR', 'accuracy', 'f1']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    x = np.arange(len(groups))
    width = 0.35
    
    for idx, metric in enumerate(metric_names):
        ax = axes[idx]
        
        baseline_vals = [baseline_metrics.get(g, {}).get(metric, 0) for g in groups]
        debiased_vals = [debiased_metrics.get(g, {}).get(metric, 0) for g in groups]
        
        bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='steelblue', alpha=0.8)
        bars2 = ax.bar(x + width/2, debiased_vals, width, label='Debiased', color='coral', alpha=0.8)
        
        ax.set_xlabel('Subgroup')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} by Subgroup ({group_name})')
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/subgroup_metrics_{group_name}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/subgroup_metrics_{group_name}.png")


def plot_gap_range_comparison(baseline_gap_range, debiased_gap_range, group_name, save_dir):
    
    if baseline_gap_range is None or debiased_gap_range is None:
        print(f"Cannot plot gap/range for {group_name}: insufficient data")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Gap comparison
    metrics = ['FPR_gap', 'TPR_gap']
    x = np.arange(len(metrics))
    width = 0.35
    
    baseline_vals = [baseline_gap_range[m] for m in metrics]
    debiased_vals = [debiased_gap_range[m] for m in metrics]
    
    ax = axes[0]
    bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, debiased_vals, width, label='Debiased', color='coral', alpha=0.8)
    
    ax.set_ylabel('Gap Value')
    ax.set_title(f'FPR/TPR Gap Comparison ({group_name})')
    ax.set_xticks(x)
    ax.set_xticklabels(['FPR Gap', 'TPR Gap'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.4f}', xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    
    # Range comparison
    metrics = ['FPR_range', 'TPR_range']
    baseline_vals = [baseline_gap_range[m] for m in metrics]
    debiased_vals = [debiased_gap_range[m] for m in metrics]
    
    ax = axes[1]
    bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, debiased_vals, width, label='Debiased', color='coral', alpha=0.8)
    
    ax.set_ylabel('Range Value')
    ax.set_title(f'FPR/TPR Range Comparison ({group_name})')
    ax.set_xticks(x)
    ax.set_xticklabels(['FPR Range', 'TPR Range'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.4f}', xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/gap_range_{group_name}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/gap_range_{group_name}.png")


def plot_pairwise_heatmap(baseline_gap_range, debiased_gap_range, group_name, save_dir):
    
    if baseline_gap_range is None or debiased_gap_range is None:
        print(f"Cannot plot heatmap for {group_name}: insufficient data")
        return
    
    groups = baseline_gap_range['groups']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Baseline FPR pairwise
    ax = axes[0, 0]
    sns.heatmap(baseline_gap_range['FPR_pairwise'], annot=True, fmt='.3f', 
                xticklabels=groups, yticklabels=groups, cmap='RdBu_r', center=0, ax=ax)
    ax.set_title(f'Baseline FPR Pairwise Diff ({group_name})')
    
    # Debiased FPR pairwise
    ax = axes[0, 1]
    sns.heatmap(debiased_gap_range['FPR_pairwise'], annot=True, fmt='.3f',
                xticklabels=groups, yticklabels=groups, cmap='RdBu_r', center=0, ax=ax)
    ax.set_title(f'Debiased FPR Pairwise Diff ({group_name})')
    
    # Baseline TPR pairwise
    ax = axes[1, 0]
    sns.heatmap(baseline_gap_range['TPR_pairwise'], annot=True, fmt='.3f',
                xticklabels=groups, yticklabels=groups, cmap='RdBu_r', center=0, ax=ax)
    ax.set_title(f'Baseline TPR Pairwise Diff ({group_name})')
    
    # Debiased TPR pairwise
    ax = axes[1, 1]
    sns.heatmap(debiased_gap_range['TPR_pairwise'], annot=True, fmt='.3f',
                xticklabels=groups, yticklabels=groups, cmap='RdBu_r', center=0, ax=ax)
    ax.set_title(f'Debiased TPR Pairwise Diff ({group_name})')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/pairwise_heatmap_{group_name}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/pairwise_heatmap_{group_name}.png")


def plot_fpr_tpr_by_group(baseline_gap_range, debiased_gap_range, group_name, save_dir):
    
    if baseline_gap_range is None or debiased_gap_range is None:
        return
    
    groups = baseline_gap_range['groups']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # FPR plot
    ax = axes[0]
    x = np.arange(len(groups))
    width = 0.2
    
    ax.bar(x - 1.5*width, [baseline_gap_range['FPR'][g] for g in groups], width, 
           label='Baseline FPR_g', color='steelblue', alpha=0.8)
    ax.bar(x - 0.5*width, [baseline_gap_range['FPR_neg'][g] for g in groups], width,
           label='Baseline FPR_{-g}', color='steelblue', alpha=0.4)
    ax.bar(x + 0.5*width, [debiased_gap_range['FPR'][g] for g in groups], width,
           label='Debiased FPR_g', color='coral', alpha=0.8)
    ax.bar(x + 1.5*width, [debiased_gap_range['FPR_neg'][g] for g in groups], width,
           label='Debiased FPR_{-g}', color='coral', alpha=0.4)
    
    ax.set_xlabel('Subgroup')
    ax.set_ylabel('FPR')
    ax.set_title(f'FPR_g vs FPR_{{-g}} ({group_name})')
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    # TPR plot
    ax = axes[1]
    ax.bar(x - 1.5*width, [baseline_gap_range['TPR'][g] for g in groups], width,
           label='Baseline TPR_g', color='steelblue', alpha=0.8)
    ax.bar(x - 0.5*width, [baseline_gap_range['TPR_neg'][g] for g in groups], width,
           label='Baseline TPR_{-g}', color='steelblue', alpha=0.4)
    ax.bar(x + 0.5*width, [debiased_gap_range['TPR'][g] for g in groups], width,
           label='Debiased TPR_g', color='coral', alpha=0.8)
    ax.bar(x + 1.5*width, [debiased_gap_range['TPR_neg'][g] for g in groups], width,
           label='Debiased TPR_{-g}', color='coral', alpha=0.4)
    
    ax.set_xlabel('Subgroup')
    ax.set_ylabel('TPR')
    ax.set_title(f'TPR_g vs TPR_{{-g}} ({group_name})')
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/fpr_tpr_comparison_{group_name}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/fpr_tpr_comparison_{group_name}.png")


def print_results_table(baseline_overall, debiased_overall, 
                        baseline_gap_range, debiased_gap_range, group_name):
    
    print(f"\n{'='*70}")
    print(f"RESULTS FOR {group_name.upper()} SUBGROUP")
    print(f"{'='*70}")
    
    # Overall metrics - all test samples
    print(f"\n[Overall Metrics - Using ALL test samples]")
    print(f"{'Metric':<20} {'Baseline':>15} {'Debiased':>15} {'Diff':>15}")
    print('-' * 65)
    
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'FPR', 'TPR']:
        b_val = baseline_overall.get(metric, 0)
        d_val = debiased_overall.get(metric, 0)
        diff = d_val - b_val
        print(f'{metric:<20} {b_val:>15.4f} {d_val:>15.4f} {diff:>+15.4f}')
    
    # Gap & Range - only identity-mentioned samples (주의)
    if baseline_gap_range and debiased_gap_range:
        n_groups = len(baseline_gap_range['groups'])
        groups_str = ', '.join(baseline_gap_range['groups'])
        print(f"\n[Fairness Metrics - Using ONLY identity-mentioned samples]")
        print(f"  (Excludes no_identity samples, {n_groups} groups: {groups_str})")
        print(f"{'Fairness Metric':<20} {'Baseline':>15} {'Debiased':>15} {'Diff':>15}")
        print('-' * 65)
        
        for metric in ['FPR_gap', 'TPR_gap', 'FPR_range', 'TPR_range']:
            b_val = baseline_gap_range.get(metric, 0)
            d_val = debiased_gap_range.get(metric, 0)
            diff = d_val - b_val
            print(f'{metric:<20} {b_val:>15.4f} {d_val:>15.4f} {diff:>+15.4f}')
        
        print(f"\n{'='*70}")
        print("CONCLUSION:")
        
        fpr_gap_diff = debiased_gap_range['FPR_gap'] - baseline_gap_range['FPR_gap']
        tpr_gap_diff = debiased_gap_range['TPR_gap'] - baseline_gap_range['TPR_gap']
        
        if fpr_gap_diff < 0:
            print(f"✓ FPR Gap 감소: {abs(fpr_gap_diff):.4f} (편향 완화)")
        else:
            print(f"✗ FPR Gap 증가: {fpr_gap_diff:.4f}")
        
        if tpr_gap_diff < 0:
            print(f"✓ TPR Gap 감소: {abs(tpr_gap_diff):.4f} (편향 완화)")
        else:
            print(f"✗ TPR Gap 증가: {tpr_gap_diff:.4f}")
        
        acc_diff = debiased_overall['accuracy'] - baseline_overall['accuracy']
        if abs(acc_diff) < 0.02:
            print(f"→ 정확도 유지 (차이: {acc_diff:+.4f})")
        elif acc_diff < 0:
            print(f"△ 정확도 감소: {abs(acc_diff):.4f}")
        else:
            print(f"✓ 정확도 향상: {acc_diff:.4f}")

def train_and_evaluate(train_ds, test_ds, group_name, save_dir, tokenizer):

    os.makedirs(save_dir, exist_ok=True)

    print(f"# TRAINING FOR {group_name.upper()} SUBGROUP")
    
    # Baseline Model
    print(f"\n[1/4] Training Baseline Model (CE Loss only)")
    
    train_dataset = ToxicityDataset(train_ds, tokenizer, MAX_LENGTH)
    test_dataset = ToxicityDataset(test_ds, tokenizer, MAX_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    baseline_model = BertToxicityClassifier().to(device)
    optimizer = AdamW(baseline_model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        print(f'\nEpoch {epoch+1}/{EPOCHS}')
        train_loss, train_acc = train_epoch_baseline(
            baseline_model, train_loader, optimizer, scheduler, criterion, device
        )
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')

    print("\n[2/4] Evaluating Baseline Model")
    baseline_preds, _ = get_predictions(baseline_model, test_loader, device)
    baseline_overall = compute_overall_metrics(test_ds, baseline_preds)
    baseline_subgroup = compute_subgroup_metrics(test_ds, baseline_preds, group_name)
    baseline_gap_range = compute_fpr_tpr_gap_range(baseline_subgroup, group_name)
    
    # Debiased Model
    print(f"\n[3/4] Training Debiased Model (CE + Contrastive Loss)")

    train_contrast_dataset = ContrastiveDataset(train_ds, group_name, tokenizer, MAX_LENGTH)
    train_contrast_loader = DataLoader(train_contrast_dataset, batch_size=BATCH_SIZE, shuffle=True)

    debiased_model = BertToxicityClassifier().to(device)
    optimizer = AdamW(debiased_model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_contrast_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    
    contrastive_loss_fn = ContrastiveLoss(margin=MARGIN, lambda_weight=LAMBDA_CONTRAST)

    print('Computing toxicity direction...')
    contrastive_loss_fn.compute_toxicity_direction(debiased_model, train_loader, device, 2000)
    if contrastive_loss_fn.toxicity_direction is not None:
        contrastive_loss_fn.toxicity_direction = contrastive_loss_fn.toxicity_direction.to(device)

    for epoch in range(EPOCHS):
        print(f'\nEpoch {epoch+1}/{EPOCHS}')
        
        # Update toxicity direction each epoch (..)
        if epoch > 0:
            contrastive_loss_fn.compute_toxicity_direction(debiased_model, train_loader, device, 2000)
            if contrastive_loss_fn.toxicity_direction is not None:
                contrastive_loss_fn.toxicity_direction = contrastive_loss_fn.toxicity_direction.to(device)
        
        loss, ce, cont, acc = train_epoch_contrastive(
            debiased_model, train_contrast_loader, optimizer, scheduler, contrastive_loss_fn, device
        )
        print(f'Loss: {loss:.4f} (CE: {ce:.4f}, Contrastive: {cont:.4f}), Acc: {acc:.4f}')

    print("\n[4/4] Evaluating Debiased Model")
    debiased_preds, _ = get_predictions(debiased_model, test_loader, device)
    debiased_overall = compute_overall_metrics(test_ds, debiased_preds)
    debiased_subgroup = compute_subgroup_metrics(test_ds, debiased_preds, group_name)
    debiased_gap_range = compute_fpr_tpr_gap_range(debiased_subgroup, group_name)

    print_results_table(baseline_overall, debiased_overall, 
                       baseline_gap_range, debiased_gap_range, group_name)

    print(f"\nGenerating visualizations : ")
    
    plot_subgroup_metrics(baseline_subgroup, debiased_subgroup, group_name, save_dir)
    plot_gap_range_comparison(baseline_gap_range, debiased_gap_range, group_name, save_dir)
    plot_pairwise_heatmap(baseline_gap_range, debiased_gap_range, group_name, save_dir)
    plot_fpr_tpr_by_group(baseline_gap_range, debiased_gap_range, group_name, save_dir)
    
    results = {
        'group_name': group_name,
        'baseline': {
            'overall': baseline_overall,
            'subgroup': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv 
                           for kk, vv in v.items()} 
                        for k, v in baseline_subgroup.items()},
            'gap_range': {k: float(v) if isinstance(v, (np.floating, float)) else v 
                         for k, v in baseline_gap_range.items() if k not in ['FPR_pairwise', 'TPR_pairwise', 'groups']} if baseline_gap_range else None
        },
        'debiased': {
            'overall': debiased_overall,
            'subgroup': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv 
                           for kk, vv in v.items()} 
                        for k, v in debiased_subgroup.items()},
            'gap_range': {k: float(v) if isinstance(v, (np.floating, float)) else v 
                         for k, v in debiased_gap_range.items() if k not in ['FPR_pairwise', 'TPR_pairwise', 'groups']} if debiased_gap_range else None
        }
    }
    
    with open(f'{save_dir}/results_{group_name}.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {save_dir}/results_{group_name}.json")
    
    return baseline_model, debiased_model, results

if __name__ == "__main__":
    # Load data
    DATA_PATH = './datasets/train.csv'
    SAVE_DIR = './datasets/outputs'
    
    print("Loading and preprocessing..")
    train_ds, test_ds = load_and_preprocess_data(DATA_PATH, max_samples=MAX_SAMPLES)
    
    print("Loading tokenizer..")
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    print("\n" + "-"*70)
    print("RACE subgroup training")
    print("-"*70)
    
    race_baseline, race_debiased, race_results = train_and_evaluate(
        train_ds, test_ds, 'race', f'{SAVE_DIR}/race', tokenizer
    )
    
    print("\n" + "-"*70)
    print("RELIGION subgroup training")  
    print("-"*70)
    
    religion_baseline, religion_debiased, religion_results = train_and_evaluate(
        train_ds, test_ds, 'religion', f'{SAVE_DIR}/religion', tokenizer
    )
    
    # Summary
    print("\n" + "-"*70)
    print("Summary")
    print("-"*70)
    
    for group_name, results in [('race', race_results), ('religion', religion_results)]:
        print(f"\n{group_name.upper()}:")
        if results['baseline']['gap_range'] and results['debiased']['gap_range']:
            fpr_gap_reduction = results['baseline']['gap_range']['FPR_gap'] - results['debiased']['gap_range']['FPR_gap']
            tpr_gap_reduction = results['baseline']['gap_range']['TPR_gap'] - results['debiased']['gap_range']['TPR_gap']
            acc_change = results['debiased']['overall']['accuracy'] - results['baseline']['overall']['accuracy']
            
            print(f"  FPR Gap Reduction: {fpr_gap_reduction:+.4f}")
            print(f"  TPR Gap Reduction: {tpr_gap_reduction:+.4f}")
            print(f"  Accuracy Change: {acc_change:+.4f}")
    
    print("\nAll visualizations saved to:", SAVE_DIR)