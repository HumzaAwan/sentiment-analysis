import os
import time
import random
import shutil
import yaml
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from typing import List, Optional


ENCODER_NAMES = ('roberta', 'distilbert', 'bert', 'albert', 'electra', 'deberta', 'xlm_roberta')


def augment_text(text: str, word_dropout_prob: float = 0.08) -> str:
    """Random word dropout — cheap augmentation without new rows."""
    if word_dropout_prob <= 0 or not isinstance(text, str):
        return text
    words = text.split()
    if len(words) <= 3:
        return text
    kept = [w for w in words if random.random() > word_dropout_prob]
    return ' '.join(kept) if kept else text


class SentimentDataset(Dataset):
    def __init__(
        self, texts: List[str], labels: List[int], tokenizer,
        max_length: int, augment: bool = False, word_dropout_prob: float = 0.08
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
        self.word_dropout_prob = word_dropout_prob

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        text = self.texts[idx]
        if self.augment:
            text = augment_text(text, self.word_dropout_prob)
        encoding = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }


class DLSentimentModel:
    def __init__(self, config_path: str = "configs/dl_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.device = self._resolve_device()
        if self.device.type == 'cuda':
            print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
        else:
            print("Using device: cpu")

        self.training_time = None
        self.fold_paths: List[str] = []
        model_cfg = self.config['model']
        self.label_map = {int(k): v for k, v in model_cfg['label_map'].items()}
        self.reverse_label_map = {v: k for k, v in self.label_map.items()}
        self.loss_fn = None

        self._load_pretrained_model()

    def _resolve_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')

    def _load_pretrained_model(self) -> None:
        model_cfg = self.config['model']
        pretrained = model_cfg['pretrained']
        print(f"Loading model: {pretrained}")

        self.tokenizer = AutoTokenizer.from_pretrained(pretrained)
        hf_config = AutoConfig.from_pretrained(pretrained)
        target_labels = model_cfg['num_labels']

        if 'hidden_dropout_prob' in model_cfg and hasattr(hf_config, 'hidden_dropout_prob'):
            hf_config.hidden_dropout_prob = model_cfg['hidden_dropout_prob']
        if 'attention_dropout_prob' in model_cfg:
            for attr in ('attention_dropout_prob', 'attention_probs_dropout_prob'):
                if hasattr(hf_config, attr):
                    setattr(hf_config, attr, model_cfg['attention_dropout_prob'])

        ignore_mismatched = False
        if hf_config.num_labels != target_labels:
            print(f"Adjusting num_labels {hf_config.num_labels} -> {target_labels}")
            hf_config.num_labels = target_labels
            ignore_mismatched = True

        self.model = AutoModelForSequenceClassification.from_pretrained(
            pretrained, config=hf_config, ignore_mismatched_sizes=ignore_mismatched,
        ).to(self.device)

        self.encoder_name = self._detect_encoder_name()
        print(f"Architecture backbone: {self.encoder_name}")

    def _detect_encoder_name(self) -> str:
        for name in ENCODER_NAMES:
            if hasattr(self.model, name):
                return name
        raise ValueError(f"Unsupported architecture: {type(self.model).__name__}")

    def _encoder_parameters(self):
        return list(getattr(self.model, self.encoder_name).parameters())

    def _head_parameters(self):
        encoder_ids = {id(p) for p in self._encoder_parameters()}
        return [p for p in self.model.parameters() if id(p) not in encoder_ids]

    def _map_labels(self, labels: pd.Series) -> List[int]:
        return [self.label_map[int(l)] for l in labels]

    def _build_loss_fn(self, train_labels: List[int]) -> nn.CrossEntropyLoss:
        cfg = self.config['training']
        return nn.CrossEntropyLoss(label_smoothing=cfg.get('label_smoothing', 0.0))

    def _set_encoder_trainable(self, trainable: bool, partial_layers: int = 0) -> None:
        cfg = self.config['training']
        partial_layers = partial_layers or cfg.get('partial_unfreeze_layers', 0)

        for param in self._encoder_parameters():
            param.requires_grad = False

        if not trainable:
            print(f"Encoder ({self.encoder_name}) frozen")
            return

        if partial_layers > 0 and hasattr(self.model, self.encoder_name):
            encoder = getattr(self.model, self.encoder_name)
            if hasattr(encoder, 'encoder') and hasattr(encoder.encoder, 'layer'):
                for layer in encoder.encoder.layer[-partial_layers:]:
                    for param in layer.parameters():
                        param.requires_grad = True
                print(f"Encoder: last {partial_layers} layers unfrozen")
                return

        for param in self._encoder_parameters():
            param.requires_grad = True
        print(f"Encoder ({self.encoder_name}) fully unfrozen")

    def _build_optimizer(self, cfg: dict) -> AdamW:
        encoder_lr = cfg.get('encoder_learning_rate', cfg['learning_rate'])
        head_params = [p for p in self._head_parameters() if p.requires_grad]
        encoder_params = [p for p in self._encoder_parameters() if p.requires_grad]
        groups = [{'params': head_params, 'lr': cfg['learning_rate']}]
        if encoder_params:
            groups.append({'params': encoder_params, 'lr': encoder_lr})
        return AdamW(groups, weight_decay=cfg['weight_decay'])

    def _build_scheduler(self, optimizer, cfg: dict, steps_per_epoch: int, num_epochs: int):
        total_steps = steps_per_epoch * num_epochs
        warmup_steps = cfg.get('warmup_steps', int(total_steps * cfg.get('warmup_ratio', 0.1)))
        if self.config.get('scheduler', {}).get('type') == 'cosine_with_warmup':
            return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        return get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    def _score_from_metrics(self, metric: str, acc: float, f1: float, loss: float) -> float:
        if metric == 'val_acc':
            return acc
        if metric == 'val_f1':
            return f1
        return -loss

    def _make_loaders(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        cfg = self.config['training']
        max_len = self.config['data']['max_length']
        use_aug = cfg.get('use_augmentation', False)
        wdrop = cfg.get('word_dropout_prob', 0.08)
        use_cuda = self.device.type == 'cuda'

        train_labels = self._map_labels(train_df['sentiment'])
        val_labels = self._map_labels(val_df['sentiment'])
        self.loss_fn = self._build_loss_fn(train_labels)

        train_loader = DataLoader(
            SentimentDataset(
                train_df['text'].tolist(), train_labels, self.tokenizer,
                max_len, augment=use_aug, word_dropout_prob=wdrop
            ),
            batch_size=cfg['batch_size'], shuffle=True, pin_memory=use_cuda
        )
        val_loader = DataLoader(
            SentimentDataset(val_df['text'].tolist(), val_labels, self.tokenizer, max_len),
            batch_size=cfg['batch_size'], pin_memory=use_cuda
        )
        return train_loader, val_loader

    def _train_epochs(self, train_loader, val_loader, cfg: dict, num_epochs: int,
                      freeze_epochs: int, save_path: str) -> dict:
        partial = cfg.get('partial_unfreeze_layers', 0)
        stop_metric = cfg.get('early_stopping_metric', 'val_loss')
        accum = cfg.get('accumulation_steps', 1)

        self._set_encoder_trainable(False)
        optimizer = self._build_optimizer(cfg)
        scheduler = self._build_scheduler(optimizer, cfg, len(train_loader), num_epochs)

        best_score = -float('inf')
        patience = 0
        history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

        for epoch in range(num_epochs):
            if epoch == freeze_epochs:
                self._set_encoder_trainable(True, partial_layers=partial)
                optimizer = self._build_optimizer(cfg)
                scheduler = self._build_scheduler(
                    optimizer, cfg, len(train_loader), num_epochs - epoch
                )

            self.model.train()
            total_loss = 0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(self.device)
                mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                loss = self.loss_fn(self.model(input_ids, attention_mask=mask).logits, labels) / accum
                total_loss += loss.item() * accum
                loss.backward()
                if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg['gradient_clip'])
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            avg_train = total_loss / len(train_loader)
            history['train_loss'].append(avg_train)

            self.model.eval()
            val_loss, preds, labels_all = 0, [], []
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(self.device)
                    mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    logits = self.model(input_ids, attention_mask=mask).logits
                    val_loss += self.loss_fn(logits, labels).item()
                    preds.extend(torch.argmax(logits, 1).cpu().tolist())
                    labels_all.extend(labels.cpu().tolist())

            avg_val = val_loss / len(val_loader)
            val_acc = float(np.mean(np.array(preds) == np.array(labels_all)))
            val_f1 = f1_score(labels_all, preds, labels=[0, 1, 2], average='macro')
            history['val_loss'].append(avg_val)
            history['val_acc'].append(val_acc)
            history['val_f1'].append(val_f1)

            print(f"Epoch {epoch+1}/{num_epochs} | Train: {avg_train:.4f} | "
                  f"Val Loss: {avg_val:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

            score = self._score_from_metrics(stop_metric, val_acc, val_f1, avg_val)
            if score > best_score:
                best_score = score
                patience = 0
                self._save_to(save_path)
            else:
                patience += 1
                if patience >= cfg['early_stopping_patience']:
                    print(f"Early stop epoch {epoch+1} (best {stop_metric}: {best_score:.4f})")
                    break

        return history

    def _save_to(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def save(self) -> None:
        path = self.config['output']['model_path']
        self._save_to(path)
        print(f"DL model saved to {path}")

    def _discover_fold_paths(self) -> List[str]:
        fold_dir = os.path.join(os.path.dirname(self.config['output']['model_path']), 'folds')
        if not os.path.isdir(fold_dir):
            return []
        folds = sorted(
            os.path.join(fold_dir, name)
            for name in os.listdir(fold_dir)
            if name.startswith('fold_') and os.path.isdir(os.path.join(fold_dir, name))
        )
        return folds

    def load(self, path: str = None) -> None:
        path = path or self.config['output']['model_path']
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.encoder_name = self._detect_encoder_name()
        self.fold_paths = self._discover_fold_paths()
        if self.fold_paths:
            print(f"DL k-fold ensemble loaded: {len(self.fold_paths)} folds from {os.path.dirname(self.fold_paths[0])}")
        else:
            print(f"DL model loaded from {path}")

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
        cfg = self.config['training']
        kfold = cfg.get('kfold_splits', 1)
        start = time.time()

        if kfold > 1:
            history = self._train_kfold(train_df, val_df, kfold)
        else:
            train_loader, val_loader = self._make_loaders(train_df, val_df)
            history = self._train_epochs(
                train_loader, val_loader, cfg,
                cfg['epochs'], cfg.get('freeze_encoder_epochs', 0),
                self.config['output']['model_path']
            )
            self.load()
            print("Using best single-model checkpoint.")

        self.training_time = time.time() - start
        print(f"Total training time: {self.training_time:.2f}s")
        return history

    def _train_kfold(self, train_df: pd.DataFrame, val_df: pd.DataFrame, n_splits: int) -> dict:
        combined = pd.concat([train_df, val_df], ignore_index=True)
        labels = self._map_labels(combined['sentiment'])
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=self.config['data']['random_state'])

        self.fold_paths = []
        fold_dir = os.path.join(os.path.dirname(self.config['output']['model_path']), 'folds')
        if os.path.isdir(fold_dir):
            shutil.rmtree(fold_dir)

        last_history = {}
        for fold, (tr_idx, va_idx) in enumerate(skf.split(combined, labels)):
            print(f"\n{'='*50}\n  K-Fold {fold+1}/{n_splits}\n{'='*50}")
            self._load_pretrained_model()
            fold_train = combined.iloc[tr_idx].reset_index(drop=True)
            fold_val = combined.iloc[va_idx].reset_index(drop=True)
            loaders = self._make_loaders(fold_train, fold_val)
            fold_path = os.path.join(fold_dir, f'fold_{fold}')
            last_history = self._train_epochs(
                loaders[0], loaders[1], self.config['training'],
                self.config['training']['epochs'],
                self.config['training'].get('freeze_encoder_epochs', 0),
                fold_path
            )
            self.fold_paths.append(fold_path)

        # Copy fold 0 to main path for API compatibility
        main_path = self.config['output']['model_path']
        if os.path.isdir(main_path):
            shutil.rmtree(main_path)
        shutil.copytree(self.fold_paths[0], main_path)
        self.load(main_path)
        print(f"\nK-fold ensemble ready: {n_splits} models in {fold_dir}")
        return last_history

    def _ensemble_predict_proba(self, texts: List[str]) -> np.ndarray:
        paths = self.fold_paths if self.fold_paths else [self.config['output']['model_path']]
        max_len = self.config['data']['max_length']
        all_probs = []

        for path in paths:
            model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device)
            tok = AutoTokenizer.from_pretrained(path)
            model.eval()
            enc = tok(texts, truncation=True, padding=True, max_length=max_len, return_tensors='pt')
            with torch.no_grad():
                logits = model(
                    input_ids=enc['input_ids'].to(self.device),
                    attention_mask=enc['attention_mask'].to(self.device)
                ).logits
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())

        return np.mean(all_probs, axis=0)

    def predict(self, texts) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        probs = self._ensemble_predict_proba(texts)
        preds = np.argmax(probs, axis=1)
        return np.array([self.reverse_label_map[p] for p in preds])

    def predict_proba(self, texts) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        return self._ensemble_predict_proba(texts)

    def inference_speed(self, texts: pd.Series, n_runs: int = 50) -> float:
        sample = texts.iloc[:1].tolist()
        times = []
        for _ in range(n_runs):
            start = time.time()
            self.predict(sample)
            times.append((time.time() - start) * 1000)
        return np.mean(times)

    def get_model_size_mb(self) -> float:
        if self.fold_paths:
            total = sum(
                os.path.getsize(os.path.join(p, f))
                for p in self.fold_paths
                for f in os.listdir(p)
                if os.path.isfile(os.path.join(p, f))
            )
            return round(total / (1024 * 1024), 2)
        total = sum(p.numel() * p.element_size() for p in self.model.parameters())
        return round(total / (1024 * 1024), 2)
