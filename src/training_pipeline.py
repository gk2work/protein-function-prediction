"""Training pipeline for protein function prediction"""

import os
import time
import pickle
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple

from .utils.config import Config
from .models.hierarchical_classifier import HierarchicalGOPredictor, HierarchicalLoss
from .utils.go_utils import GOGraph


class ProteinDataset(Dataset):
    """Dataset for protein function prediction"""
    
    def __init__(
        self,
        features: Dict[str, Dict[str, np.ndarray]],
        go_term_to_idx: Dict[str, Dict[str, int]],
        protein_ids: Optional[List[str]] = None
    ):
        self.features = features
        self.go_term_to_idx = go_term_to_idx
        
        # Get protein IDs
        if protein_ids is None:
            self.protein_ids = list(features['esm2'].keys())
        else:
            self.protein_ids = protein_ids
    
    def __len__(self) -> int:
        return len(self.protein_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        protein_id = self.protein_ids[idx]
        
        # Get features
        esm2_emb = torch.FloatTensor(self.features['esm2'][protein_id])
        kmer_emb = torch.FloatTensor(self.features['kmer'][protein_id])
        prop_emb = torch.FloatTensor(self.features['properties'][protein_id])
        
        # Get annotations and create labels
        annotations = self.features['annotations'][protein_id]
        
        # Create label tensors for each domain
        labels = {}
        for domain in ['MF', 'BP', 'CC']:
            num_terms = len(self.go_term_to_idx[domain])
            label_vector = torch.zeros(num_terms)
            
            for go_term in annotations:
                if go_term in self.go_term_to_idx[domain]:
                    idx = self.go_term_to_idx[domain][go_term]
                    label_vector[idx] = 1.0
            
            labels[domain] = label_vector
        
        return {
            'protein_id': protein_id,
            'esm2': esm2_emb,
            'kmer': kmer_emb,
            'properties': prop_emb,
            'labels': labels
        }


class TrainingPipeline:
    """Main training pipeline"""
    
    def __init__(
        self,
        config: Config,
        model: HierarchicalGOPredictor,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = 'cuda'
    ):
        self.config = config
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss function
        self.criterion = HierarchicalLoss(
            hierarchy_weight=config.loss.hierarchy_weight,
            label_smoothing=config.loss.label_smoothing,
            focal_alpha=config.loss.focal_alpha,
            focal_gamma=config.loss.focal_gamma
        )
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.training.num_epochs,
            eta_min=1e-6
        )
        
        # Mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if config.training.use_mixed_precision else None
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.val_metrics = {'fmax_mf': [], 'fmax_bp': [], 'fmax_cc': []}
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
    
    def train_epoch(self) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch in pbar:
            # Move to device
            esm2 = batch['esm2'].to(self.device)
            kmer = batch['kmer'].to(self.device)
            props = batch['properties'].to(self.device)
            labels = {k: v.to(self.device) for k, v in batch['labels'].items()}
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.scaler is not None:
                with torch.cuda.amp.autocast():
                    predictions = self.model(esm2, kmer, props)
                    loss = self.criterion(predictions, labels)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip
                )
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(esm2, kmer, props)
                loss = self.criterion(predictions, labels)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip
                )
                
                self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float]]:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        
        all_predictions = {'MF': [], 'BP': [], 'CC': []}
        all_labels = {'MF': [], 'BP': [], 'CC': []}
        
        for batch in tqdm(self.val_loader, desc='Validation'):
            # Move to device
            esm2 = batch['esm2'].to(self.device)
            kmer = batch['kmer'].to(self.device)
            props = batch['properties'].to(self.device)
            labels = {k: v.to(self.device) for k, v in batch['labels'].items()}
            
            # Forward pass
            predictions = self.model(esm2, kmer, props)
            loss = self.criterion(predictions, labels)
            
            total_loss += loss.item()
            
            # Collect predictions and labels
            for domain in ['MF', 'BP', 'CC']:
                pred_probs = torch.sigmoid(predictions[domain])
                all_predictions[domain].append(pred_probs.cpu())
                all_labels[domain].append(labels[domain].cpu())
        
        # Compute metrics
        avg_loss = total_loss / len(self.val_loader)
        
        metrics = {}
        for domain in ['MF', 'BP', 'CC']:
            preds = torch.cat(all_predictions[domain], dim=0).numpy()
            labels = torch.cat(all_labels[domain], dim=0).numpy()
            
            # Compute F-max (simplified)
            fmax = self._compute_fmax(preds, labels)
            metrics[f'fmax_{domain.lower()}'] = fmax
        
        return avg_loss, metrics
    
    def _compute_fmax(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> float:
        """Compute maximum F1 score across thresholds"""
        thresholds = np.arange(0.1, 0.9, 0.05)
        f_scores = []
        
        for threshold in thresholds:
            pred_binary = (predictions > threshold).astype(int)
            
            # Compute precision and recall
            tp = np.sum(pred_binary * labels)
            fp = np.sum(pred_binary * (1 - labels))
            fn = np.sum((1 - pred_binary) * labels)
            
            precision = tp / (tp + fp + 1e-10)
            recall = tp / (tp + fn + 1e-10)
            
            f_score = 2 * precision * recall / (precision + recall + 1e-10)
            f_scores.append(f_score)
        
        return max(f_scores)
    
    def train(self, output_dir: str):
        """Full training loop"""
        print("="*60)
        print("Starting training")
        print("="*60)
        
        os.makedirs(output_dir, exist_ok=True)
        
        for epoch in range(self.config.training.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.training.num_epochs}")
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_metrics = self.validate()
            self.val_losses.append(val_loss)
            
            for metric_name, value in val_metrics.items():
                self.val_metrics[metric_name].append(value)
            
            # Print metrics
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            for metric_name, value in val_metrics.items():
                print(f"{metric_name}: {value:.4f}")
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % self.config.training.save_checkpoint_every == 0:
                self.save_checkpoint(
                    os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pt'),
                    epoch
                )
            
            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.patience_counter = 0
                
                # Save best model
                self.save_checkpoint(
                    os.path.join(output_dir, 'best_model.pt'),
                    epoch
                )
                print("Saved best model!")
            else:
                self.patience_counter += 1
                
                if self.patience_counter >= self.config.training.early_stopping_patience:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                    break
        
        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics,
            'best_epoch': self.best_epoch
        }
        
        with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        
        print("="*60)
        print("Training completed!")
        print(f"Best epoch: {self.best_epoch + 1}")
        print(f"Best val loss: {self.best_val_loss:.4f}")
        print("="*60)
    
    def save_checkpoint(self, filepath: str, epoch: int):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics,
            'config': self.config
        }
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, filepath)
    
    @staticmethod
    def load_checkpoint(filepath: str, model: HierarchicalGOPredictor, device: str = 'cuda'):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        return checkpoint


def create_go_term_indices(
    go_graph: GOGraph,
    min_frequency: int = 5,
    term_frequencies: Optional[Dict[str, int]] = None
) -> Dict[str, Dict[str, int]]:
    """
    Create GO term to index mappings for each domain
    
    Args:
        go_graph: GO hierarchy graph
        min_frequency: Minimum term frequency to include
        term_frequencies: Term frequency statistics
    
    Returns:
        Dictionary mapping domain -> {go_term: index}
    """
    go_term_indices = {}
    
    for domain in ['MF', 'BP', 'CC']:
        terms = go_graph.get_terms_by_namespace(domain)
        
        # Filter by frequency if provided
        if term_frequencies is not None:
            terms = [
                term for term in terms
                if term_frequencies.get(term, 0) >= min_frequency
            ]
        
        # Create index mapping
        go_term_indices[domain] = {term: idx for idx, term in enumerate(sorted(terms))}
    
    return go_term_indices


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train protein function prediction model')
    parser.add_argument('--train-features', required=True, help='Training features file')
    parser.add_argument('--val-features', required=True, help='Validation features file')
    parser.add_argument('--go-graph', required=True, help='GO hierarchy file')
    parser.add_argument('--output', required=True, help='Output directory')
    parser.add_argument('--config', help='Config file')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='cuda')
    
    args = parser.parse_args()
    
    # Load config
    config = Config(args.config) if args.config else Config()
    config.training.batch_size = args.batch_size
    
    # Load GO graph
    go_graph = GOGraph.load(args.go_graph)
    
    # Load features
    with open(args.train_features, 'rb') as f:
        train_features = pickle.load(f)
    
    with open(args.val_features, 'rb') as f:
        val_features = pickle.load(f)
    
    # Create GO term indices
    go_term_indices = create_go_term_indices(go_graph)
    
    # Create datasets
    train_dataset = ProteinDataset(train_features, go_term_indices)
    val_dataset = ProteinDataset(val_features, go_term_indices)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers
    )
    
    # Create model
    model = HierarchicalGOPredictor(
        esm_dim=config.model.esm_dim,
        kmer_dim=config.model.kmer_dim,
        prop_dim=config.model.property_dim,
        hidden_dim=config.model.hidden_dim,
        fusion_dim=config.model.fusion_dim,
        num_mf_terms=len(go_term_indices['MF']),
        num_bp_terms=len(go_term_indices['BP']),
        num_cc_terms=len(go_term_indices['CC']),
        num_attention_heads=config.model.num_attention_heads,
        dropout=config.model.dropout,
        use_hierarchy=config.model.use_hierarchy
    )
    
    # Create training pipeline
    pipeline = TrainingPipeline(
        config, model, train_loader, val_loader, device=args.device
    )
    
    # Train
    pipeline.train(args.output)


if __name__ == '__main__':
    main()
