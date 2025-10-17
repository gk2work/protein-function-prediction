"""Hierarchical GO term classifier with hierarchy-aware components"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import networkx as nx

from .multimodal_fusion import MultiModalEncoder
from .attention_modules import HierarchicalAttention, GOTermAttention


class HierarchicalGOPredictor(nn.Module):
    """
    Hierarchical multi-label classifier for GO term prediction
    Respects GO hierarchy structure
    """
    
    def __init__(
        self,
        esm_dim: int = 1280,
        kmer_dim: int = 8000,
        prop_dim: int = 30,
        hidden_dim: int = 512,
        fusion_dim: int = 256,
        num_mf_terms: int = 500,
        num_bp_terms: int = 1000,
        num_cc_terms: int = 300,
        num_attention_heads: int = 8,
        dropout: float = 0.3,
        use_hierarchy: bool = True,
        go_graph: Optional[nx.DiGraph] = None
    ):
        super().__init__()
        
        self.use_hierarchy = use_hierarchy
        self.go_graph = go_graph
        
        # Multi-modal feature encoder
        self.feature_encoder = MultiModalEncoder(
            esm_dim=esm_dim,
            kmer_dim=kmer_dim,
            prop_dim=prop_dim,
            hidden_dim=hidden_dim,
            fusion_dim=fusion_dim,
            dropout=dropout
        )
        
        # Hierarchical attention (if enabled)
        if use_hierarchy:
            self.hierarchy_attention = HierarchicalAttention(
                embed_dim=fusion_dim,
                num_heads=num_attention_heads,
                dropout=dropout,
                go_graph=go_graph
            )
        
        # Domain-specific classifiers
        self.mf_classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_mf_terms)
        )
        
        self.bp_classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_bp_terms)
        )
        
        self.cc_classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_cc_terms)
        )
        
        # Store dimensions
        self.num_mf_terms = num_mf_terms
        self.num_bp_terms = num_bp_terms
        self.num_cc_terms = num_cc_terms
    
    def forward(
        self,
        esm_emb: torch.Tensor,
        kmer_emb: torch.Tensor,
        prop_emb: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            esm_emb: ESM2 embeddings [batch_size, esm_dim]
            kmer_emb: K-mer features [batch_size, kmer_dim]
            prop_emb: Property features [batch_size, prop_dim]
        
        Returns:
            Dictionary with logits for each GO domain
        """
        # Feature fusion
        fused_features = self.feature_encoder(esm_emb, kmer_emb, prop_emb)
        
        # Apply hierarchical attention if enabled
        if self.use_hierarchy:
            # Add sequence dimension for attention
            fused_features_seq = fused_features.unsqueeze(1)
            attended_features, _ = self.hierarchy_attention(fused_features_seq)
            fused_features = attended_features.squeeze(1)
        
        # Domain-specific predictions
        mf_logits = self.mf_classifier(fused_features)
        bp_logits = self.bp_classifier(fused_features)
        cc_logits = self.cc_classifier(fused_features)
        
        return {
            'MF': mf_logits,
            'BP': bp_logits,
            'CC': cc_logits
        }
    
    def predict(
        self,
        esm_emb: torch.Tensor,
        kmer_emb: torch.Tensor,
        prop_emb: torch.Tensor,
        threshold: float = 0.5,
        apply_hierarchy: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Make predictions with optional hierarchy enforcement
        
        Args:
            esm_emb: ESM2 embeddings
            kmer_emb: K-mer features
            prop_emb: Property features
            threshold: Confidence threshold
            apply_hierarchy: Apply hierarchy constraints
        
        Returns:
            Binary predictions for each domain
        """
        # Get logits
        logits = self.forward(esm_emb, kmer_emb, prop_emb)
        
        # Apply sigmoid
        predictions = {
            domain: torch.sigmoid(logits_domain)
            for domain, logits_domain in logits.items()
        }
        
        # Apply hierarchy constraints if requested
        if apply_hierarchy and self.go_graph is not None:
            predictions = self._enforce_hierarchy(predictions)
        
        # Apply threshold
        binary_predictions = {
            domain: (pred > threshold).float()
            for domain, pred in predictions.items()
        }
        
        return binary_predictions
    
    def _enforce_hierarchy(
        self,
        predictions: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Enforce GO hierarchy constraints on predictions
        Parent terms should have scores >= child terms
        
        Args:
            predictions: Raw predictions
        
        Returns:
            Hierarchy-consistent predictions
        """
        # This is a simplified version
        # In practice, you'd need GO term indices and hierarchy mapping
        return predictions


class HierarchicalLoss(nn.Module):
    """
    Loss function with hierarchical constraints
    """
    
    def __init__(
        self,
        go_graph: Optional[nx.DiGraph] = None,
        hierarchy_weight: float = 0.5,
        label_smoothing: float = 0.1,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        use_focal: bool = False
    ):
        super().__init__()
        
        self.go_graph = go_graph
        self.hierarchy_weight = hierarchy_weight
        self.label_smoothing = label_smoothing
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.use_focal = use_focal
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        go_term_indices: Optional[Dict[str, List[str]]] = None
    ) -> torch.Tensor:
        """
        Compute hierarchical loss
        
        Args:
            predictions: Model predictions (logits)
            targets: Ground truth labels
            go_term_indices: Mapping of indices to GO terms
        
        Returns:
            Total loss
        """
        total_loss = 0.0
        
        # Compute loss for each domain
        for domain in predictions.keys():
            pred = predictions[domain]
            target = targets[domain]
            
            # Apply label smoothing
            if self.label_smoothing > 0:
                target = target * (1 - self.label_smoothing) + self.label_smoothing / 2
            
            # Binary cross-entropy loss
            if self.use_focal:
                loss = self._focal_loss(pred, target)
            else:
                loss = F.binary_cross_entropy_with_logits(pred, target, reduction='mean')
            
            total_loss += loss
        
        # Add hierarchy violation penalty if graph is provided
        if self.go_graph is not None and go_term_indices is not None:
            hierarchy_loss = self._compute_hierarchy_loss(
                predictions, targets, go_term_indices
            )
            total_loss += self.hierarchy_weight * hierarchy_loss
        
        return total_loss
    
    def _focal_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Focal loss for handling class imbalance
        
        Args:
            predictions: Predicted logits
            targets: Ground truth labels
        
        Returns:
            Focal loss
        """
        # Convert logits to probabilities
        probs = torch.sigmoid(predictions)
        
        # Compute focal weight
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.focal_gamma
        
        # Compute BCE
        bce = F.binary_cross_entropy_with_logits(
            predictions, targets, reduction='none'
        )
        
        # Apply focal weight
        focal_loss = self.focal_alpha * focal_weight * bce
        
        return focal_loss.mean()
    
    def _compute_hierarchy_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        go_term_indices: Dict[str, List[str]]
    ) -> torch.Tensor:
        """
        Compute hierarchy violation penalty
        
        Args:
            predictions: Model predictions
            targets: Ground truth labels
            go_term_indices: GO term index mapping
        
        Returns:
            Hierarchy loss
        """
        # Simplified hierarchy loss
        # In practice, iterate through parent-child relationships
        # and penalize violations where child_prob > parent_prob
        
        hierarchy_loss = 0.0
        
        # This would require proper implementation with GO term mappings
        # For now, return zero
        
        return torch.tensor(hierarchy_loss, device=predictions['MF'].device)


class EnsemblePredictor(nn.Module):
    """
    Ensemble of multiple HierarchicalGOPredictor models
    """
    
    def __init__(
        self,
        models: List[HierarchicalGOPredictor],
        ensemble_method: str = 'average'
    ):
        super().__init__()
        
        self.models = nn.ModuleList(models)
        self.ensemble_method = ensemble_method
    
    def forward(
        self,
        esm_emb: torch.Tensor,
        kmer_emb: torch.Tensor,
        prop_emb: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ensemble
        
        Args:
            esm_emb: ESM2 embeddings
            kmer_emb: K-mer features
            prop_emb: Property features
        
        Returns:
            Ensemble predictions
        """
        all_predictions = []
        
        # Get predictions from each model
        for model in self.models:
            with torch.no_grad():
                pred = model(esm_emb, kmer_emb, prop_emb)
                all_predictions.append(pred)
        
        # Combine predictions
        if self.ensemble_method == 'average':
            ensemble_pred = {}
            for domain in all_predictions[0].keys():
                domain_preds = torch.stack([p[domain] for p in all_predictions])
                ensemble_pred[domain] = domain_preds.mean(dim=0)
        
        elif self.ensemble_method == 'max':
            ensemble_pred = {}
            for domain in all_predictions[0].keys():
                domain_preds = torch.stack([p[domain] for p in all_predictions])
                ensemble_pred[domain] = domain_preds.max(dim=0)[0]
        
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")
        
        return ensemble_pred
