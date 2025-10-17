"""Attention mechanisms for hierarchical and cross-modal learning"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import networkx as nx


class HierarchicalAttention(nn.Module):
    """
    Hierarchical attention mechanism that respects GO term relationships
    """
    
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.3,
        go_graph: Optional[nx.DiGraph] = None
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.go_graph = go_graph
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input features [batch_size, seq_len, embed_dim]
            attention_mask: Attention mask [batch_size, seq_len]
        
        Returns:
            Output features and attention weights
        """
        # Self-attention with residual
        attended, attention_weights = self.attention(x, x, x, attn_mask=attention_mask)
        x = self.layer_norm1(x + attended)
        
        # Feed-forward with residual
        ffn_out = self.ffn(x)
        x = self.layer_norm2(x + ffn_out)
        
        return x, attention_weights
    
    def create_hierarchy_mask(
        self,
        go_terms: list,
        device: torch.device
    ) -> torch.Tensor:
        """
        Create attention mask based on GO hierarchy
        Terms can only attend to themselves and their ancestors
        
        Args:
            go_terms: List of GO term IDs
            device: Device for tensor
        
        Returns:
            Attention mask [num_terms, num_terms]
        """
        if self.go_graph is None:
            return None
        
        num_terms = len(go_terms)
        mask = torch.zeros(num_terms, num_terms, device=device)
        
        for i, term_i in enumerate(go_terms):
            for j, term_j in enumerate(go_terms):
                # Allow attention if term_j is ancestor of term_i or same term
                if term_i == term_j or nx.has_path(self.go_graph, term_i, term_j):
                    mask[i, j] = 1.0
                else:
                    mask[i, j] = float('-inf')
        
        return mask


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention for fusing different data modalities
    """
    
    def __init__(
        self,
        seq_dim: int = 256,
        text_dim: int = 768,
        ppi_dim: int = 128,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # Project all modalities to same dimension
        self.seq_proj = nn.Linear(seq_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.ppi_proj = nn.Linear(ppi_dim, hidden_dim)
        
        # Cross-attention layers
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        seq_features: torch.Tensor,
        text_features: Optional[torch.Tensor] = None,
        ppi_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with cross-modal attention
        
        Args:
            seq_features: Sequence features [batch_size, seq_dim]
            text_features: Text features [batch_size, text_dim]
            ppi_features: PPI features [batch_size, ppi_dim]
        
        Returns:
            Fused features [batch_size, hidden_dim]
        """
        batch_size = seq_features.size(0)
        
        # Project sequence features
        seq_proj = self.seq_proj(seq_features).unsqueeze(1)  # [B, 1, H]
        
        # Collect available modalities
        modalities = [seq_proj]
        
        if text_features is not None:
            text_proj = self.text_proj(text_features).unsqueeze(1)
            modalities.append(text_proj)
        
        if ppi_features is not None:
            ppi_proj = self.ppi_proj(ppi_features).unsqueeze(1)
            modalities.append(ppi_proj)
        
        # Stack modalities
        multimodal_input = torch.cat(modalities, dim=1)  # [B, num_modalities, H]
        
        # Cross-modal attention
        attended, _ = self.cross_attention(
            multimodal_input, multimodal_input, multimodal_input
        )
        
        # Residual connection and normalization
        attended = self.layer_norm(attended + multimodal_input)
        
        # Global pooling
        pooled = attended.mean(dim=1)  # [B, H]
        
        # Output projection
        output = self.output_proj(pooled)
        
        return output


class GOTermAttention(nn.Module):
    """
    Attention mechanism specifically for GO term prediction
    Learns to focus on relevant sequence regions for each GO term
    """
    
    def __init__(
        self,
        feature_dim: int = 256,
        num_go_terms: int = 1000,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_go_terms = num_go_terms
        
        # Query vectors for each GO term
        self.go_queries = nn.Parameter(torch.randn(num_go_terms, feature_dim))
        
        # Attention computation
        self.attention_proj = nn.Linear(feature_dim, feature_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        features: torch.Tensor,
        go_indices: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute GO-term-specific attention
        
        Args:
            features: Input features [batch_size, feature_dim]
            go_indices: Indices of GO terms to compute [num_terms]
        
        Returns:
            Attended features and attention weights
        """
        batch_size = features.size(0)
        
        # Select GO queries
        if go_indices is not None:
            queries = self.go_queries[go_indices]  # [num_terms, feature_dim]
        else:
            queries = self.go_queries  # [num_go_terms, feature_dim]
        
        num_terms = queries.size(0)
        
        # Project features
        features_proj = self.attention_proj(features)  # [B, feature_dim]
        
        # Compute attention scores
        # [B, feature_dim] x [feature_dim, num_terms] -> [B, num_terms]
        attention_scores = torch.matmul(features_proj, queries.t())
        attention_scores = attention_scores / (self.feature_dim ** 0.5)
        
        # Apply softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to features
        # [B, num_terms] x [num_terms, feature_dim] -> [B, feature_dim]
        attended_features = torch.matmul(attention_weights, queries)
        
        return attended_features, attention_weights


class SelfAttentionPooling(nn.Module):
    """
    Self-attention pooling for sequence features
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply self-attention pooling
        
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            mask: Attention mask [batch_size, seq_len]
        
        Returns:
            Pooled features [batch_size, input_dim]
        """
        # Compute attention scores
        attention_scores = self.attention(x).squeeze(-1)  # [B, seq_len]
        
        # Apply mask if provided
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        attention_weights = F.softmax(attention_scores, dim=-1).unsqueeze(-1)  # [B, seq_len, 1]
        
        # Weighted sum
        pooled = (x * attention_weights).sum(dim=1)  # [B, input_dim]
        
        return pooled
