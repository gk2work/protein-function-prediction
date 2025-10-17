"""Multi-modal feature fusion networks"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class MultiModalEncoder(nn.Module):
    """
    Multi-modal encoder that fuses ESM2 embeddings, k-mer features,
    and physicochemical properties
    """
    
    def __init__(
        self,
        esm_dim: int = 1280,
        kmer_dim: int = 8000,
        prop_dim: int = 30,
        hidden_dim: int = 512,
        fusion_dim: int = 256,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.esm_dim = esm_dim
        self.kmer_dim = kmer_dim
        self.prop_dim = prop_dim
        
        # Projection layers for each modality
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.kmer_proj = nn.Sequential(
            nn.Linear(kmer_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.prop_proj = nn.Sequential(
            nn.Linear(prop_dim, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Fusion network
        fusion_input_dim = hidden_dim + hidden_dim // 2 + hidden_dim // 4
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        esm_emb: torch.Tensor,
        kmer_emb: torch.Tensor,
        prop_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            esm_emb: ESM2 embeddings [batch_size, esm_dim]
            kmer_emb: K-mer features [batch_size, kmer_dim]
            prop_emb: Property features [batch_size, prop_dim]
        
        Returns:
            Fused features [batch_size, fusion_dim]
        """
        # Project each modality
        esm_proj = self.esm_proj(esm_emb)
        kmer_proj = self.kmer_proj(kmer_emb)
        prop_proj = self.prop_proj(prop_emb)
        
        # Concatenate
        combined = torch.cat([esm_proj, kmer_proj, prop_proj], dim=1)
        
        # Fuse
        fused = self.fusion(combined)
        
        return fused


class AttentionFusion(nn.Module):
    """
    Attention-based multi-modal fusion
    Learns to weight different modalities dynamically
    """
    
    def __init__(
        self,
        esm_dim: int = 1280,
        kmer_dim: int = 8000,
        prop_dim: int = 30,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # Project each modality to same dimension
        self.esm_proj = nn.Linear(esm_dim, hidden_dim)
        self.kmer_proj = nn.Linear(kmer_dim, hidden_dim)
        self.prop_proj = nn.Linear(prop_dim, hidden_dim)
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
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
        esm_emb: torch.Tensor,
        kmer_emb: torch.Tensor,
        prop_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass with attention-based fusion
        
        Args:
            esm_emb: ESM2 embeddings [batch_size, esm_dim]
            kmer_emb: K-mer features [batch_size, kmer_dim]
            prop_emb: Property features [batch_size, prop_dim]
        
        Returns:
            Fused features [batch_size, hidden_dim]
        """
        batch_size = esm_emb.size(0)
        
        # Project to same dimension
        esm_proj = self.esm_proj(esm_emb).unsqueeze(1)  # [B, 1, H]
        kmer_proj = self.kmer_proj(kmer_emb).unsqueeze(1)  # [B, 1, H]
        prop_proj = self.prop_proj(prop_emb).unsqueeze(1)  # [B, 1, H]
        
        # Stack modalities
        modalities = torch.cat([esm_proj, kmer_proj, prop_proj], dim=1)  # [B, 3, H]
        
        # Self-attention across modalities
        attended, attention_weights = self.attention(
            modalities, modalities, modalities
        )
        
        # Residual connection and layer norm
        attended = self.layer_norm(attended + modalities)
        
        # Global pooling (mean across modalities)
        pooled = attended.mean(dim=1)  # [B, H]
        
        # Output projection
        output = self.output_proj(pooled)
        
        return output


class GatedFusion(nn.Module):
    """
    Gated fusion mechanism that learns to control information flow
    from different modalities
    """
    
    def __init__(
        self,
        esm_dim: int = 1280,
        kmer_dim: int = 8000,
        prop_dim: int = 30,
        hidden_dim: int = 256,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # Project each modality
        self.esm_proj = nn.Linear(esm_dim, hidden_dim)
        self.kmer_proj = nn.Linear(kmer_dim, hidden_dim)
        self.prop_proj = nn.Linear(prop_dim, hidden_dim)
        
        # Gate networks for each modality
        self.esm_gate = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        self.kmer_gate = nn.Sequential(
            nn.Linear(kmer_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        self.prop_gate = nn.Sequential(
            nn.Linear(prop_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        # Final fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        esm_emb: torch.Tensor,
        kmer_emb: torch.Tensor,
        prop_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass with gated fusion
        
        Args:
            esm_emb: ESM2 embeddings [batch_size, esm_dim]
            kmer_emb: K-mer features [batch_size, kmer_dim]
            prop_emb: Property features [batch_size, prop_dim]
        
        Returns:
            Fused features [batch_size, hidden_dim]
        """
        # Project modalities
        esm_proj = self.esm_proj(esm_emb)
        kmer_proj = self.kmer_proj(kmer_emb)
        prop_proj = self.prop_proj(prop_emb)
        
        # Compute gates
        esm_gate = self.esm_gate(esm_emb)
        kmer_gate = self.kmer_gate(kmer_emb)
        prop_gate = self.prop_gate(prop_emb)
        
        # Apply gates
        esm_gated = esm_proj * esm_gate
        kmer_gated = kmer_proj * kmer_gate
        prop_gated = prop_proj * prop_gate
        
        # Combine gated features
        combined = esm_gated + kmer_gated + prop_gated
        
        # Final fusion
        fused = self.fusion(combined)
        
        return fused


def create_fusion_module(
    fusion_type: str = 'concat',
    **kwargs
) -> nn.Module:
    """
    Factory function to create fusion module
    
    Args:
        fusion_type: Type of fusion ('concat', 'attention', 'gated')
        **kwargs: Arguments for fusion module
    
    Returns:
        Fusion module
    """
    if fusion_type == 'concat':
        return MultiModalEncoder(**kwargs)
    elif fusion_type == 'attention':
        return AttentionFusion(**kwargs)
    elif fusion_type == 'gated':
        return GatedFusion(**kwargs)
    else:
        raise ValueError(f"Unknown fusion type: {fusion_type}")
