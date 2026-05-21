"""
AttentionBridge: Cross-Stem Attention Mechanism

This is the CORE INNOVATION that enables true long-range dependencies
across brain stems without bounded context limits.

Key Idea:
Each brain stem can QUERY compressed states from ALL previous stems,
creating bidirectional awareness across the entire generation history.

Unlike traditional attention (O(n²) over all tokens), we attend over
COMPRESSED STATES (O(n) states, each representing ~256 tokens).

Example:
  Stem 5 processing tokens 1024-1280:
    - Queries compressed states from Stems 0-4
    - Each compressed state ~ 10-20 semantic claims
    - Total attention: 5 states × 15 claims = 75 items
    - Enables awareness of ALL 1280 previous tokens
    - Cost: ~75 attention operations vs ~1280 with naive approach
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Any
import math


class AttentionBridge(nn.Module):
    """
    Cross-stem attention mechanism for querying compressed states.
    
    This allows current brain stem to attend to semantic states from
    ALL previous stems, creating true long-range dependencies.
    
    Architecture:
      1. Convert compressed states (claims) to key/value vectors
      2. Current hidden states become queries
      3. Multi-head attention across all previous states
      4. Residual connection to preserve local processing
    
    Shapes:
      current_hidden: [B, T, d_model] - current processing (e.g., 256 tokens)
      compressed_states: List[Tensor[B, num_claims, d_state]] - previous stems
      output: [B, T, d_model] - enriched with long-range context
    """
    
    def __init__(
        self,
        d_model: int = 512,
        d_abi: int = 512,
        d_state: int = 128,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_states: int = 100,
    ):
        """
        Args:
            d_model: Model hidden dimension (from LayerCake core)
            d_abi: ABI dimension (512 for LayerCake)
            d_state: Compressed state dimension (semantic claim representation)
            num_heads: Number of attention heads
            dropout: Dropout probability
            max_states: Maximum number of previous states to attend to
        """
        super().__init__()
        
        self.d_model = d_model
        self.d_abi = d_abi
        self.d_state = d_state
        self.num_heads = num_heads
        self.max_states = max_states
        self.head_dim = d_model // num_heads
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        # Convert compressed states to keys and values
        self.state_to_key = nn.Linear(d_state, d_model, bias=False)
        self.state_to_value = nn.Linear(d_state, d_model, bias=False)
        
        # Query projection (from current hidden states)
        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        # Layer norm for stability
        self.ln_pre = nn.LayerNorm(d_model)
        self.ln_post = nn.LayerNorm(d_model)
        
        # Gating mechanism to dynamically blend local vs long-range context
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with proper scaling."""
        nn.init.xavier_uniform_(self.state_to_key.weight)
        nn.init.xavier_uniform_(self.state_to_value.weight)
        nn.init.xavier_uniform_(self.query_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        
        # Initialize gate to start near 0.5 (balanced)
        for module in self.gate.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
    
    def forward(
        self,
        current_hidden: torch.Tensor,
        compressed_states: List[torch.Tensor],
        return_attention_weights: bool = False,
    ) -> torch.Tensor:
        """
        Attend to compressed states from previous brain stems.
        
        Args:
            current_hidden: [B, T, d_model] - current processing
            compressed_states: List of [B, num_claims, d_state] - previous stems' states
            return_attention_weights: Whether to return attention weights (for analysis)
        
        Returns:
            enriched_hidden: [B, T, d_model] - with long-range context
            (Optional) attention_weights: For analyzing what stems attend to
        """
        B, T, d_model = current_hidden.shape
        
        # Handle empty state list (first brain stem)
        if not compressed_states:
            if return_attention_weights:
                return current_hidden, None
            return current_hidden
        
        # Limit number of states to prevent memory explosion
        if len(compressed_states) > self.max_states:
            compressed_states = compressed_states[-self.max_states:]
        
        # Stack all compressed states into single tensor
        # Each state: [B, num_claims, d_state] OR could be [num_claims, d_state] if batch=1
        # We need to concatenate along the sequence dimension
        all_states = []
        for state in compressed_states:
            # Ensure 3D: [B, num_claims, d_state]
            if state.dim() == 2:
                state = state.unsqueeze(0)  # Add batch dimension
            # CRITICAL: Ensure state is on same device as current_hidden
            state = state.to(current_hidden.device)
            all_states.append(state)
        
        # Concatenate: [B, total_claims, d_state]
        states_concat = torch.cat(all_states, dim=1)
        B_s, total_claims, d_s = states_concat.shape
        
        # Convert to keys and values: [B, total_claims, d_model]
        keys = self.state_to_key(states_concat)
        values = self.state_to_value(states_concat)
        
        # Normalize current hidden states
        current_normalized = self.ln_pre(current_hidden)
        
        # Project to queries: [B, T, d_model]
        queries = self.query_proj(current_normalized)
        
        # Multi-head attention
        # Note: nn.MultiheadAttention expects (batch_first=True):
        # query: [B, T, d_model]
        # key: [B, total_claims, d_model]
        # value: [B, total_claims, d_model]
        attn_output, attn_weights = self.attention(
            query=queries,
            key=keys,
            value=values,
            need_weights=return_attention_weights,
        )
        
        # Output projection
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout(attn_output)
        
        # Gated fusion: dynamically blend local vs long-range context
        # This allows model to learn when to rely on previous context
        gate_input = torch.cat([current_hidden, attn_output], dim=-1)
        gate_values = self.gate(gate_input)
        
        # Gate starts near 0.5 via Xavier init (see _init_weights).
        # During inference without training the gate stays near initial value,
        # which is safe because gated fusion is a learned residual connection.
        # No hardcoded override — let the learned gate operate.
        
        enriched = gate_values * attn_output + (1 - gate_values) * current_hidden
        
        # Final layer norm
        enriched = self.ln_post(enriched)
        
        if return_attention_weights:
            return enriched, attn_weights
        return enriched
    
    def get_attention_statistics(
        self,
        current_hidden: torch.Tensor,
        compressed_states: List[torch.Tensor],
    ) -> Dict[str, Any]:
        """
        Analyze attention patterns for research purposes.
        
        Returns statistics about:
        - Which previous stems get most attention
        - Attention entropy (focused vs distributed)
        - Average attention per stem
        """
        if not compressed_states:
            return {
                'num_states': 0,
                'total_claims': 0,
                'attention_entropy': 0.0,
                'max_attention_stem': -1,
            }
        
        _, attn_weights = self.forward(
            current_hidden,
            compressed_states,
            return_attention_weights=True,
        )
        
        if attn_weights is None:
            return {}
        
        # attn_weights: [B, num_heads, T, total_claims] or [B, T, total_claims]
        # Average over batch, heads, and sequence positions to get [total_claims]
        if attn_weights.dim() == 4:
            # Multi-head attention: [B, num_heads, T, total_claims]
            avg_weights = attn_weights.mean(dim=(0, 1, 2))  # [total_claims]
        elif attn_weights.dim() == 3:
            # Already averaged: [B, T, total_claims]
            avg_weights = attn_weights.mean(dim=(0, 1))  # [total_claims]
        else:
            # Unexpected shape
            return {
                'num_states': len(compressed_states),
                'error': f'Unexpected attention shape: {attn_weights.shape}',
            }
        
        # Ensure it's 1D
        if avg_weights.dim() == 0:
            # Collapsed to scalar - only 1 claim total
            avg_weights = avg_weights.unsqueeze(0)
        
        # Compute which stem each claim belongs to
        claim_counts = [s.size(1) for s in compressed_states]
        stem_boundaries = torch.cumsum(torch.tensor([0] + claim_counts[:-1]), dim=0)
        
        # Aggregate attention per stem
        stem_attention = []
        for i, count in enumerate(claim_counts):
            start = stem_boundaries[i].item() if i > 0 else 0
            end = start + count
            if avg_weights.numel() > 0:
                stem_attn = avg_weights[start:end].sum().item()
            else:
                stem_attn = 0.0
            stem_attention.append(stem_attn)
        
        # Compute entropy (measure of attention distribution)
        probs = avg_weights + 1e-10
        entropy = -(probs * torch.log(probs)).sum().item()
        
        return {
            'num_states': len(compressed_states),
            'total_claims': sum(claim_counts),
            'attention_per_stem': stem_attention,
            'attention_entropy': entropy,
            'max_attention_stem': int(torch.tensor(stem_attention).argmax()),
            'avg_claims_per_stem': sum(claim_counts) / len(claim_counts),
        }


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for compressed states.
    
    This helps the attention bridge understand temporal ordering
    of compressed states (which stem came before which).
    """
    
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        Args:
            x: [B, seq_len, d_model]
            start_pos: Starting position index (for compressed states)
        
        Returns:
            x + positional encoding
        """
        seq_len = x.size(1)
        # Ensure we don't go beyond max_len
        end_pos = min(start_pos + seq_len, self.pe.size(0))
        actual_len = end_pos - start_pos
        
        # Slice positional encoding
        pos_enc = self.pe[start_pos:end_pos, :].unsqueeze(0)  # [1, actual_len, d_model]
        
        # If we need more positions than available, tile or truncate
        if actual_len < seq_len:
            # Pad with last encoding
            padding = pos_enc[:, -1:, :].expand(-1, seq_len - actual_len, -1)
            pos_enc = torch.cat([pos_enc, padding], dim=1)
        
        return x + pos_enc.to(x.device)
