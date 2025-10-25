import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------
# Multi-Head Attention
# ----------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.Wq = nn.Linear(embed_dim, embed_dim)
        self.Wk = nn.Linear(embed_dim, embed_dim)
        self.Wv = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value, mask=None):
        batch_size, seq_len, embed_dim = query.size()

        Q = self.Wq(query)
        K = self.Wk(key)
        V = self.Wv(value)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, V)

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        return self.out(out)

# ----------------------------------------
# Feed Forward Network
# ----------------------------------------
class FeedForward(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.linear1 = nn.Linear(embed_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))

# ----------------------------------------
# Encoder Block
# ----------------------------------------
class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_hidden_dim):
        super().__init__()
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.ffn = FeedForward(embed_dim, ff_hidden_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        attn_output = self.mha(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x

# ----------------------------------------
# Decoder Block
# ----------------------------------------
class TransformerDecoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_hidden_dim):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads)
        self.ffn = FeedForward(embed_dim, ff_hidden_dim)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, enc_output, tgt_mask=None):
        # 1️⃣ Masked Self-Attention
        self_attn_output = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout(self_attn_output))

        # 2️⃣ Encoder–Decoder Attention
        cross_attn_output = self.cross_attn(x, enc_output, enc_output)
        x = self.norm2(x + self.dropout(cross_attn_output))

        # 3️⃣ Feed Forward
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x

# ----------------------------------------
# Encoder + Decoder (Full Transformer)
# ----------------------------------------
class Transformer(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_hidden_dim):
        super().__init__()
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, ff_hidden_dim)
            for _ in range(num_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(embed_dim, num_heads, ff_hidden_dim)
            for _ in range(num_layers)
        ])

    def forward(self, src, tgt, tgt_mask=None):
        # Encoder
        for layer in self.encoder_layers:
            src = layer(src)
        enc_output = src

        # Decoder
        for layer in self.decoder_layers:
            tgt = layer(tgt, enc_output, tgt_mask)
        return tgt

# ----------------------------------------
# Demo Run
# ----------------------------------------
src = torch.randn(1, 5, 8)   # Input sequence (encoder)
tgt = torch.randn(1, 4, 8)   # Target sequence (decoder)

transformer = Transformer(num_layers=2, embed_dim=8, num_heads=2, ff_hidden_dim=16)
out = transformer(src, tgt)

print("Transformer Output Shape:", out)
