import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------
# 1️⃣ Multi-Head Attention ক্লাস
# -------------------------------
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

    def forward(self, x):
        batch_size, seq_len, embed_dim = x.size()

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, V)

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        out = self.out(out)
        return out


# -----------------------------------
# 2️⃣ Feed Forward Network (FFN) ক্লাস
# -----------------------------------
class FeedForward(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.linear1 = nn.Linear(embed_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x):
        # GELU বা ReLU activation ব্যবহার করা হয়
        return self.linear2(F.relu(self.linear1(x)))


# -----------------------------------
# 3️⃣ Transformer Encoder Block ক্লাস
# -----------------------------------
class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_hidden_dim):
        super().__init__()
        self.mha = MultiHeadAttention(embed_dim, num_heads)
        self.ffn = FeedForward(embed_dim, ff_hidden_dim)

        # দুটি Layer Normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # Dropout (optional, training stability এর জন্য)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # ----------------------------
        # 1️⃣ Multi-Head Attention অংশ
        # ----------------------------
        attn_output = self.mha(x)

        # Residual Connection + LayerNorm
        x = self.norm1(x + self.dropout(attn_output))

        # ----------------------------
        # 2️⃣ Feed Forward অংশ
        # ----------------------------
        ffn_output = self.ffn(x)

        # Residual Connection + LayerNorm
        x = self.norm2(x + self.dropout(ffn_output))

        return x


# ----------------------------
# 4️⃣ Demo Run
# ----------------------------
x = torch.randn(1, 4, 8)  # [batch_size, seq_len, embed_dim]
encoder = TransformerEncoderBlock(embed_dim=8, num_heads=2, ff_hidden_dim=16)
out = encoder(x)

print("Encoder output shape:", out.shape)
