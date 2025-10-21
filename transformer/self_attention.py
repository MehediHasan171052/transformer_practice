import torch
import torch.nn.functional as F

# ইনপুট টেনসর তৈরি করা
x = torch.randn(1, 4, 8)
embed_dim = 8

# Query, Key, Value তৈরি করা
Q = torch.randn(embed_dim, embed_dim)
K = torch.randn(embed_dim, embed_dim)
V = torch.randn(embed_dim, embed_dim)


# ইনপুট থেকে Q, K, V নির্ণয় করা
queries = x @ Q
keys = x @ K
values = x @ V


# Attention score বের করা (QK^T)
# প্রতিটি token এর জন্য অন্য token এর সাথে মিল বের করা হয়
scores = torch.matmul(queries, keys.transpose(-2, -1))

# Scale করা (√dk দিয়ে ভাগ)
dk = queries.size(-1)   # এখানে dk = 8
scaled_scores = scores / torch.sqrt(torch.tensor(dk, dtype=torch.float32))

# Softmax করে attention weight বের করা
attention_weights = F.softmax(scaled_scores, dim=-1)

# Weighted sum করে Output বের করা
output = torch.matmul(attention_weights, values)
print("Attention Weights:\n", attention_weights)
print("\nOutput of Self-Attention:\n", output)
