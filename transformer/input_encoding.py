import torch
import torch.nn as nn


token_ids = torch.tensor([1, 2, 3])

vocab_size = 10
embedding_dim = 4
embedding =nn.Embedding(vocab_size, embedding_dim)

embedded = embedding(token_ids)
print(embedded)