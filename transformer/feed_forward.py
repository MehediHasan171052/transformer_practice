import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


# উদাহরণ
x = torch.randn(2, 5, 512)  # batch=2, seq_len=5, embedding_dim=512
ffn = FeedForward()
output = ffn(x)

print(output.shape)  # আউটপুট: torch.Size([2, 5, 512])

