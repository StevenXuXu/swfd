import torch.nn as nn


class LogitLoss(nn.Module):
    def __init__(self, ):
        super(LogitLoss, self).__init__()

    def forward(self, logits, labels):
        real = logits.gather(1,labels.unsqueeze(1)).squeeze(1)  # 得到真实标签的logit
        logit_dists = ( -1 * real)  # 真实标签的logit越小，损失越大
        loss = logit_dists.mean()
        return loss