import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class OAMILNet(nn.Module):
    """
    Object-Aware Multiple Instance Learning (OA-MIL) para imagens de alta resolução (ex.: 1024x1024).
    - Grade espacial H' x W' (stride 32 -> 32x32 = 1024 instâncias em 1024x1024).
    - Gated Attention por classe (Object-Aware Attention).
    - Agregação bag-level ponderada por atenção.
    """

    def __init__(self, num_classes: int, feat_dim: int = 512, att_hidden_dim: int = 256):
        super().__init__()
        self.num_classes = num_classes
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])  # [B, 2048, H', W']
        self.proj = nn.Conv2d(2048, feat_dim, kernel_size=1)

        # Predição no nível de instância (object-level logits)
        self.instance_classifier = nn.Linear(feat_dim, num_classes)

        # Gated Attention por classe
        self.att_V = nn.Linear(feat_dim, att_hidden_dim)
        self.att_U = nn.Linear(feat_dim, att_hidden_dim)
        self.att_weights = nn.Linear(att_hidden_dim, num_classes)

    def forward(self, x: torch.Tensor):
        feat_map = F.relu(self.proj(self.encoder(x)))  # [B, D, H', W']
        b, _, h_grid, w_grid = feat_map.shape

        instances = feat_map.flatten(2).transpose(1, 2)  # [B, N, D], N = H' * W'
        inst_logits = self.instance_classifier(instances)  # [B, N, C]

        gated = torch.tanh(self.att_V(instances)) * torch.sigmoid(self.att_U(instances))
        att_scores = F.softmax(self.att_weights(gated), dim=1)  # [B, N, C]

        bag_logits = torch.sum(att_scores * inst_logits, dim=1)  # [B, C]
        return bag_logits, inst_logits, att_scores, (h_grid, w_grid)