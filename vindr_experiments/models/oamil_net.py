import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class OAMILNet(nn.Module):
    """
    Arquitetura Object-Aware Multiple Instance Learning (OA-MIL):
    1. Extrai mapa espacial de instâncias (grade H' x W' como proposals).
    2. Módulo Object-Aware Attention pondera instâncias discriminativas por classe.
    3. Agrega scores das instâncias para predição no nível da imagem (bag-level).
    """

    def __init__(self, num_classes, feat_dim=512):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])  # [B, 2048, H', W']
        self.proj = nn.Conv2d(2048, feat_dim, kernel_size=1)

        # Classificador no nível de instância (object-level logits)
        self.instance_classifier = nn.Linear(feat_dim, num_classes)

        # Gated Attention por classe (Object-Aware Attention)
        self.att_V = nn.Linear(feat_dim, 256)
        self.att_U = nn.Linear(feat_dim, 256)
        self.att_weights = nn.Linear(256, num_classes)

    def forward(self, x):
        feat_map = F.relu(self.proj(self.encoder(x)))  # [B, D, H', W']
        instances = feat_map.flatten(2).transpose(1, 2)  # [B, N, D]

        inst_logits = self.instance_classifier(instances)  # [B, N, C]

        gated = torch.tanh(self.att_V(instances)) * torch.sigmoid(self.att_U(instances))
        att_scores = F.softmax(self.att_weights(gated), dim=1)  # [B, N, C]

        bag_logits = torch.sum(att_scores * inst_logits, dim=1)  # [B, C]
        return bag_logits, inst_logits, att_scores


def oamil_loss(bag_logits, inst_logits, att_scores, bag_labels, inst_weight=0.5):
    """
    Função de perda híbrida OA-MIL:
    - loss_bag: BCE no nível da imagem (supervisão fraca).
    - loss_inst: BCE na instância de maior resposta por classe (regularização object-aware).
    """
    loss_bag = F.binary_cross_entropy_with_logits(bag_logits, bag_labels)
    top_inst_logits, _ = torch.max(inst_logits, dim=1)
    loss_inst = F.binary_cross_entropy_with_logits(top_inst_logits, bag_labels)
    return loss_bag + inst_weight * loss_inst
