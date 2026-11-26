from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator


def build_faster_rcnn(num_foreground_classes, min_size=512, max_size=1024):
    """
    Constrói Faster R-CNN (ResNet-50 FPN v2) adaptado para radiologia.
    num_foreground_classes: número de patologias (sem contar a classe 0 = background).
    """
    model = fasterrcnn_resnet50_fpn_v2(
        weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
        min_size=min_size,
        max_size=max_size,
    )

    # Âncoras multi-escala (incluindo 16x16 para microcalcificações e nódulos pequenos)
    anchor_sizes = ((16,), (32,), (64,), (128,), (256,))
    aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=anchor_sizes, aspect_ratios=aspect_ratios
    )

    # Substitui o preditor final (+1 para classe 0 = background)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, num_foreground_classes + 1
    )
    return model
