from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import DeformConv2d
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import torchvision.models.detection.roi_heads as roi_heads_mod


class CoordinateAttention(nn.Module):
    """Directional X/Y Coordinate Attention (Hou et al. / TS-YOLO) for small canopy organs."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(min(8, mid), mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x):
        _, _, h, w = x.shape
        x_h = F.adaptive_avg_pool2d(x, (h, 1))
        x_w = F.adaptive_avg_pool2d(x, (1, w)).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.gn(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w


class DeformableCoordFPNBlock(nn.Module):
    """Deformable 3x3 spatial refinement + Coordinate Attention with zero-init residual gate."""

    def __init__(self, channels=256):
        super().__init__()
        self.offset_conv = nn.Conv2d(channels, 2 * 3 * 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

        self.deform_conv = DeformConv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn = nn.GroupNorm(32, channels)
        self.act = nn.SiLU(inplace=True)
        self.coord_attn = CoordinateAttention(channels, reduction=16)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # Clamp offsets so deformable sampling stays spatially well-behaved
        offsets = torch.tanh(self.offset_conv(x)) * 4.0
        out = self.act(self.gn(self.deform_conv(x, offsets)))
        out = self.coord_attn(out)
        return x + self.gamma * out


class AttentionDeformableFPN(nn.Module):
    """Wraps a torchvision FPN to apply Deformable + Coordinate Attention refinement per pyramid level."""

    def __init__(self, base_fpn, out_channels=256):
        super().__init__()
        self.base_fpn = base_fpn
        self.refine = nn.ModuleDict({
            "0": DeformableCoordFPNBlock(out_channels),
            "1": DeformableCoordFPNBlock(out_channels),
            "2": DeformableCoordFPNBlock(out_channels),
            "3": DeformableCoordFPNBlock(out_channels),
        })
        self.pool_attn = CoordinateAttention(out_channels, reduction=16)

    def forward(self, x):
        feats = self.base_fpn(x)
        out = OrderedDict()
        for k, v in feats.items():
            if k in self.refine:
                out[k] = self.refine[k](v)
            elif k == "pool":
                out[k] = self.pool_attn(v)
            else:
                out[k] = v
        return out


class ClassBalancedFocalLoss:
    """Drop-in replacement for torchvision fastrcnn_loss using class-balanced Focal classification loss."""

    def __init__(self, class_weights, gamma=1.5):
        self.class_weights = class_weights
        self.gamma = gamma

    def __call__(self, class_logits, box_regression, labels, regression_targets):
        labels = torch.cat(labels, dim=0)
        regression_targets = torch.cat(regression_targets, dim=0)

        weights = self.class_weights.to(class_logits.device, dtype=class_logits.dtype)
        ce_loss = F.cross_entropy(class_logits, labels, weight=weights, reduction="none")
        pt = torch.exp(-F.cross_entropy(class_logits, labels, reduction="none")).clamp(min=1e-6, max=1.0)
        focal_loss = (((1.0 - pt) ** self.gamma) * ce_loss).mean()

        sampled_pos_inds_subset = torch.where(labels > 0)[0]
        labels_pos = labels[sampled_pos_inds_subset]
        n_rois = class_logits.shape[0]
        box_regression = box_regression.reshape(n_rois, box_regression.size(-1) // 4, 4)

        box_loss = F.smooth_l1_loss(
            box_regression[sampled_pos_inds_subset, labels_pos],
            regression_targets[sampled_pos_inds_subset],
            beta=1 / 9,
            reduction="sum",
        )
        box_loss = box_loss / labels.numel()
        return focal_loss, box_loss


def activate_focal_fastrcnn_loss(class_weights, gamma=1.5):
    """Installs ClassBalancedFocalLoss into torchvision's roi_heads module for training."""
    roi_heads_mod.fastrcnn_loss = ClassBalancedFocalLoss(class_weights=class_weights, gamma=gamma)


def get_instance_segmentation_model(num_classes=7):
    """Original baseline Mask R-CNN ResNet-50-FPN factory (preserved for baseline checkpoint loading)."""
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model


def get_attention_deformable_maskrcnn(num_classes=7, pretrained=True):
    """
    Model 1 (Baseline Upgrade): Attention-Deformable Mask R-CNN.
    - ResNet-50-FPN with all 5 backbone stages trainable
    - Deformable Conv + Coordinate Attention refinement on FPN pyramid levels
    - Small-organ-friendly FPN anchor generator (16px..256px, preserving 3 aspect ratios)
    """
    weights = "DEFAULT" if pretrained else None
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=weights,
        trainable_backbone_layers=5,
        box_detections_per_img=150,
        rpn_post_nms_top_n_train=2000,
        rpn_post_nms_top_n_test=1000,
    )

    # Inject Deformable + Coordinate Attention refinement on FPN outputs
    model.backbone.fpn = AttentionDeformableFPN(model.backbone.fpn, out_channels=256)

    # Tune RPN anchors down to 16px for tiny buds & flowers while keeping 3 ratios per level
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def configure_input_size(model, target_size):
    """
    Pins torchvision's internal GeneralizedRCNNTransform to the dataset resolution so the network
    really sees `target_size` (W, H). By default torchvision rescales every image to min_size=800 /
    max_size=1333, which would silently override the common input size used for the model comparison.
    """
    w, h = int(target_size[0]), int(target_size[1])
    model.transform.min_size = (min(w, h),)
    model.transform.max_size = max(w, h)
    return model
