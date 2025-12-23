# %%
# ======================================================================================
# 👑 Co-DETR (Swin-Large): Pseudo-Labeling Fine-Tuning (FINAL FIX - GUARANTEED)
# ======================================================================================

import os
import sys
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.utils import register_all_modules

# --------------------------------------------------------------------------------------
# 🚑 [CRITICAL FIX] Monkey-patch bbox_overlaps at ALL import locations
# --------------------------------------------------------------------------------------
print("=" * 80)
print("🔧 Applying AMP dtype fixes...")
print("=" * 80)

# Fix 1: Import and wrap the original function
from mmdet.structures.bbox.bbox_overlaps import bbox_overlaps as _original_bbox_overlaps

def _safe_bbox_overlaps(bboxes1, bboxes2, mode='iou', is_aligned=False, eps=1e-6):
    """Force float32 to prevent AMP dtype mismatch"""
    if isinstance(bboxes1, torch.Tensor):
        bboxes1 = bboxes1.float()
    if isinstance(bboxes2, torch.Tensor):
        bboxes2 = bboxes2.float()
    result = _original_bbox_overlaps(bboxes1, bboxes2, mode, is_aligned, eps)
    return result.float() if isinstance(result, torch.Tensor) else result

# Fix 2: Patch at module level
import mmdet.structures.bbox.bbox_overlaps as bbox_overlaps_module
import mmdet.structures.bbox as bbox_module
import sys

# Replace in the module's namespace
sys.modules['mmdet.structures.bbox.bbox_overlaps'].bbox_overlaps = _safe_bbox_overlaps
bbox_module.bbox_overlaps = _safe_bbox_overlaps

# Fix 3: Patch in dense_heads (where it's actually used)
import mmdet.models.dense_heads.detr_head as detr_head_module
detr_head_module.bbox_overlaps = _safe_bbox_overlaps

print("✅ bbox_overlaps patched at all import locations")

# Fix 4: RPN batched_nms
import mmdet.models.dense_heads.rpn_head as rpn_head_module
from mmcv.ops import batched_nms as original_batched_nms

def _safe_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
    if boxes.dtype != torch.float32:
        boxes = boxes.float()
    if scores.dtype != torch.float32:
        scores = scores.float()
    return original_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic)

rpn_head_module.batched_nms = _safe_batched_nms
print("✅ batched_nms patched")
print("=" * 80)

# --------------------------------------------------------------------------------------
# 1. Path Setup
# --------------------------------------------------------------------------------------
import os
mmdet_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../baseline/mmdetection"))
sys.path.append(mmdet_root)
sys.path.append(os.path.join(mmdet_root, "projects/CO-DETR"))

# --------------------------------------------------------------------------------------
# 2. Basic Setup
# --------------------------------------------------------------------------------------
root = "../dataset/"
train_ann = "train_pseudo.json"
test_ann  = "test.json"
classes = ("General trash", "Paper", "Paper pack", "Metal", "Glass",
           "Plastic", "Styrofoam", "Plastic bag", "Battery", "Clothing")

# --------------------------------------------------------------------------------------
# 3. Load Config
# --------------------------------------------------------------------------------------
config_file = os.path.join(mmdet_root, "projects/CO-DETR/configs/codino/co_dino_5scale_swin_l_16xb1_16e_o365tococo.py")

if not os.path.exists(config_file):
    raise FileNotFoundError(f"Config file not found: {config_file}")

cfg = Config.fromfile(config_file)

register_all_modules(init_default_scope=True)
cfg.default_scope = "mmdet"

# --------------------------------------------------------------------------------------
# 4. Modify Num Classes
# --------------------------------------------------------------------------------------
num_classes = len(classes)

# Query Head
cfg.model.query_head.num_classes = num_classes

# ROI Heads
if isinstance(cfg.model.roi_head, list):
    for head in cfg.model.roi_head:
        head.bbox_head.num_classes = num_classes
else:
    cfg.model.roi_head.bbox_head.num_classes = num_classes

# BBox Head
if hasattr(cfg.model, 'bbox_head'):
    if isinstance(cfg.model.bbox_head, list):
        for head in cfg.model.bbox_head:
            head.num_classes = num_classes
    else:
        cfg.model.bbox_head.num_classes = num_classes

# --------------------------------------------------------------------------------------
# 5. Data Pipeline & Optimization
# --------------------------------------------------------------------------------------
cfg.train_dataloader.batch_size = 1
cfg.train_dataloader.num_workers = 4

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoiceResize',
        scales=[(480, 1024), (512, 1024), (544, 1024), (576, 1024),
                (608, 1024), (640, 1024), (672, 1024), (704, 1024),
                (736, 1024), (768, 1024), (800, 1024), (832, 1024),
                (864, 1024), (896, 1024), (928, 1024), (960, 1024),
                (992, 1024), (1024, 1024)],
        keep_ratio=True
    ),
    dict(type='PackDetInputs')
]

cfg.train_dataloader.dataset.pipeline = train_pipeline
cfg.train_dataloader.dataset.ann_file = train_ann
cfg.train_dataloader.dataset.data_root = root
cfg.train_dataloader.dataset.data_prefix = dict(img="")
cfg.train_dataloader.dataset.metainfo = dict(classes=classes)

# Validation Off
cfg.val_dataloader = None
cfg.val_evaluator = None
cfg.val_cfg = None
cfg.train_cfg.val_interval = 100

# --------------------------------------------------------------------------------------
# 6. Training Configuration
# --------------------------------------------------------------------------------------
cfg.load_from = "/data/ephemeral/home/project/baseline/mmdetection/work_dirs/codetr_swin_l_1024_o365/epoch_12.pth"
cfg.resume = False

cfg.optim_wrapper.optimizer.lr = 1e-5
cfg.train_cfg.max_epochs = 4

cfg.param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=50),
    dict(type='CosineAnnealingLR', T_max=4, by_epoch=True, begin=0, end=4, eta_min=1e-6)
]

# AMP
cfg.optim_wrapper.type = 'AmpOptimWrapper'
cfg.optim_wrapper.loss_scale = 'dynamic'

# Work Dir
cfg.work_dir = "./work_dirs/codetr_swin_l_pseudo_final"
cfg.visualizer.vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='WandbVisBackend', init_kwargs=dict(project='trash-detection', name='CoDETR-Pseudo-Final'))
]

print(f"\n✅ Config Ready!")
print(f"📂 Load: {cfg.load_from}")
print(f"📊 Dataset: {train_ann}")
print(f"💾 Save: {cfg.work_dir}\n")

# %%
# ======================================================================================
# 🚀 Start Training
# ======================================================================================
if __name__ == '__main__':
    runner = Runner.from_cfg(cfg)
    runner.train()