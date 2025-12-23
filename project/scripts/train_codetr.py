# %%
# ======================================================================================
# 👑 Co-DETR (Swin-Large): 현존 최강 SOTA 모델 학습 (Fix AttributeError)
# ======================================================================================

import os
import sys
from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.utils import register_all_modules

# --------------------------------------------------------------------------------------
# 1. 경로 설정 (중복 Import 제거)
# --------------------------------------------------------------------------------------
import os
mmdet_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../baseline/mmdetection"))
sys.path.append(mmdet_root)
sys.path.append(os.path.join(mmdet_root, "projects/CO-DETR"))

# --------------------------------------------------------------------------------------
# 2. 기본 설정
# --------------------------------------------------------------------------------------
root = "../dataset/"
train_ann = "train.json"
test_ann  = "test.json"
classes = ("General trash", "Paper", "Paper pack", "Metal", "Glass",
           "Plastic", "Styrofoam", "Plastic bag", "Battery", "Clothing")

# --------------------------------------------------------------------------------------
# 3. Config 로드
# --------------------------------------------------------------------------------------
config_file = os.path.join(mmdet_root, "projects/CO-DETR/configs/codino/co_dino_5scale_swin_l_16xb1_16e_o365tococo.py")

if not os.path.exists(config_file):
    raise FileNotFoundError(f"Config 파일을 찾을 수 없습니다: {config_file}")

# Config 로드
cfg = Config.fromfile(config_file)

register_all_modules(init_default_scope=True)
cfg.default_scope = "mmdet"

# --------------------------------------------------------------------------------------
# 4. 클래스 수 수정 (리스트 형태 대응 코드 추가)
# --------------------------------------------------------------------------------------
num_classes = len(classes)

# 1) Query Head (Main Head)
cfg.model.query_head.num_classes = num_classes

# 2) ROI Heads (Co-DETR의 보조 헤드들)
if isinstance(cfg.model.roi_head, list):
    for head in cfg.model.roi_head:
        head.bbox_head.num_classes = num_classes
else:
    cfg.model.roi_head.bbox_head.num_classes = num_classes

# 3) BBox Head (YOLOX 등 추가 보조 헤드) - ✨ [여기서 에러 났던 부분 수정!] ✨
if hasattr(cfg.model, 'bbox_head'):
    if isinstance(cfg.model.bbox_head, list):
        # 리스트라면 하나씩 꺼내서 수정
        for head in cfg.model.bbox_head:
            head.num_classes = num_classes
    else:
        # 단일 객체라면 바로 수정
        cfg.model.bbox_head.num_classes = num_classes

# --------------------------------------------------------------------------------------
# 5. 메모리 최적화 (V100 32GB 생존 세팅)
# --------------------------------------------------------------------------------------
cfg.train_dataloader.batch_size = 1
cfg.train_dataloader.num_workers = 4

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoiceResize',
        # V100 메모리 보호 (터지면 1024 -> 800으로 줄이세요)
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

# Test Pipeline
cfg.test_dataloader.dataset.pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]
cfg.test_dataloader.dataset.ann_file = test_ann
cfg.test_dataloader.dataset.data_root = root
cfg.test_dataloader.dataset.data_prefix = dict(img="")
cfg.test_dataloader.dataset.metainfo = dict(classes=classes)

# Validation 끄기
cfg.val_dataloader = None
cfg.val_evaluator = None
cfg.val_cfg = None
cfg.train_cfg.val_interval = 0
cfg.test_evaluator.ann_file = os.path.join(root, test_ann)

# --------------------------------------------------------------------------------------
# 6. 학습 설정
# --------------------------------------------------------------------------------------
# Objects365 Pretrained Weight
cfg.load_from = 'https://download.openmmlab.com/mmdetection/v3.0/codetr/co_dino_5scale_swin_large_16e_o365tococo-614254c9.pth'
# Optimizer
cfg.optim_wrapper.optimizer.lr = 1e-4
cfg.train_cfg.max_epochs = 12

# AMP (필수)
cfg.optim_wrapper.type = 'AmpOptimWrapper'
cfg.optim_wrapper.loss_scale = 'dynamic'

# 저장 경로
cfg.work_dir = "./work_dirs/codetr_swin_l_1024_o365"
cfg.visualizer.vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='WandbVisBackend', init_kwargs=dict(project='trash-detection', name='CoDETR-SwinL-O365'))
]

print(f"✅ 설정 완료! (AttributeError 수정됨)\n👉 Config: {config_file}\n👉 Save Dir: {cfg.work_dir}")



# %%
# ======================================================================================
# 🚑 [Emergency Patch] AMP NMS Error Fix (Safe Version)
# ======================================================================================
import torch
import mmdet.models.dense_heads.rpn_head as rpn_head_module
from mmcv.ops import batched_nms as original_batched_nms

# 1. 안전한 Wrapper 함수 정의 (입력을 무조건 float32로 변환)
def _safe_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
    # 에러 방지를 위해 강제로 float32로 캐스팅 (Half -> Float)
    if boxes.dtype != torch.float32:
        boxes = boxes.float()
    if scores.dtype != torch.float32:
        scores = scores.float()
    
    # 원래 함수 실행
    return original_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic)

# 2. 에러가 발생했던 RPNHead 모듈의 함수를 직접 교체 (Monkey Patch)
# 라이브러리 전체를 건드리지 않고, 사용하는 곳만 바꿉니다.
rpn_head_module.batched_nms = _safe_batched_nms

print("✅ RPNHead NMS 함수 패치 완료! (AttributeError 해결됨)")
print("이제 학습을 다시 시작하세요.")

# %%
# 학습 시작
runner = Runner.from_cfg(cfg)
runner.train()


