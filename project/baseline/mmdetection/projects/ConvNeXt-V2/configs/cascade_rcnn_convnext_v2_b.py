# =========================================================
# Cascade R-CNN + ConvNeXt V2 Base (Final Complete Version)
# =========================================================

# 1. 기본 Cascade R-CNN 설정 상속
_base_ = [
    '../../../configs/cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco.py',
]

# 2. MMPretrain 임포트 (ConvNeXt V2 백본 사용을 위해 필수)
custom_imports = dict(imports=['mmpretrain.models'], allow_failed_imports=False)

# 3. 모델 설정
model = dict(
    backbone=dict(
        _delete_=True,
        type='mmpretrain.ConvNeXt', # MMPretrain의 ConvNeXt 클래스 사용
        arch='base',
        out_indices=[0, 1, 2, 3],
        drop_path_rate=0.4,
        layer_scale_init_value=0.0,
        gap_before_final_norm=False,
        use_grn=True,  # 🚨 [핵심] V2 기능(Global Response Normalization) 활성화
        init_cfg=dict(
            type='Pretrained',
            # V2 Base FCMAE Pretrained Weight (가려진 물체 탐지에 강함)
            checkpoint='https://download.openmmlab.com/mmclassification/v0/convnext-v2/convnext-v2-base_3rdparty-fcmae_in1k_20230104-8a798eaf.pth',
            prefix='backbone.'
        )
    ),
    neck=dict(
        type='FPN',
        in_channels=[128, 256, 512, 1024], # ConvNeXt V2 Base 채널 수
        out_channels=256,
        num_outs=5
    ),
    roi_head=dict(
        bbox_head=[
            dict(
                type='Shared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=10, # 클래스 10개로 수정
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.1, 0.1, 0.2, 0.2]),
                reg_class_agnostic=True,
                loss_cls=dict(
                    type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0)),
            dict(
                type='Shared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=10,
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.05, 0.05, 0.1, 0.1]),
                reg_class_agnostic=True,
                loss_cls=dict(
                    type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0)),
            dict(
                type='Shared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=10,
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.033, 0.033, 0.067, 0.067]),
                reg_class_agnostic=True,
                loss_cls=dict(
                    type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0))
        ]
    )
)

# 4. 데이터셋 설정
dataset_type = 'CocoDataset'
data_root = '../../dataset/'

# 클래스 정의
classes = ("General trash", "Paper", "Paper pack", "Metal", "Glass",
           "Plastic", "Styrofoam", "Plastic bag", "Battery", "Clothing")

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True), # 1024 해상도
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')
    )
]

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='train.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        metainfo=dict(classes=classes)
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='train.json', # Validation용 (여기서는 train.json 재사용)
        data_prefix=dict(img=''),
        test_mode=True,
        pipeline=test_pipeline,
        metainfo=dict(classes=classes)
    )
)

test_dataloader = val_dataloader

# 5. Evaluator 설정
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'train.json',
    metric='bbox',
    format_only=False,
    classwise=True
)
test_evaluator = val_evaluator

# 6. 최적화 설정 (AdamW + Layer-wise Decay)
optim_wrapper = dict(
    _delete_=True,
    type='AmpOptimWrapper', # Mixed Precision (메모리 절약)
    optimizer=dict(
        type='AdamW',
        lr=0.0001,
        weight_decay=0.05
        # 🚨 [수정 완료] momentum 인자 제거됨 (AdamW는 momentum 불필요)
    ),
    constructor='LearningRateDecayOptimizerConstructor',
    paramwise_cfg={
        'decay_rate': 0.95,
        'decay_type': 'layer_wise',
        'num_layers': 12
    },
    clip_grad=dict(max_norm=35, norm_type=2)
)

# 7. 학습 설정
train_cfg = dict(
    type='EpochBasedTrainLoop', 
    max_epochs=12, 
    val_interval=1
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 8. Learning Rate Scheduler
param_scheduler = [
    dict(
        type='LinearLR', 
        start_factor=0.001, 
        by_epoch=False, 
        begin=0, 
        end=500
    ),
    dict(
        type='MultiStepLR', 
        begin=0, 
        end=12, 
        by_epoch=True, 
        milestones=[8, 11], 
        gamma=0.1
    )
]

# 9. 로깅 및 시각화 설정 (WandB 추가됨)
default_scope = 'mmdet'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook')
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

# 🚨 [추가됨] WandB + Local 로그 동시 저장
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='WandbVisBackend', 
         init_kwargs=dict(
             project='waste-detection',    # WandB 프로젝트 이름 (필요시 수정)
             name='convnext-v2-cascade-base', # 실험 이름
             # entity='your-team-name'     # 팀 계정이면 주석 해제 후 입력
         )
    )
]

visualizer = dict(
    type='DetLocalVisualizer', 
    vis_backends=vis_backends, 
    name='visualizer'
)

log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False