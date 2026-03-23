from lib.kits.basic import *

from detectron2.config import LazyConfig
from .utils_detectron2 import DefaultPredictor_Lazy


def build_detector(batch_size, max_img_size, device, cpu_lite=False, timeout_s=0):
    if cpu_lite:
        max_img_size = min(max_img_size, 384)
        batch_size = min(batch_size, 1)

    cfg_path = Path(__file__).parent / 'cascade_mask_rcnn_vitdet_h_75ep.py'
    detectron2_cfg = LazyConfig.load(str(cfg_path))
    detectron2_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"

    # Respect the requested inference resolution during detectron2 mapper preprocessing.
    resize_aug = detectron2_cfg.dataloader.test.mapper.augmentations[0]
    resize_aug.short_edge_length = (max_img_size, max_img_size)
    resize_aug.max_size = max_img_size

    for i in range(3):
        detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.50 if cpu_lite else 0.25

    if cpu_lite:
        detectron2_cfg.model.proposal_generator.pre_nms_topk = (200, 100)
        detectron2_cfg.model.proposal_generator.post_nms_topk = (100, 50)

    detector = DefaultPredictor_Lazy(
            cfg          = detectron2_cfg,
            batch_size   = batch_size,
            max_img_size = max_img_size,
            device       = device,
            timeout_s    = timeout_s,
        )
    return detector