REAL + ISAAC YOLO26m104 candidate,2026-11-24

Weight: yolo26m_isaac_real_104sku_20261124_best.pt

Example:
yolo predict model=yolo26m_isaac_real_104sku_20261124_best.pt source=/absolute/images imgsz=1280 conf=0.25 iou=0.45 rect=False end2end=False max_det=200 device=0

104 class IDs remain unchanged. New real wide-head images cover24 classes, not all104. Other classes use the existing104-class replay set. Real episodes are split as8 train,1 validation,1 test; no neighboring frames cross episode splits. Training combines400 original real images,400 derived shelf crops,870 original simulation images and3068 old images, weighted sampling. API annotations use gpt-6.1-sol and assistant visual review; training-only image boxes are propagated by two independent keyframes and strict feature-geometry consensus. These labels are not human gold.

Validation and held-out scoring: clear frontmost pairs in main shelf TOP3 rows only for real/sim wide images, not adjacent shelves, fourth row or deeply occluded stock. Old104-class evaluation uses the unchanged full-image validation set separately at960. New real and simulation evaluation at1280, conf.25, matchIoU.5. Precision counts wrong SKU and unmatched extra predictions; recall requires exact SKU and matched position.

The2 user-provided images were used only AFTER model selection for testing. They were never training or validation images; decoded-pixel checks against all500 new real images found no exact duplicate. No API/teacher is required at inference.

Selection used real validation improvement with hard simulation overall correct/precision/FP and old overall correct/FP gates against simulationV1. Per-SKU regressions and independent tests must still be reviewed; overall retention does not mean every SKU is unchanged. Test results are not selection criteria.

Original generic104 and simulationV1 weights were not overwritten. Source/backups/hashes are in MODEL_PROVENANCE.json. This is an additive candidate, not automatic production activation.
