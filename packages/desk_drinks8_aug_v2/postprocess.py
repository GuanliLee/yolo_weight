"""Class-aware duplicate suppression for YOLO26 end-to-end predictions."""
from torchvision.ops import batched_nms

def suppress_duplicates(result, iou=0.60):
    """Keep masks and boxes aligned, suppressing only overlapping same-class boxes."""
    if result.boxes is None or len(result.boxes)<2:
        return result
    boxes=result.boxes
    keep=batched_nms(boxes.xyxy.float(),boxes.conf.float(),boxes.cls.long(),iou)
    return result[keep]
