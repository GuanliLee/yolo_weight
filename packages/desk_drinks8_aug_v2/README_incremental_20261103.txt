桌面 8 类增量权重放置说明（2026-11-03）

服务器：ligl@INTERNAL_HOST
权重路径：
/srv/projects/shared/yolo_weight/yolo26l_desk_drinks8_incremental_20261103_best.pt

来源：
LOCAL_HOME\Documents\Codex\2026-11-03\zhe\outputs\yolo26l_desk_drinks8_incremental_20261103_best.pt

用途：桌面 8 类 SKU 实例分割增量版。按来源交付说明，保持原 8 类顺序，东方树叶=4，怡宝=7。

调用方法（在已安装 ultralytics 的 YOLO 环境中）：
python /srv/projects/shared/yolo_weight/desk_drinks8_aug_v2/infer.py /path/to/images --weights /srv/projects/shared/yolo_weight/yolo26l_desk_drinks8_incremental_20261103_best.pt --device 0 --output /tmp/desk_drinks8_incremental_20261103

沿用对应文件夹的类别表及同类去重后处理。默认参数：imgsz=960，conf=0.25，rect=False，retina_masks=True，同类去重 IoU=0.60。
必须传入上面的 --weights 参数来选择本次新增权重。
本次为文件上传，未改动原权重、默认脚本或运行中的服务；未在目标服务器运行推理。
文件大小：63,549,009 字节。
