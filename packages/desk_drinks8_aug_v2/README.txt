8类桌面抓持瓶增强版调用说明

任务：实例分割，输出框和mask。权重为上一级 yolo26l_desk_drinks8_aug_v2_best.pt，脚本自动定位。
必须保留：classes.json、inference_config.json、infer.py、postprocess.py。
默认参数：imgsz=960，rect=False，conf=0.25，iou=0.60，retina_masks=True；同类重复框抑制IoU=0.60。
类别映射只使用此目录classes.json，不能套用71类模型ID。

在本目录运行：
python infer.py /path/to/test.jpg --device 0 --output /tmp/drinks8_result
也支持图片目录、视频；--device cpu可切换CPU。
默认启用postprocess.py中的同类重复框抑制，保持框和mask同步。
输出目录包含可视化JPG、逐图JSON、YOLO分割TXT；JSON中segments为分割轮廓点，不是逐像素二值mask文件。

当前验证环境：ultralytics 8.4.90，torch 2.11.0+cu128，torchvision 0.26.0+cu128。
requirements.txt只锁定Ultralytics；torch/torchvision应使用与目标GPU驱动兼容的一组版本。

训练参数补充：
args.yaml：该次训练的原始Ultralytics配置，计划上限80轮、patience=18；训练日志实际完成38轮，交付权重选自第36轮。
augmentation_and_selection.json：额外在线亮度/对比度、gamma、模糊、噪声、JPEG增强及验证选模规则；这些额外增强不完全包含在args.yaml里。
原训练采用自定义增强和选模逻辑；复训时需配合对应实现、原初始化权重及同一数据划分。
参数中的model/data/save_dir等源机路径需要改成目标机器上的实际路径。
