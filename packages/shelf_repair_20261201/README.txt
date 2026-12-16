Two-shelf YOLO repair candidate — 2026-12-01
旧YOLO与旧分类器未覆盖；新训练只涉及辅助分类分支。测试图不用于训练。
离线报告：repair_report.html
100服务器：/opt/shared_assets/ligl/yolo_shelf_repair_20261201

运行（在合法GPU预约环境中，GPU编号以预约环境为准）：
/home/liguanli/wrist104_20261109/runtime/venv/bin/python shelf_repair.py --source INPUT.png --regions REGIONS.json --rotation 180 --device 0 --enable-recovery --recovery-weight /opt/shared_assets/ligl/yolo_shelf_repair_20261201/efficientnet_b0_shelf_lowres_104sku_20261201_candidate.pth --output RESULT.json

REGIONS.json格式沿用 /opt/shared_assets/ligl/yolo_two_shelves_20261201/regions.json；坐标对应转正后的整图。该文件只给货架范围，不给SKU位置或答案。
默认不加 --enable-recovery 时，只做原框的保守裁图纠错；加此开关启用经本轮回归测试的分块补框候选。
双分类器一致、裁图一致和模型分数都不是正确率保证。新补框仅允许高度至少为宽度1.5倍、距整张裁图边界至少3像素的完整细长框；不适用于所有商品形状。
旧已知商品回归：154张/2369个已标注目标，正确数、错认、漏检、误报保持原水平；并非所有未知场景保证。
本图API辅助诊断43件子集：17正确/5错认/21漏检 → 19正确/4错认/20漏检。不是整张图的准确率，亦非人工金标准。
目前仍不是正式零漏检版本；未上传或替换101部署。分块复查增大耗时，延迟尚需稳定态测试。
