# 商品识别 YOLO 模型

项目面向机器人头部和腕部相机，支持桌面抓取、桌面放置、货架商品定位和 Isaac 仿真。检测模型输出商品框、SKU 类别和置信度。

## 按场景选模型

| 场景 | 推荐模型 | 已验证的结果 |
| --- | --- | --- |
| 桌面抓取和放置 | **104 SKU 桌面放置优化版，2026-12-16** | 198 张图认对 **719/782（91.94%）**，其中放置认对 **328/364（90.11%）** |
| 腕部商品识别 | **104 SKU 腕部 R 版，2026-11-20** | 正样本验证 **1475/1549（95.22%）**，现场 7 帧回放 **448/510（87.84%）** |
| 头部通用识别 | **104 SKU Focus4，2026-11-22** | 单 YOLO **1073/1169（91.79%）**，完整复核方案 **1118/1169（95.64%）** |
| 实拍主货架远景 | **104 SKU 货架复核版，2026-12-01** | 主货架前三层前排商品认对 **445/480（92.71%）** |
| Isaac 仿真货架 | **104 SKU 实拍与仿真联合训练版，2026-11-24** | 15 张仿真留出图认对 **655/720（90.97%）** |

各行的成绩使用对应场景的评估数据和推理流程。权重类表包含 104 个 SKU，各评估集的实际参测类别数见[模型说明](docs/YOLO_MODELS.md)。

## 获取模型文件

```bash
git lfs install
git clone https://github.com/GuanliLee/yolo_weight.git
cd yolo_weight
git lfs pull
```

在[完整权重索引](docs/WEIGHT_CATALOG.md)查看统一文件名、历史别名、用途和 SHA-256。评估摘要与配套运行文件保存在 `packages/`。支持目录沿用配套脚本所需的文件名。

## 快速验证桌面放置模型

使用带有 PyTorch 的 Python 环境安装已验证的 Ultralytics 版本。以下命令适用于 Bash。先安装 Git LFS，再从仓库根目录运行命令，将 `source` 改成实际待测图片。

```bash
python -m pip install ultralytics==8.4.90

REPO_DIR=.
yolo predict \
  model="${REPO_DIR}/weights/table/yolo26m_table_head_104sku_20261216_place_best.pt" \
  source=/path/to/table_image.jpg \
  imgsz=960 conf=0.10 iou=0.45 rect=False end2end=False \
  agnostic_nms=True max_det=180 device=0 save=True
```

`device=0` 使用环境中的第一张可见 GPU。CPU 验证时使用 `device=cpu`。Ultralytics 会在命令输出中显示预测保存目录。

[查看完整模型清单、其他场景的命令和评估说明](docs/YOLO_MODELS.md)

[桌面放置版逐 SKU 复测表](evaluation/table_place_20261216_per_sku.csv) · [扩充测试逐 SKU 表](evaluation/table_extra_20261216_per_sku.csv)
