商品识别与自动行列脚本
版本：2026-11-25 / 默认仅输出前三层

一、这个脚本做什么
输入一张 JPG/PNG 图片，调用现有 YOLO26m＋EfficientNet-B0 模型识别商品，
根据商品框底部自动拟合各排，再从左到右编号。模型、代码均已包含在包内。
不读固定货位表、不调用标注API、不用测试标注猜类别。
按你的要求，默认只返回与标注前三层；第4层（最下面层）及低于第3层的未分配框不列入结果。
--max-rows 3 是默认设置；--max-rows 0 可显式恢复输出所有候选层。
这个设置是在识别之后筛选结果。若希望底层也不参与模型计算，用 --roi 在输入时裁掉底层。

本包采用已冻结的 main_shelf_refined_20261124_v2 权重及策略，不声明是后来模型的最新最优版本。
模型文件复制后核对一致，原模型没有修改、没有重新训练。

二、命令行调用
解压压缩包，在包含 shelf_locator.py 的目录打开终端：

python shelf_locator.py --image "photo.jpg" --output "result" --device auto

--image：输入图片路径，可以是绝对路径。
--output：输出目录，自动创建。
--device：auto 自动选择 CUDA 或 CPU；cpu 强制CPU；0 或 cuda:0 选择当前环境可见的第一个GPU。
--model-dir：默认是脚本旁边的 models 文件夹。可指定已有 V2 模型目录。

图片里有多个货架时，建议只处理主货架的矩形范围（坐标是原图像素）：
python shelf_locator.py --image "photo.jpg" --roi 150 20 540 340 --output "result" --device auto

上面ROI数字只是调用示例，必须按实际图片修改。未指定ROI时，整张图的商品框都会参与分组，
同高度的相邻货架可能混在一起。当前不包含自动识别主货架边框的模型。

三、返回什么
终端标准输出：一个完整JSON对象，可由其他程序直接读取；模型日志写入标准错误。
输出目录：
  result.json：每个检出商品的名称、类别ID、分数、原图框坐标、row/column、位置状态。
  result.csv：同样信息的表格，可用Excel打开，按行列排序。
  annotated.png：仅前三层的彩色排线与编号；右侧列出商品名称与行列。#编号对应JSON/CSV的object_id。

示例字段（实际实拍推理返回的一项）：
{"name":"Coca-Cola","row":1,"column":1,"position_status":"estimated"}

row：从当前画面推断出的最上面一排开始，1起算。
column：这一排检出的商品，从左到右的顺序，1起算。
position_status=estimated：根据几何得到的估计位置，不是已确认的固定货位。
position_status=unconfirmed：分排依据不足，row和column都返回null，保留商品名称和框。
bbox_xyxy：原图坐标[x1,y1,x2,y2]；指定ROI时结果也会转换回原图坐标。
confidence：模型分数，不是经过校准的正确率。

四、在Python程序里调用（反复识别建议这样，模型只加载一次）
from shelf_locator import ShelfLocator, save_outputs

locator = ShelfLocator(model_dir="models", device="auto")
result = locator.predict("photo.jpg")
for obj in result["objects"]:
    print(obj["name"], obj["row"], obj["column"])
save_outputs(result, "photo.jpg", "result")

下一张图复用locator：
result2 = locator.predict("another_photo.jpg")

五、100服务器已实际跑通的命令
/home/liguanli/wrist104_20261109/runtime/venv/bin/python /opt/shared_assets/ligl/shelf_locator_20261125/shelf_locator.py --image /opt/shared_assets/yolo_isaac_data/real/images/episode_000009_random05/frame_005.png --model-dir /opt/shared_assets/ligl/yolo_joint_supplement_20261124/main_shelf_refined_20261124_v2 --output /opt/shared_assets/ligl/shelf_locator_20261125/actual_image_cpu_test --device cpu

该次是实际图片推理，不是读取检测缓存。CPU原始识别结果有65个框。新版默认筛选前三层后只返回50个候选框，底层与低于第三层的未分配框不进入JSON/CSV/标注图。
注意：50个候选框不是50个真实商品，仍包含重复/后排候选；不将这些额外候选宣称为新增正确识别。
CPU两次实际运行中，模型首次加载约3.9～4.1秒；图片读取、推理和行列处理约4.4～6.0秒。
这不是GPU速度。既有GPU测量不能直接当成本脚本新测的速度。
CPU float32与原CUDA bfloat16有精度差异，因此阈值附近的框数量可能略有不同；该次不重新计算识别准确率。

六、依赖
100服务器现有运行环境可以直接使用，不必重新安装。
新环境建议Python 3.10以上：
python -m pip install -r requirements.txt

CUDA推理需要与设备匹配的CUDA版PyTorch和驱动。CPU也可以运行。
如果服务器有GPU预约管理，请先进入分配给你的GPU环境；--device 0表示可见的逻辑GPU0。

七、不加载模型的回放示例（用于检查调用与行列代码，不是新图片推理）
只需 numpy、Pillow；models/classes104.json 仍需保留：
python shelf_locator.py --image examples/input.png --detections examples/detections.json --output replay_result

八、必须区分“排序编号”和“固定货位”
本脚本返回的是当前检出商品的左右顺序。漏检、重复框、后排框混入，会让列号改变。
没有固定货位或历史参照，不能保留未检出商品的绝对列号，也不能知道它占了几列。
整排不在画面里或整排漏检时，也无法恢复它的绝对排号。
默认每排至少4个、横向分布较广的识别框，且仅支持轻微倾斜。少量商品或过斜视角可能返回null。
--min-row-support 可以调整最少支持数，但降低它可能增加误分排。

已有10张实拍验证图（同一录像组、24类、480个标注）的几何测试中：
已检出472个的排号都正确；行列同时正确291/472（61.7%）。
这不是任意货架的准确率，更不是固定货位定位达到100%。
本脚本没有修复原识别的漏检、误报或后排框混入，不应直接当作可靠抓取货位控制器。

九、文件说明
models/：冻结V2识别模型和原始策略，SOURCE_MANIFEST.json记录来源和摘要。
examples/input.png：实拍验证样例（不是新增训练数据）。
examples/actual_cpu_result.json、actual_cpu_annotated.png：100上实际完整推理结果。
examples/detections.json：已有GPU缓存，仅供回放测试。
local_checks.json：10张缓存一致性、图片尺寸缩放、ROI、无检出、CLI结构及实际CPU推理检查。
