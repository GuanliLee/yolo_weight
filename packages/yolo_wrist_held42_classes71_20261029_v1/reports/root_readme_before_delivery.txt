YOLO模型交接目录

三个权重保存在本目录；配套脚本放在对应子目录，自动从上一级读取权重。
交接或复制时请保留根目录权重与三个配套子目录的相对位置。

1. wrist71_candidate_h/：71类腕部Candidate H的类别表、默认推理参数、infer.py和环境说明。
2. sku71_v42/：71类v42的类别表、必须的postprocess.json、predict_v42.py和环境说明。
3. desk_drinks8_aug_v2/：8类桌面分割模型的类别表、配置、infer.py、postprocess.py和环境说明。

运行示例（先激活安装了ultralytics==8.4.90的Python环境）：
cd /srv/projects/shared/yolo_weight/wrist71_candidate_h
python infer.py /path/to/test.jpg --device 0 --output /tmp/candidate_h_result

cd /srv/projects/shared/yolo_weight/sku71_v42
python predict_v42.py --image /path/to/test.jpg --camera left --device 0 --output /tmp/v42_result.json --overlay /tmp/v42_result.jpg

cd /srv/projects/shared/yolo_weight/desk_drinks8_aug_v2
python infer.py /path/to/test.jpg --device 0 --output /tmp/drinks8_result

路径和device请按实际机器修改；三个模型的类别ID和后处理策略不能混用。
本次补充的是本地推理配套文件，H200上的HTTP服务未在本次操作中配置。

训练参数文件：
每个模型子目录中的args.yaml保存训练阶段参数（v42从实际交付权重中导出）。
Candidate H额外附冻结/能力保留、困难样本回放和标注控制配置；8类增强版额外附在线增强与验证选模配置；v42附权重内部偏置调整元数据。
训练配置中的epochs是计划上限，不等于已完成轮数，也不等于交付检查点的轮数；细节见各子目录使用说明。
这些参数保留训练来源路径；重新训练需要对应训练代码、初始化权重和数据，并修改绝对路径。
