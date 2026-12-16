CCTV104 camera training and inference, 2026-12-01
28 source files labeled;10 rotated duplicates removed;16 train,1 validation,1 test.
The recommended IMAGE pipeline retains the previous YOLO detector and uses the newly trained EfficientNet-B0 classifier. The new YOLO candidate is also supplied but has old-class regressions and was not globally deployed.
Recommended detector: yolo26m_head_104sku_20261201_reviewed_candidate.pt
Recommended classifier: efficientnet_b0_cctv104_20261201_all_sources_candidate.pth
New YOLO candidate: yolo26m_cctv_104sku_20261201_all_sources_candidate.pt
See cctv_all_training_report.html for reference-subset results, failure cases and all-source labels. These are not full-image or all104-SKU accuracy claims.
Run in the existing100-server runtime:
python predict_camera.py --source c6c_20261201_140440_01.jpg --geometry camera_regions_validation.json --detector yolo26m_head_104sku_20261201_reviewed_candidate.pt --classifier efficientnet_b0_cctv104_20261201_all_sources_candidate.pth --output prediction --device 0
Use full1920x1080 source images. Camera geometry contains shelf regions only, never SKU slots or expected labels.
Original source photos and old deployed models remain unchanged.
