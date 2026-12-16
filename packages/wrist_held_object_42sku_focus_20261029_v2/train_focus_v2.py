"""Native held-object adaptation; independent source splits and original class IDs."""
import json, os, pathlib, time, traceback
import torch
from ultralytics import YOLO

R = pathlib.Path('/opt/shared_assets/ligl/wrist42_held_focus_20261029_v2')
BASE = pathlib.Path('/opt/shared_assets/ligl/wrist42_held_20261029')
NAME = 'held_focus_v2_e12'
STATUS = R / 'runtime/training_status.json'

def status(**fields):
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(updated_unix=time.time(), **fields), indent=2))
    tmp.replace(STATUS)

def main():
    info = json.loads((R/'dataset_v2/BUILD_COMPLETE.json').read_text())
    assert info['visual_review_complete'] and info['source_group_leaks'] == 0
    assert info['split_counts']['train'] == 1611
    assert not (R/'runs'/NAME).exists(), 'Use a fresh run; never overwrite previous training'
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.16)
    y = YOLO(str(BASE/'models/wrist71_held42_native_v1.pt'))
    assert len(y.names) == 71

    def setup(t):
        t.model.criterion = t.model.init_criterion()
        criterion = type(t.model.criterion).__module__ + '.' + type(t.model.criterion).__name__
        assert criterion.startswith('ultralytics.')
        trainable = sum(p.numel() for p in t.model.parameters() if p.requires_grad)
        assert trainable > 1000000
        (t.save_dir/'training_audit.json').write_text(json.dumps({
            'initial_weights': str(BASE/'models/wrist71_held42_native_v1.pt'),
            'criterion': criterion, 'trainable_parameters': trainable,
            'original_class_ids': True, 'class_count': 71,
            'training_unique_images': 1611, 'validation_images': 106,
            'holdout_and_test_new_used_for_training_or_selection': False,
            'task': 'Actual held SKU only; shelf products are background; no expected SKU input',
            'gpu_uuid': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'labels': 'Model assisted with sampled visual review; not fully manual gold labels'
        }, indent=2))
        status(state='training', epoch=0, epochs=12, run=str(t.save_dir))

    def update(t):
        status(state='training', epoch=t.epoch+1, epochs=t.epochs,
               run=str(t.save_dir), metrics={k: float(v) for k,v in t.metrics.items()})

    y.add_callback('on_train_start', setup)
    y.add_callback('on_fit_epoch_end', update)
    y.train(data=str(R/'dataset_v2/data_balanced.yaml'), epochs=12,
        imgsz=640, batch=8, device=0, workers=4, optimizer='AdamW',
        lr0=.0001, lrf=.1, weight_decay=.0005, warmup_epochs=1., warmup_bias_lr=0.,
        amp=False, cache=False, mosaic=0., mixup=0., copy_paste=0., close_mosaic=0,
        fliplr=0., flipud=0., hsv_h=.005, hsv_s=.15, hsv_v=.15, degrees=3.,
        translate=.03, scale=.10, shear=0., perspective=0., seed=20261029,
        deterministic=True, patience=12, project=str(R/'runs'), name=NAME,
        exist_ok=False, save=True, save_period=2, plots=True, max_det=100,
        iou=.45, rect=False, val=True, freeze=None)
    status(state='training_completed_evaluation_pending', epoch=12, epochs=12,
           run=str(y.trainer.save_dir), best=str(y.trainer.best), last=str(y.trainer.last))

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status(state='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
