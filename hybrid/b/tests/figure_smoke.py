"""Create only synthetic A/B fixtures to validate figure/export behavior.

No output from this script is a BRISC result or a trained B prediction.
Usage: python tests/figure_smoke.py --output /temporary/path --figure-seeds 42
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from artifact_io import save_json, save_csv
from segmentation_metrics import image_metrics
from sdf_maps import normalized_sdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--figure-seeds', nargs='+', type=int, default=[42, 100, 2026])
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'SYNTHETIC_TEST_ONLY.txt').write_text('NOT BRISC RESULTS. Figure/export validation only.\n')
    yy, xx = np.mgrid[:224, :224]
    for seed in (42, 100, 2026):
        run = output / 'Outputs' / f'seed_{seed}'
        a_run = output / 'Mock_A' / 'Outputs' / f'seed_{seed}'
        ref = run / 'Config' / 'paired_A'
        examples = []
        for split in ('validation', 'test'):
            a_rows, b_rows = [], []
            for i in range(12):
                sid = f'SYNTHETIC_TEST_{i:02d}_gl_ax_t1'
                gt = (((xx - 112)**2 + (yy - 112)**2) < (5 + i*3)**2).astype(np.uint8)
                image = (30 + xx/3 + gt*75).clip(0,255).astype(np.uint8)
                phi = normalized_sdf(gt)
                pa = np.roll(gt, max(10-i, 0), axis=1) if i not in (1, 2) else np.zeros_like(gt)
                pb = np.roll(gt, max(11-i + (seed % 3), 0), axis=1) if i not in (0, 2) else np.zeros_like(gt)
                for folder, pred, rows in ((a_run, pa, a_rows), (run, pb, b_rows)):
                    probability = (0.1 + 0.8*pred).astype(np.float32)
                    logit = np.log(probability / (1-probability)).astype(np.float32)
                    path = folder / 'Probabilities' / split / f'{sid}.npz'
                    path.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(path, probability=probability, logit=logit, image=image,
                                        target=gt, normalized_sdf=phi, threshold=np.array(.5), sample_id=np.array(sid))
                    metric = image_metrics(pred,gt)
                    rows.append({'id':sid, **metric, 'gt_area_fraction':float(gt.mean()),
                                 'gt_pixels':int(gt.sum()), 'hd95_defined':bool(np.isfinite(metric['hd95_pixels'])),
                                 'tumor_type':'glioma','plane':'axial','size_group':'synthetic'})
                if split == 'test' and i < 4:examples.append((image,gt,phi))
            name = 'test_per_image_metrics.csv' if split == 'test' else 'final_validation_per_image.csv'
            save_csv(run/'Metrics'/name,pd.DataFrame(b_rows))
            save_csv(ref/name,pd.DataFrame(a_rows))
        histories = {}
        for label in ('A','B'):
            history=[]
            for epoch in range(1,6):
                row={'epoch':epoch,'learning_rate':.01*(1-(epoch-1)/200)**.9,
                     'epoch_seconds':1+epoch*.01,'peak_allocated_gib':0,'grad_norm_mean':1/epoch}
                for prefix in ('train','val'):
                    for key in ('dice','iou','precision','recall'):row[prefix+'_'+key]=.2+epoch*.1+(.01 if label=='B' else 0)
                    row[prefix+'_bce']=.3/epoch;row[prefix+'_dice_loss']=.8/epoch
                    row[prefix+'_sdf_loss']=.005/epoch-.001
                    row[prefix+'_region_loss_a_definition']=.55/epoch
                    row[prefix+'_loss']=(.55/epoch if label=='A' else .9*.55/epoch+.1*row[prefix+'_sdf_loss'])
                history.append(row)
            histories[label]=pd.DataFrame(history)
        save_csv(run/'Metrics/history.csv',histories['B']);save_csv(ref/'history.csv',histories['A'])
        for label, rows, path in (('A',a_rows,ref/'final_summary.json'),('B',b_rows,run/'Metrics/final_summary.json')):
            df=pd.DataFrame(rows)
            summary={'synthetic_validation_only':True,'seed':seed,'best_epoch':5,'epochs_completed':5,
                     'run_identity':'SYNTHETIC_TEST_ONLY','peak_vram_gib':0,'training_time_seconds':1,
                     'forward_images_per_second':1,'test_hd95_valid':int(df.hd95_pixels.notna().sum()),
                     'test_hd95_undefined':int(df.hd95_pixels.isna().sum()),
                     'test_dice_zero':int((df.dice==0).sum()),'test_empty_prediction':2}
            for metric in ('dice','iou','precision','recall','hd95_pixels'):summary['test_'+metric]=float(df[metric].mean())
            save_json(path,summary)
        save_json(ref/'provenance.json',{'a_run_dir':str(a_run),'synthetic_validation_only':True})
        np.savez_compressed(run/'Config/loss_sanity_examples.npz',
                            image=np.stack([v[0] for v in examples]), target=np.stack([v[1] for v in examples]),
                            sdf=np.stack([v[2] for v in examples]))
    for seed in args.figure_seeds:
        subprocess.run([sys.executable,str(ROOT/'make_figures.py'),'--output-root',str(output),'--seed',str(seed)],check=True)
    subprocess.run([sys.executable,str(ROOT/'make_figures.py'),'--output-root',str(output),'--aggregate'],check=True)
    pngs,pdfs=list(output.rglob('*.png')),list(output.rglob('*.pdf'))
    assert len(pngs)==len(pdfs) and len(pngs)>30
    for p in pngs:
        with Image.open(p) as im:im.verify()
    report={'synthetic_only':True,'figure_seeds':args.figure_seeds,'aggregate_seeds':[42,100,2026],
            'png_count':len(pngs),'pdf_count':len(pdfs),'all_pngs_decode':True}
    save_json(output/'figure_smoke_report.json',report)
    print(json.dumps(report))


if __name__=='__main__':main()
