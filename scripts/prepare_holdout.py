"""Freeze 200 untouched COCO val images, excluding development and calibration IDs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import random
from pathlib import Path
from prepare_coco import download,sha256,subset_annotations

ROOT=Path(__file__).resolve().parents[1]


def main():
    destination=ROOT/'datasets/coco2017/holdout200.json'
    if destination.exists():raise SystemExit('Holdout already frozen; do not resample')
    source=ROOT/'data/coco/annotations/instances_val2017.json'
    coco=json.loads(source.read_text())
    dev=json.loads((ROOT/'datasets/coco2017/evaluation100.json').read_text())
    calibration=json.loads((ROOT/'datasets/coco2017/calibration128.json').read_text())
    excluded={x['image_id'] for m in [dev,calibration] for x in m['images']}
    pool=sorted([x for x in coco['images'] if x['id'] not in excluded],key=lambda x:x['id'])
    chosen=sorted(random.Random(20261206).sample(pool,200),key=lambda x:x['id'])
    subset=subset_annotations(coco,chosen)
    labels=ROOT/'data/coco/annotations/instances_val2017_holdout200.json'
    labels.write_text(json.dumps(subset))
    def fetch(item):
        path=ROOT/'data/coco/holdout2017'/item['file_name']
        download(f"http://images.cocodataset.org/val2017/{item['file_name']}",path,20*1024*1024,jpeg=True)
        return dict(image_id=item['id'],file_name=item['file_name'],width=item['width'],height=item['height'],
                    relative_path=path.relative_to(ROOT).as_posix(),sha256=sha256(path))
    with ThreadPoolExecutor(max_workers=4) as executor:images=list(executor.map(fetch,chosen))
    counts=Counter(a['category_id'] for a in subset['annotations'])
    report=dict(dataset='COCO2017',split='val2017',purpose='held-out final evaluation',seed=20261206,count=200,
        source_annotations_sha256=sha256(source),subset_annotations=labels.relative_to(ROOT).as_posix(),
        subset_annotations_sha256=sha256(labels),excluded_development_manifest_sha256=sha256(ROOT/'datasets/coco2017/evaluation100.json'),
        excluded_calibration_manifest_sha256=sha256(ROOT/'datasets/coco2017/calibration128.json'),
        development_and_calibration_disjoint=True,annotations=len(subset['annotations']),category_count=len(counts),images=images,
        limitations='New project holdout from COCO validation, not a new domain and not necessarily unseen in pretrained model development.')
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print('Frozen',len(images),'images;',len(subset['annotations']),'annotations',flush=True)


if __name__=='__main__':main()
