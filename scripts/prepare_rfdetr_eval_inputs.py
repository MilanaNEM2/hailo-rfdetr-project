"""Freeze exact native RF-DETR preprocessing for cross-device hybrid validation."""
import json
import argparse
from run_rfdetr import ROOT,file_hash,model_environment,save_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default='datasets/coco2017/evaluation100.json')
    p.add_argument('--output-dir',default='artifacts/rfdetr-eval-inputs')
    p.add_argument('--filename',default='evaluation100-nchw.npy')
    args=p.parse_args()
    model_environment()
    import numpy as np
    import torchvision.transforms.functional as F
    from PIL import Image
    from rfdetr import RFDETRNano
    from rfdetr.utilities.class_names import prediction_labels
    model=RFDETRNano(device='cpu')
    manifest=json.loads((ROOT/args.manifest).read_text())
    gt=json.loads((ROOT/manifest['subset_annotations']).read_text())
    categories={x['name']:x['id'] for x in gt['categories']}
    mapping={str(k):categories[v] for k,v in prediction_labels(model).class_id_to_name.items() if v in categories}
    out=ROOT/args.output_dir;out.mkdir(parents=True,exist_ok=True)
    path=out/args.filename
    array=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(manifest['images']),3,384,384))
    for i,item in enumerate(manifest['images']):
        source=ROOT/item['relative_path'];assert file_hash(source)==item['sha256']
        with Image.open(source) as image:
            tensor=F.to_tensor(image.convert('RGB'))
        tensor=F.normalize(F.resize(tensor,[384,384],antialias=False),model.means,model.stds)
        array[i]=tensor.numpy()
    array.flush()
    save_json(out/'metadata.json',{'purpose':'evaluation','split':'val2017','sha256':file_hash(path),
        'shape':list(array.shape),'dtype':str(array.dtype),'layout':'NCHW',
        'preprocessing':'Pinned RF-DETR tensor resize antialias=False, ImageNet normalization',
        'category_map':mapping,'image_ids':[x['image_id'] for x in manifest['images']],
        'limitations':'These are evaluation inputs, never calibration data. Preprocessing time is excluded in device experiment.'})
    print(f"Prepared {len(manifest['images'])} exact evaluation tensors",flush=True)


if __name__=='__main__':
    main()
