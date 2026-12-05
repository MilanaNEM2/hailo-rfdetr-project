"""Prepare verified train2017 inputs for future DFC optimization, not evaluation."""
import json
from pathlib import Path
from run_rfdetr import ROOT, file_hash, save_json


def main():
    import numpy as np
    import torchvision.transforms.functional as F
    from PIL import Image

    mp = ROOT/'datasets/coco2017/calibration128.json'
    manifest = json.loads(mp.read_text())
    evaluation = json.loads((ROOT/'datasets/coco2017/evaluation100.json').read_text())
    assert manifest['split'] == 'train2017' and manifest['purpose'] == 'calibration'
    assert not ({x['image_id'] for x in manifest['images']} & {x['image_id'] for x in evaluation['images']})
    out = ROOT/'artifacts/rfdetr-calibration'
    out.mkdir(parents=True, exist_ok=True)
    destination = out/'calibration128-nhwc.npy'
    array = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32,
                                    shape=(len(manifest['images']),384,384,3))
    for i, item in enumerate(manifest['images']):
        path = ROOT/item['relative_path']
        assert file_hash(path) == item['sha256']
        with Image.open(path) as image:
            tensor = F.to_tensor(image.convert('RGB'))
        tensor = F.normalize(F.resize(tensor,[384,384],antialias=False),
                             [0.485,0.456,0.406],[0.229,0.224,0.225])
        array[i] = tensor.permute(1,2,0).numpy()
    array.flush()
    report = {'status': 'PREPARED_NOT_CALIBRATED', 'purpose': 'calibration', 'split': 'train2017',
        'sample_count': len(array), 'shape': list(array.shape), 'dtype': str(array.dtype),
        'layout': 'NHWC (verify against parsed DFC input contract before optimization)',
        'color': 'RGB', 'resize': '384x384 tensor bilinear antialias=False',
        'mean': [0.485,0.456,0.406], 'std': [0.229,0.224,0.225],
        'normalized_min': float(array.min()), 'normalized_max': float(array.max()),
        'file': destination.name, 'sha256': file_hash(destination),
        'manifest_sha256': file_hash(mp), 'image_ids': [x['image_id'] for x in manifest['images']],
        'evaluation_disjoint': True,
        'limitations': 'No DFC optimize/quantization or HEF compilation has run. Do not normalize these inputs again in a model script.'}
    save_json(out/'metadata.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='image_ids'},indent=2))


if __name__ == '__main__':
    main()
