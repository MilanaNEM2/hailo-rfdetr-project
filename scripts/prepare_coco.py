"""Download a bounded COCO 2017 starter set from official public URLs.

Run from the repository root. Downloads the 241 MiB annotation archive and
selected individual JPEGs, not the 18 GiB train image archive. No credentials.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

ANNOTATION_URL = 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
BASE_URL = 'http://images.cocodataset.org'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination, max_bytes, jpeg=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        if not jpeg or destination.read_bytes()[:3] == b'\xff\xd8\xff':
            return
        raise ValueError(f'Existing file is not a JPEG: {destination}')
    temporary = destination.with_suffix(destination.suffix + '.partial')
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'TalTech-Hailo-RFDETR-dataset-preparation/0.1'}), timeout=45) as source:
                expected = int(source.headers.get('Content-Length', 0))
                if expected > max_bytes:
                    raise ValueError(f'Download exceeds configured byte limit: {url}')
                total = 0
                with temporary.open('wb') as target:
                    while block := source.read(1024 * 1024):
                        total += len(block)
                        if total > max_bytes:
                            raise ValueError(f'Download exceeds configured byte limit: {url}')
                        target.write(block)
                if expected and expected != total:
                    raise ValueError(f'Truncated download: {url}')
            if jpeg and temporary.read_bytes()[:3] != b'\xff\xd8\xff':
                raise ValueError(f'Expected JPEG: {url}')
            temporary.replace(destination)
            return
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def select_images(coco, count, seed):
    if count < 1 or count > len(coco['images']):
        raise ValueError('Image count must be positive and no larger than the source split')
    ordered = sorted(coco['images'], key=lambda item: item['id'])
    return sorted(random.Random(seed).sample(ordered, count), key=lambda item: item['id'])


def subset_annotations(coco, images):
    selected = {item['id'] for item in images}
    return {key: value for key, value in coco.items() if key not in {'images', 'annotations'}} | {
        'images': images,
        'annotations': [item for item in coco['annotations'] if item['image_id'] in selected]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data/coco')
    parser.add_argument('--manifest-dir', default='datasets/coco2017')
    parser.add_argument('--eval-count', type=int, default=100)
    parser.add_argument('--calibration-count', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.eval_count <= 5000 or not 1 <= args.calibration_count <= 118287:
        parser.error('Invalid COCO split counts')
    root, manifests = Path(args.data_dir), Path(args.manifest_dir)
    manifests.mkdir(parents=True, exist_ok=True)
    archive = root / 'downloads/annotations_trainval2017.zip'
    print('Downloading official COCO instance annotations (~241 MiB archive)...', flush=True)
    download(ANNOTATION_URL, archive, 300 * 1024 * 1024)
    with ZipFile(archive) as source:
        for split in ('val2017', 'train2017'):
            # Extract only two known files. Do not extract arbitrary archive paths.
            target = root / f'annotations/instances_{split}.json'
            if not target.is_file():
                info = source.getinfo(f'annotations/instances_{split}.json')
                if info.file_size > 600 * 1024 * 1024:
                    raise ValueError('Unexpectedly large annotation member')
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix('.json.partial')
                with source.open(info) as stream, temporary.open('wb') as output:
                    shutil.copyfileobj(stream, output)
                temporary.replace(target)
    summaries, selected_ids = {}, {}
    for split, purpose, count in [('val2017', 'evaluation', args.eval_count),
                                  ('train2017', 'calibration', args.calibration_count)]:
        source_path = root / f'annotations/instances_{split}.json'
        coco = json.loads(source_path.read_text(encoding='utf-8'))
        images = select_images(coco, count, args.seed)
        selected_ids[split] = {item['id'] for item in images}
        print(f'Downloading {count} individual {split} images...', flush=True)

        def fetch(item):
            name = item['file_name']
            if Path(name).name != name or not name.endswith('.jpg'):
                raise ValueError('Unexpected image filename in official annotation')
            download(f'{BASE_URL}/{split}/{name}', root/split/name, 20*1024*1024, jpeg=True)

        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(fetch, images))
        categories = {item['id']: item['name'] for item in coco['categories']}
        subset = subset_annotations(coco, images)
        by_image = {item['id']: [] for item in images}
        for item in subset['annotations']:
            by_image[item['image_id']].append(item)
        rows = []
        for item in images:
            rows.append({'image_id': item['id'], 'file_name': item['file_name'],
                         'relative_path': (root/split/item['file_name']).as_posix(),
                         'width': item['width'], 'height': item['height'],
                         'object_count': len(by_image[item['id']]),
                         'classes': '; '.join(sorted({categories[a['category_id']] for a in by_image[item['id']]})),
                         'sha256': sha256(root/split/item['file_name']),
                         'source_url': f'{BASE_URL}/{split}/{item["file_name"]}'})
        stem = f'{purpose}{count}'
        with (manifests/f'{stem}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        # Ground truth remains local rather than duplicating third-party annotations in Git.
        subset_path = root / f'annotations/instances_{split}_{count}.json'
        subset_path.write_text(json.dumps(subset), encoding='utf-8')
        record = {'dataset': 'COCO 2017', 'split': split, 'purpose': purpose, 'seed': args.seed,
                  'count': count, 'source_annotations_url': ANNOTATION_URL,
                  'source_annotations_sha256': sha256(source_path),
                  'subset_annotations': subset_path.as_posix(),
                  'subset_annotations_sha256': sha256(subset_path), 'images': rows}
        (manifests/f'{stem}.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
        counts = Counter(categories[a['category_id']] for a in subset['annotations'])
        summaries[purpose] = {'images': count, 'annotations': len(subset['annotations']),
                              'category_count': len(counts), 'objects_per_category': dict(sorted(counts.items())),
                              'image_bytes': sum((root/split/i['file_name']).stat().st_size for i in images)}
        if purpose == 'evaluation':
            # First twenty sorted selected IDs form a documented sanity-check subset.
            smoke = images[:20]
            (manifests/'smoke-image-ids.json').write_text(json.dumps([i['id'] for i in smoke], indent=2)+'\n', encoding='utf-8')
            print('Evaluation subset classes:', ', '.join(sorted(counts)), flush=True)
    if selected_ids['val2017'] & selected_ids['train2017']:
        raise ValueError('Calibration/evaluation image IDs overlap')
    summaries['calibration_evaluation_disjoint'] = True
    summaries['annotation_archive_sha256'] = sha256(archive)
    (manifests/'summary.json').write_text(json.dumps(summaries, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
