"""Verify selected JPEGs and render the first 20 with COCO ground-truth boxes.

Optional dependency: pip install Pillow. Run after prepare_coco.py.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='datasets/coco2017/evaluation100.json')
    parser.add_argument('--output', default='data/coco/preview-evaluation20.jpg')
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    coco = json.loads(Path(manifest['subset_annotations']).read_text(encoding='utf-8'))
    ground_truth = {item['id']: [] for item in coco['images']}
    for annotation in coco['annotations']:
        ground_truth[annotation['image_id']].append(annotation)
    for item in manifest['images']:
        path = Path(item['relative_path'])
        with Image.open(path) as image:
            if image.size != (item['width'], item['height']):
                raise ValueError(f'Image dimensions do not match official annotations: {path}')
            image.verify()
    first = manifest['images'][:20]
    canvas = Image.new('RGB', (1200, 4*220), 'white')
    draw = ImageDraw.Draw(canvas)
    for index, item in enumerate(first):
        with Image.open(item['relative_path']) as source:
            image = ImageOps.contain(source.convert('RGB'), (230, 175))
        x, y = (index % 5)*240+5, (index//5)*220+5
        canvas.paste(image, (x, y))
        scale_x, scale_y = image.width/item['width'], image.height/item['height']
        for annotation in ground_truth[item['image_id']]:
            bx, by, bw, bh = annotation['bbox']
            draw.rectangle([x+bx*scale_x, y+by*scale_y, x+(bx+bw)*scale_x, y+(by+bh)*scale_y], outline='#00dd55', width=2)
        draw.text((x, y+180), f"COCO ID {item['image_id']} | {item['object_count']} objects", fill='black')
        draw.text((x, y+197), item['classes'][:33], fill='black')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=90)
    print(f"Verified {len(manifest['images'])} JPEG files; preview saved to {output}")
    print('Green boxes are COCO ground truth, NOT model predictions.')


if __name__ == '__main__':
    main()
