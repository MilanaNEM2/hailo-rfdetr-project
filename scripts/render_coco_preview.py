"""Render a contact sheet from saved COCO detections, outside benchmark timing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from run_rfdetr_hybrid import ROOT,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',default='datasets/coco2017/evaluation100.json')
    args=p.parse_args()
    manifest=json.loads((ROOT/args.manifest).read_text())
    gt=ROOT/manifest['subset_annotations'];assert sha(gt)==manifest['subset_annotations_sha256']
    categories={c['id']:c['name'] for c in json.loads(gt.read_text())['categories']}
    grouped=defaultdict(list)
    for d in json.loads(args.predictions.read_text()):grouped[d['image_id']].append(d)
    sheet=Image.new('RGB',(1200,900),'white')
    for i,item in enumerate(manifest['images'][:20]):
        with Image.open(ROOT/item['relative_path']) as image:drawing=image.convert('RGB')
        draw=ImageDraw.Draw(drawing)
        for d in grouped[item['image_id']]:
            if d['score']<.4:continue
            x,y,w,h=d['bbox'];draw.rectangle((x,y,x+w,y+h),outline='red',width=2)
            draw.text((x,max(0,y-12)),f"{categories[d['category_id']]} {d['score']:.2f}",fill='red')
        tile=ImageOps.contain(drawing,(235,195))
        left=(i%5)*240;top=(i//5)*225
        sheet.paste(tile,(left+(235-tile.width)//2,top))
        ImageDraw.Draw(sheet).text((left,top+200),f"COCO {item['image_id']}",fill='black')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(args.output)


if __name__=='__main__':main()
