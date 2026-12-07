"""Build the CORD receipt sample in examples/data/receipts/ from CORD v2 (naver-clova-ix/cord-v2 at 7f0115a4b758a71d6473b8d085751692da2fef98). Run once by the data build; the examples read its output."""
import io, json, os, sys
import pyarrow.parquet as pq
from PIL import Image

P = os.path.expanduser("~/scratch/probe-ocr/data/cord/data/")  # CORD v2 parquet, downloaded at the pinned revision
F = {'dev': 'validation-00000-of-00001-cc3c5779fe22e8ca.parquet',
     'held': 'test-00000-of-00001-9c204eb3f4e11791.parquet'}
# Row lists after the managing editor's drops (plan item 7) and the 640 px checks.
ROWS = {
    'dev': [r for r in range(0, 40) if r not in (33, 34)] + [40, 43],  # 33: unsure card digits; 41: phone; 42: card digits
    'held': [r for r in range(1, 40) if r != 4] + [40, 41],
}
OUT = sys.argv[1]
os.makedirs(f'{OUT}/receipts', exist_ok=True)
total_img = 0
count = {}
for split in ('dev', 'held'):
    t = pq.read_table(P + F[split])
    count[split] = 0
    for row in sorted(ROWS[split]):
        rid = f'rcp-{split}-{row:04d}'
        rec = t.slice(row, 1).to_pylist()[0]
        im = Image.open(io.BytesIO(rec['image']['bytes'])).convert('RGB')
        src = im.size
        s = 960 / max(src)
        if s < 1:
            im = im.resize((round(src[0] * s), round(src[1] * s)), Image.LANCZOS)
        jpg = f'{OUT}/receipts/{rid}.jpg'
        im.save(jpg, 'JPEG', quality=90)
        total_img += os.path.getsize(jpg)
        gt = json.loads(rec['ground_truth'])
        doc = {
            'id': rid,
            'split': 'dev' if split == 'dev' else 'held-out',
            'source': {'dataset': 'naver-clova-ix/cord-v2', 'revision': '7f0115a4b758a71d6473b8d085751692da2fef98',
                       'split': 'validation' if split == 'dev' else 'test', 'row': row},
            'image': {'file': f'{rid}.jpg', 'size': list(im.size), 'source_size': list(src)},
            'gt_parse': gt['gt_parse'],
            'valid_line': gt['valid_line'],
        }
        with open(f'{OUT}/receipts/{rid}.json', 'w', encoding='utf-8') as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=2, sort_keys=True)
            fh.write('\n')
        count[split] += 1
print(count, 'image bytes', total_img)
