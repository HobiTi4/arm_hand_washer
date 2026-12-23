# Реальні фото вікон і дощок (`real_photos.py`)

Фото з відкритого набору Open Images V7 (фото — CC BY 2.0, розмітка — CC BY 4.0). Синтетика вчить форму й межі, а ці фото — як виглядають справжні кімнати. Частина `test` ніколи не йде в навчання: це єдина перевірка моделі на реальних картинках.

```bash
PY=.venv/bin/python; D=data/cv/real
$PY cv/real_photos.py select $D      # вибір фото: читає ~10 ГБ розмітки потоком, ~10 хв; на диску лише потрібні рядки (open_images/)
$PY cv/real_photos.py download $D    # фото (до 1024 px, ~0,6 ГБ) і готові маски дощок

# маски вікон: Segment Anything ViT-B (Apache 2.0) з рамкою-підказкою, ~20 хв на RTX 4060
mkdir -p data/sam && curl -L https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -o data/sam/sam_vit_b_01ec64.pth
curl -L https://github.com/facebookresearch/segment-anything/archive/dca509fe793f601edb92606367a655c15ac00fdf.tar.gz | tar xz -C data/sam
mv data/sam/segment-anything-* data/sam/segment-anything
docker run --rm --gpus all --memory 3g -u $(id -u):$(id -g) -e PYTHONPATH=/sam/segment-anything \
  -v ./data/sam:/sam:ro -v ./$D:/data -v ./cv:/cv:ro pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime python /cv/real_photos.py masks /data

$PY cv/real_photos.py label $D                        # маски -> labels/ та index.csv
$PY cv/real_photos.py sheet $D test window /tmp/sheets   # аркуші, щоб перевірити очима
```
