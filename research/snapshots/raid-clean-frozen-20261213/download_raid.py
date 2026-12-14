"""Download the explicitly approved clean RAID file, without installing anything."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = 'https://dataset.raid-bench.xyz/train_none.csv'
EXPECTED_SIZE = 801662741


def main():
    target = ROOT / 'train_none.csv'
    partial = ROOT / 'train_none.csv.partial'
    assert not target.exists() and not partial.exists()
    started = time.monotonic()
    last = started
    size = 0
    digest = sha256()
    with urlopen(URL, timeout=60) as response, partial.open('xb') as stream:
        assert response.status == 200
        assert int(response.headers['Content-Length']) == EXPECTED_SIZE
        headers = dict(response.headers)
        while block := response.read(4*1024*1024):
            stream.write(block)
            digest.update(block)
            size += len(block)
            now = time.monotonic()
            if now-last >= 10:
                print(f'download {size}/{EXPECTED_SIZE} bytes ({size/EXPECTED_SIZE:.1%}), elapsed {now-started:.1f}s', flush=True)
                last = now
    assert size == EXPECTED_SIZE
    partial.rename(target)
    evidence = {'source_url': URL, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'bytes': size, 'sha256': digest.hexdigest(), 'http_headers': headers,
                'elapsed_seconds': time.monotonic()-started,
                'official_documentation': 'https://github.com/liamdugan/raid#download-raid',
                'scope': 'public labeled train_none; evaluation only; no adversarial attacks',
                'license_card': 'https://huggingface.co/datasets/liamdugan/raid/blob/main/README.md',
                'training_on_raid': False}
    with (ROOT/'download.json').open('x', encoding='utf-8') as stream:
        json.dump(evidence, stream, indent=2, ensure_ascii=False)
    print('download complete:', size, 'bytes', flush=True)


if __name__ == '__main__':
    main()
