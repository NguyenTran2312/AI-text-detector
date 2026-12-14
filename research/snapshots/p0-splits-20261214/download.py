"""Download only explicitly approved public Amazon 2014 subset and grouping metadata."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
FILES = {
    'reviews_Amazon_Instant_Video_5.json.gz': ('https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Amazon_Instant_Video_5.json.gz', 9517526),
    'meta_Amazon_Instant_Video.json.gz': ('https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Amazon_Instant_Video.json.gz', 182451),
    'source_catalog.html': ('https://mcauleylab.ucsd.edu/public_datasets/data/amazon/links.html', None),
}


def main():
    evidence = {'date_local': '2026-12-14', 'scope': 'local research preparation, no training/scoring/republication',
                'license_status': 'No explicit text license found on 2014 official catalog; academic/class-project distribution and citation request verified; not a commercial/redistribution license.',
                'citation_request': ['He and McAuley, WWW 2016', 'McAuley et al., SIGIR 2015'],
                'not_applied': '2018 maintainer research-use statement is not assumed to license 2014 data', 'files': {}}
    for name, (url, expected) in FILES.items():
        target = ROOT / name
        assert not target.exists(), target
        with urlopen(url, timeout=45) as response:
            assert response.status == 200
            data = response.read(16000000)
            assert not response.read(1), 'Unexpected oversized resource'
            if expected is not None:
                assert len(data) == expected
            with target.open('xb') as stream:
                stream.write(data)
            evidence['files'][name] = {'url': url, 'resolved_url': response.url,
                'bytes': len(data), 'sha256': sha256(data).hexdigest(), 'headers': dict(response.headers),
                'retrieved_utc': datetime.now(timezone.utc).isoformat()}
            print(name, len(data), 'bytes', flush=True)
    with (ROOT / 'download.json').open('x', encoding='utf-8') as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
