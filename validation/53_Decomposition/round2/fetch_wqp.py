"""
Download the round-2 candidate records (01_plan.md, A.1) from the legacy Water
Quality Portal endpoint, write SHA-256 hashes, and log the outcome.

    python fetch_wqp.py <out_dir>
"""
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

SITES = ['01631000', '01673000', '01674500', '02041650', '01576000', '01463500', '01357500',
         '01184000', '02089500', '05420500', '06934500', '07022000', '05330000', '03303280',
         '08116650', '11447650', '14211720', '09380000']
PCODES = ['00631', '00665']
URL = ('https://www.waterqualitydata.us/data/Result/search?siteid=USGS-{site}&pCode={pcode}'
       '&mimeType=csv&zip=no')


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for site in SITES:
        for pcode in PCODES:
            dest = out / f'{site}_{pcode}.csv'
            status = 'failed'
            for attempt in range(1, 4):
                try:
                    with urllib.request.urlopen(URL.format(site=site, pcode=pcode), timeout=600) as r:
                        data = r.read()
                    dest.write_bytes(data)
                    status = f'ok ({len(data)} bytes, attempt {attempt})'
                    break
                except Exception as e:  # noqa: BLE001 - recorded in the log
                    status = f'failed: {type(e).__name__}: {e}'
                    time.sleep(10 * attempt)
            log.append(f'{site}_{pcode}\t{status}')
            print(log[-1], flush=True)
    sums = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}'
            for p in sorted(out.glob('*.csv'))]
    (out / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    (out / 'download_log.tsv').write_text(
        f'# downloaded {time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}\n' + '\n'.join(log) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
