#!/usr/bin/env python3
"""
The frames a telescope took, from its raw archive's directories alone, for the sky
statistics (makakdb sky --source): one line per object frame, the time from its name,
solved = not under a 'bad' directory (where a frame goes when astrometry.net fails -
always so; a few are there wrongly, neglected).

  skyframes.py list ROOT TELESCOPE > frames.tsv     e.g. /storage/archive-images/D50/images D50
  skyframes.py load frames.tsv                      into db makak, table frames (replaces that telescope)

Darks, flats and the archive's prehistoric / *_local trees are left out.
"""

import os
import re
import sys

NAME = re.compile(r'^(\d{4})(\d\d)(\d\d)(\d\d)(\d\d)(\d\d)-(\d{3})-.*\.fits?(\.fz|\.gz)?$')
SKIP_DIRS = {'darks', 'flats', 'dark', 'flat', 'skyflats'}


def jd_of(m):
    import calendar
    y, mo, d, h, mi, s, ms = map(int, m.groups()[:7])
    t = calendar.timegm((y, mo, d, h, mi, s)) + ms / 1000
    return t / 86400 + 2440587.5


def list_frames(root, tel, out=sys.stdout):
    n = 0
    for year in sorted(os.listdir(root)):
        if not re.fullmatch(r'\d{4}', year):
            continue
        for night in sorted(os.listdir(os.path.join(root, year))):
            if not re.fullmatch(r'\d{8}', night):
                continue
            nd = os.path.join(root, year, night)
            for dirpath, dirnames, files in os.walk(nd):
                dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS]
                rel = os.path.relpath(dirpath, nd).split(os.sep)
                if rel == ['.']:
                    continue
                cam = rel[0]
                bad = 'bad' in rel
                target = next((x for x in rel[1:] if x != 'bad'), '')
                for f in files:
                    m = NAME.match(f)
                    if not m:
                        continue
                    out.write(f'{tel}\t{f.split(".")[0]}\t{jd_of(m):.6f}\t{night[:4]}-{night[4:6]}-{night[6:]}\t{cam}\t{target}\t{"f" if bad else "t"}\n')
                    n += 1
        print(f'{tel} {year}: {n} frames so far', file=sys.stderr)


def load(path):
    import psycopg2
    tel = None
    with open(path) as f:
        tel = f.readline().split('\t')[0]
    db = psycopg2.connect(dbname=os.environ.get('MAKAKDB', 'makak'))
    cur = db.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS frames (
        telescope text NOT NULL, name text NOT NULL, jd double precision NOT NULL,
        night date NOT NULL, camera text, target text, solved boolean NOT NULL)""")
    cur.execute("DELETE FROM frames WHERE telescope = %s", (tel,))
    with open(path) as f:
        cur.copy_from(f, 'frames', columns=('telescope', 'name', 'jd', 'night', 'camera', 'target', 'solved'))
    cur.execute("CREATE INDEX IF NOT EXISTS frames_tel_jd ON frames (telescope, jd)")
    db.commit()
    cur.execute("SELECT count(*), sum(solved::int) FROM frames WHERE telescope = %s", (tel,))
    print(tel, cur.fetchone())


if __name__ == '__main__':
    if sys.argv[1] == 'list':
        list_frames(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'load':
        load(sys.argv[2])
    else:
        sys.exit(__doc__)
