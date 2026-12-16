# How to make a trigger report (D50, SBT, FRAM-ORM) from archived frames

The pages under https://hog.asu.cas.cz/trigger/arch/ (e.g. `arch/d50-53505/`) are made by
`trigger-rerun.py`. It runs the archived raw frames of one trigger through the real-time
chain as if the frames were coming in live: calibration, astrometry, photometry, the
step-by-step stacks, then the flare and afterglow search after each step. At the end,
`trigreport` writes the report. Nothing is published, sent to Telegram, or uploaded to a
database.

Run it on **zeus** under your own account. Everything it reads is readable to every user: the
code, the image archives, the calibrations and the catalogues.

## 1. One-time setup

```sh
# your rerun root (any name)
mkdir -p ~/trig/etc
cp /storage/home/mates/proc/d50/arch/trigger-hosts ~/trig/

# put these in ~/.bashrc, or type them before each run
export PATH=/home/mates/bin:$PATH                   # 'atlas' (the ATLAS catalogue tool)
export ASARINA_CALIB_ROOT=/storage/home/mates/calib  # darks and flats (default would be ~/calib)
```

Make one config per telescope, `~/trig/etc/<tel>.conf`, where `<tel>` is `d50`, `sbt` or
`fram-orm`. It only says where the outputs go: the camera settings come from the repository
through `include`. For D50 (for SBT write `sites/sbt` and `/sbt/`, for FRAM-ORM `sites/orm` and
`/fram-orm/`):

```ini
[DEFAULT]
include = /storage/home/mates/asarina/sites/d50/asarina.conf
dophot_workers = 2
phdb_root = /storage/home/YOU/trig/d50/phdb
png_root = /storage/home/YOU/trig/d50/png
kinseries_dir = /storage/home/YOU/trig/d50/kin
kinseries_frames = true
kinseries_max_exptime = 300
```

Write absolute paths: `~` is not expanded here.

## 2. Say which trigger

`~/trig/triggers.dat` has one line per trigger:

```
TEL TARGET T0 RA DEC ERRORBOX TYPE NAME...
D50 53505 2026-11-24T02:29:50.599 25.883 39.074 0.05077723 210 EP 261124.104 trigger #01709322890
```

- **TEL:** `D50`, `SBT` or `FRAM-ORM`.
- **TARGET:** the telescope's RTS2 target id, which is also the directory name in the image
  archive.
- **T0:** UTC.
- **RA, DEC, ERRORBOX:** degrees; ERRORBOX is the radius.
- **TYPE:** the GCN notice type.

The simplest way is to copy the line from the trigger lists we already have:

```sh
grep -h " 53505 " /storage/home/mates/proc/{d50,sbt}/arch/triggers.dat
```

If the trigger isn't in them, write the line by hand from the GCN notice. To find the target id,
look at the night's directories:

- D50: `/storage/archive-images/D50/images/<year>/<night>/C0/<target>/`
- SBT: `/storage/archive-images/BART/images/<year>/<night>/C1/<target>/`

## 3. Run

```sh
cd ~/trig
nice -n 15 python3 /storage/home/mates/asarina/trigrt/zeus/trigger-rerun.py \
    --root ~/trig --tel D50 -P 2 -j 2 --only 53505 ~/trig/triggers.dat > run.out 2>&1
```

- **`-P`:** frames processed in parallel.
- **`-j`:** stack bins in parallel.

zeus is shared, so keep both small: `-P 2 -j 2` with `nice`. D50 53505 (9 frames) takes about
8 minutes. A long SBT series takes hours.

- **`--only`:** comma-separated target ids from the list.
- **Repeating a run:** a target that is done is skipped; add `--redo` to run it again.
- **Progress:** `run.out` and `~/trig/<tel>/rerun.log`.

## 4. The result

```
~/trig/d50/kin/obs/<night>-<obsid>-<filter>/report/
    index.html   the page (as on hog)
    lc.png       light curve
    chart.png    finding chart
    cutouts.png  cutouts of the candidate
    gcn.txt      a GCN-style summary line
    report.json  everything in machine-readable form
```

To look at the page, copy the `report/` directory to your machine:

```sh
scp -r zeus:trig/d50/kin/obs/<obs>/report .
```

and open `index.html`. The calibrated photometry of each frame (ECSV) is in `~/trig/d50/phdb/`.

To put a report on hog next to the others, ask mates: the web tree is in that account, and it is one
command:

```sh
trigweb.py add --arch <obsdir>
```

## Notes

- **FRAM-Auger (LL)** is not covered by `trigger-rerun.py`: its reruns still go through the older
  FRAM-LL scripts. Ask.
- **FRAM-ORM** reads its frames from `/storage/home/mates/proc/orm/images-by-cam/`. Some years
  are still being added.
- **Mosaics** (SBT `ojitos_adaptive.py`, LL `grb_losleones.py`): every tile becomes an
  observation of its own, `<night>-<obsid>-<filter>@<tile>`, with its own report (asarina
  327b1fb onwards).
- If a run reports `nodark` or `noflat`, the calibration for that camera, year, binning or
  window size is missing. Check `/storage/home/mates/calib/<chip>/<year>/`.
