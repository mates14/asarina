# The Ondřejov sky: Makak photometry database and sky statistics

How much usable sky Ondřejov has, how it comes in series of nights, and how much of it
the telescopes actually used. The pages:

- https://hog.asu.cas.cz/makak/sky/ - Makak, 2022-09 to 2026-10, clear / good / cloudy;
- https://hog.asu.cas.cz/makak/sky/d50/ - D50, 2016-2026, clear / good / cloudy converted by Makak from
  the null version (something seen / not).

Code: `asarina/pipeline/makakdb.py` (database and statistics), `asarina/pipeline/skyframes.py`
(a telescope's frames from its raw archive). Data: database `makak` on hog.

## Database `makak` (hog)

PostgreSQL 15, tablespace `makak` = `/storage2/pg-makak` (ZFS, 16K records, lz4). **Not in the
pg-zfs-backup**: it can be rebuilt from the reprocess output. Schema in `zeus:~/lcgen/sql/makak/`
(`00-db.sql`, `create.sql`, `index.sql`, `size.sql`; `README.md` there has the hog PG tuning).

| table | what | from |
|---|---|---|
| `img` | one row per Makak frame: night, jd, exptime, magzero, dmagzero, limmag, fwhm, camconf, phqual, astqual, wssrndf, idnum, centre, zpjitter, nstars, nkept, quality bits, loaded | ECSV headers of the reprocess (`makakdb frames`, `quality`) |
| `night` | per night: frames, cloudy share, zero point, jitter, verdict, note | `makakdb quality` |
| `obs` | one row per measurement: ra, dec (real), img, mag, dmag, flags - 52 B a row, no identification of stars | `makakdb load` |
| `frames` | any telescope's frames from its raw archive: telescope, name, jd, night, camera, target, solved | `skyframes list` + `load` |

`obs` has no index during loading; `index.sql` adds the q3c index and clusters on it (needs about
twice the table's size free). An `obs(img)` index is only needed when deleting or replacing frames
and is made on demand.

### What is kept

- Frames: `quality` bits, a frame with any of `Q_PHOT | Q_AST | Q_ZP` (failed photometry, failed
  astrometry, MAGZERO < 17 - a good frame is never below 17, usually 18-18.5) gets no `obs`.
  `Q_CLOUDY` frames are loaded but flagged.
- Measurements: MAGERR ≤ 0.156 (7σ), FLAGS ≤ 3, ellipticity ≤ 0.5, FWHM > 0 and ≤ 4× the
  frame's median.

### Clouds on Makak frames

A cloud never leaves the zero point alone. `zpjitter` = 1.48·MAD of MAGZERO over 11 neighbouring
frames (about 2.5 min, a floating window, per frame), runs split at gaps over 10 min.

- jitter ≤ 0.02: **clear**; ≤ 0.05: **good**; above, or frame failed: **cloudy**.
- A uniform thin haze moves the zero point but not its jitter; it does not count as cloud.
- Checked on 11 nights labelled by hand: great nights 0.1-2% cloudy, "tainted" 7.5%, bad 33-73%.

## Sky statistics (`makakdb sky`)

```
python3 -m asarina.pipeline.makakdb sky [--source makak|D50] [--since YYYY-MM-DD] [--out DIR]
```

Dark time is Sun below −12° at Ondřejov, cut into 5-min steps.

- **Watched steps** take the majority of their frames' categories.
  - Makak: clear / good / cloudy as above. Reprocess-failed frames (nosolve, astqual, dophot,
    saturated, from the reprocess `state.sqlite`) count as cloudy.
  - D50 (`--source D50`, the null version): **seen** when at least one frame was solved by
    astrometry.net, **unsolved** when frames were taken but none solved. A frame that fails goes to
    a `bad` directory of the archive, always so (a few are there wrongly; neglected).
- **Converting D50 by Makak** (default; `--raw` keeps seen / unsolved): on the steps both
  watched, the shares of Makak's clear / good / cloudy among D50's seen and among its unsolved
  steps, for each calendar month, become each D50 step's weights. Astrometry passes through some
  cloud (seen is 13-33% cloudy by Makak), and the clear share of the usable time is seasonal
  (Dec-Feb ~75-85%, Jun-Jul ~50%), so a fixed ratio would not do. Unsolved steps are 30-60%
  clear+good by Makak: frames go to `bad` for other reasons too (focus, short exposures, filters).
  Single years come out smoothed; the averages and the season hold.
- **Steps without frames** (closed, or not switched on) take the cloud sensor:
  - D50's rts2-meteo logs (`CLOUD` line, the first value after true/false: sky minus ambient),
    synced daily to `zeus:~/meteo` (cron 07:40 from lascaux50, a read-only rrsync key).
  - It is calibrated on the telescope's own watched steps: P(category | calendar month,
    sensor bin of 1), widened to three months where a bin has under 30 steps.
  - The ugly end is not sampled (when it is ugly the telescope is closed), so a closed step below
    the 5th percentile of the month's watched sensor values is cloudy.
  - Hatched in the plots; their hours are expectations, right in sum, not step by step.
- **Unknown**: no frames and no sensor; left out of the shares.

The output: tables by year, calendar month and month; night-to-night persistence; the lost time; a
plot of hours and shares per month (bottom up: each category measured, then its sensor estimate).

### The cloud sensor

| period | sensor |
|---|---|
| 2016-01 to 2017-10 | old line format (date`T`time, 6 numbers a value) |
| 2017-10 to 2018-07 | 7 numbers a value |
| 2018-08 to 2019-06 | **no CLOUD line in the D50 log** - the months look far too good (only watched time counts) |
| 2019-07 on | the present sensor (`CLOUD` and `CLOUD_BART`) |

Each era is calibrated on its own (`SENSOR_ERAS`). The old sensor does not separate seen from
unsolved among watched steps (about 98% seen in every bin), so there it works mostly through the
5th percentile cut.

What the present sensor tells (calibrated on Makak, 2022-2026):

| sensor | clear | good | cloudy |
|---|---|---|---|
| 2-7 | 20-31% | 11-23% | 51-68% |
| 7-10 | 36-49% | 28-30% | 22-34% |
| 11-16 | 60-67% | 19-26% | 11-18% |
| ≥ 16 | 65-73% | 21-31% | 1-7% |

It tells reliably when it is truly ugly and when it is almost surely usable; between clear and
so-so it gives only odds (small clouds average out in its wide field). Low values with high
humidity while observing mean a dewed sensor. The IR sensor also takes a large column of water
vapour for cloud.

### Night to night

A night is good when at least a limit (25 / 50 / 75%) of its dark time is usable (clear+good,
seen; the closed time by the sensor); nights with over 20% unknown break the series. Per season:
P(good), P(good | good), P(good | bad) and the length distribution of good and bad series.

### Lost time

The usable time (by the sensor) the telescope did not watch, split into whole nights without a
frame, before the night's first frame (opened late: D50 and SBT wait for a person to switch them on
every night), after its last (closed by weather and not reopened without a person), and gaps
(reopened later). Makak follows SBT's state. The cure is one parameter in rts2.ini.

## Results (2026-12-27)

**Makak** (2022-09 to 2026-10): clear / good / cloudy about 18-25 / 10-18 / 58-72% of the dark time
a year. Clear+good by month: Dec 16%, Jan 25%, Mar-Jun 46-52%. At the 50% limit P(good) 38%,
P(g|g) 58%, P(g|b) 26%; in winter P(g|b) 13%, bad series 6.4 nights on average, 28% a week or more.

**D50 converted by Makak** (2016-2026): clear / good / cloudy 21-27 / 11-14 / 60-68% a year (2018
and 2019 lack the sensor for months and look better). It matches Makak where both exist: 2024 23/11/65
vs Makak 25/11/64, 2025 25/12/64 vs 25/10/64, 2023 21/11/68 vs 18/10/72. Clear+good by month: Dec
20%, Jan 31%, Nov 30%, Apr-Jun 50-58%, Sep 54%. At the 50% limit P(good) 47%, P(g|g) 65%, P(g|b) 30%;
winter 28% / 53% / 18%, bad series 5.1 nights on average, 25% a week or more.

**D50 null version** (`--raw`): seen 42-50% a year; Dec 26%, Nov/Jan 37%, Mar-Sep 55-62%. At the
50% limit (3618 nights) P(good) 52%, P(g|g) 66%, P(g|b) 35%; winter 32% / 55% / 21%, bad series
4.2 nights on average, 17% a week or more (at 75%: 6.1 nights, 30%). Good series last 2-3 nights,
about half are single nights. The null version is lenient: "something seen" is not "good".

**Lost usable time** (D50, converted): 45-56% in 2016-2021, mostly whole nights; 35-39% in 2022-23;
17-25% in 2024-26, a year about 75-140 h whole nights, 38-80 h opened late, 46-69 h closed early,
15-33 h gaps.
Makak 2024-25: 849 h clear by the sensor while closed, 62% of it whole nights.

**2019** has 23% of D50 frames in `bad` (4-8% in other years), probably an astrometry fault; that
year looks somewhat worse than it was.

## Files

| where | what |
|---|---|
| `zeus:~/proc/makak/reproc/` | the Makak reprocess: `phdb/YYYYMMDD/*.ecsv`, `state.sqlite`, `run.log` |
| `zeus:~/proc/makak/db/` | `load-all.sh`, `load.log`; `sky-test/` = the Makak page's source |
| `zeus:~/proc/sky/` | `d50-frames.tsv` (+ log) from `skyframes list`; `d50/`, `d50.log` = the D50 page's source |
| `zeus:~/meteo/` | rts2-meteo logs from D50, 2016-01-08 on; `sync.log` |
| `zeus:~/public_html/makak/sky/` | the published pages (hog /makak/sky) |
| `zeus:/storage/archive-images/{D50,BART,MAKAK}/images/YYYY/YYYYMMDD/C*/<target>/[bad/]*.fits` | raw archives (SBT is in BART from 2019) |

Rebuilding the pages (on hog, niced; the D50 run takes about 20 min):

```
python3 -m asarina.pipeline.skyframes list /storage/archive-images/D50/images D50 > ~/proc/sky/d50-frames.tsv
python3 -m asarina.pipeline.skyframes load ~/proc/sky/d50-frames.tsv
python3 -m asarina.pipeline.makakdb sky --source D50 --since 2016-01-08 --out ~/proc/sky/d50
python3 -m asarina.pipeline.makakdb sky --out ~/proc/makak/db/sky-test
cp -p <out>/index.html <out>/sky.png ~/public_html/makak/sky/[d50/]
```

## Open

- Weather simulations for the scheduler (`~/tmp/perek-scheduler.md`, "Planning a month with weather
  scenarios"): block bootstrap of real nights, output in slices of any length.
- SBT (BART archive from 2019) is left out; little to gain.
- Makak DB: q3c index and CLUSTER after the load; `frames --again` for 20220915-20221016 (no
  wssrndf); nights before 2022-09 when the reprocess ends; the lcgen interface, VSX light curves.
