# fram-ll - the FRAM Los Leones chain before trigrt (zeus ~/fram-ll/bin, 2026-11/12)

Kept for the record and until LL runs on trigrt; nothing new goes here.

- `fram-ll-gate`, `fram-ll-frame`, `fram-ll-deep.py`: the real-time chain (fram-pc uploads, zeus
  processes with the old checkout ~/fram-ll/src-asarina).  Replaced by `trigrt/zeus/trig-gate`,
  `trig-frame`, `trig-deep.py` with `sites/ll/`.
- `fram-ll-replay.py`, `fram-ll-archive-run.sh`, `fram-ll-archive-summary.py`, `fram-ll-regen.py`:
  the replay of the NF4 trigger archive into ~/fram-ll/arch (per-trigger masters from Karpov's
  monthly calibrations).  `fram-ll-reprocess.sh`: the kinseries steps of shipped observations redone.

Paths are hardcoded to /storage/home/mates/fram-ll.
