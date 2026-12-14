# trigrt - the real-time trigger chain of a telescope, processed on zeus (any site)

One code for every site (FRAM LL, FRAM-ORM, ...); a site is a directory of settings in the repo's top-level `sites/<site>/`.

```
telescope                                         zeus (ROOT = the site's real-time root)
/etc/rts2/img_process                             ~/.ssh/authorized_keys: the telescope's key,
  -> trig-grab <frame>  (root, first line)          command="trigrt/zeus/trig-gate ROOT"
     trigger frame (TARGET >= 50000, CAMS)        trig-gate: rsync into ROOT (rrsync, writes
     -> ~/spool/<site>/<night>/<tgt>/<cam>/         only), trig-frame <raw paths>
     next OBSID -> end-<obsid>.txt                trig-frame ROOT: funpack, asarina imgproc
  -> trig-upload  (mates, flock)                    (ROOT/etc/asarina.conf), --kinseries-queue
     fpack, rsync -> ROOT/raw/, triggers-<site>.dat   -> kinseries runner (ROOT/kin), each step
     ssh trig-frame raw/...                           -> ROOT/kin/step-hook -> trig-deep.py
                                                  trig-deep.py --root ROOT: deep search, pages
                                                    ROOT/trigger/<site>-<tgt>/ -> hog rt/, trigweb
```

## Files

- `telescope/trig-grab`, `telescope/trig-upload`: install as `~mates/bin/`; settings `~mates/etc/trigrt.conf`
  (`sites/<site>/telescope.conf`). trig-grab is called as root by rts2-imgproc and must never delay or fail it.
- `zeus/trig-gate`, `zeus/trig-frame`, `zeus/trig-deep.py`: run from the asarina checkout on zeus.
- `zeus/trig-site-init SITE ROOT`: makes ROOT (etc/trigrt.conf, etc/asarina.conf, kin/step-hook, raw, log)
  and prints the authorized_keys line.
- `../sites/<site>/`: `trigrt.conf` (zeus: SITE, TEL, TITLE, SRC, CALIB_ROOT, ASARINA_CONF), `asarina.conf`
  (the camera settings, shared by real time, archive and reruns: a root's etc/asarina.conf has
  `include =` it and adds its output paths), `telescope.conf` (SITE, CAMS, TEL, RUN_AS, ZEUS, KEY, DB).
- `zeus/trigger-rerun.py --root ROOT --tel ...`: the chain on archived raw frames, as if in real time.
- `legacy/fram-ll/`: the LL chain before trigrt.

The camera is the frame's CCD_NAME, or the queue directory (`/images/queue/<night>/<cam>/`) where the header
has none (FRAM-ORM). Any frame of another OBSID ends a trigger observation (a WF-only one too).

## A new site

On zeus: `trigrt/zeus/trig-site-init <site> <ROOT>`, then add the printed line, with the telescope's public
key, to `~/.ssh/authorized_keys`.

On the telescope (the user does it):
```
mkdir -p ~/bin ~/etc && cp trig-grab trig-upload ~/bin/ && cp telescope.conf ~/etc/trigrt.conf
ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_trig_zeus      # its .pub goes to zeus
# first line of /etc/rts2/img_process (after #!):
/home/mates/bin/trig-grab "$1"
```

FRAM LL still runs its first version of this (`fram-ll/bin/fram-ll-{gate,frame,deep.py}`, fram-pc
`fram-ll-{grab,upload}`); trig-deep.py takes FRAM LL's root as it is (SITE ll, src-asarina), so LL can move
over by installing `sites/ll/`.
