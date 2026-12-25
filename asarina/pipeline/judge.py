"""asarina-judge: a second opinion on the evidence pages' candidates, by a language model.

    python3 -m asarina.pipeline.judge EVIDENCEDIR [--model claude-haiku-5-5] [--top N] [--retry] [--dry-run]

Reads EVIDENCEDIR/evidence.json (asarina.pipeline.evidence) and, per candidate, its cutout strips
(candNN-cutJ.png: the archive, our deep image, the frames), and asks the model which kind of thing
it is - a possible transient, a galaxy, a catalogued or variable star, a detector defect, noise or
a stack artefact, a neighbour's light, a moving object - with its reasons and what would decide it.
Writes EVIDENCEDIR/judge.json and a section into each candidate's page and the index.

Advisory only: it changes no score, verdict or report and sends nothing anywhere.  The model may
not be reachable or authorised (no key, an expired one, no credit): then judge.json says so per
candidate, the pages say so plainly, and --retry asks again for those only.

Two ways to the model (--via):
  cli  (default) the `claude` command (Claude Code, `claude -p`), with its own sign-in, as ~/gcn on
       lascaux does: no API key needed.  It gets only the Read tool, confined to the evidence
       directory (--restricted), to look at the strips; no session is kept.
  api  the Anthropic API (the `anthropic` package): ANTHROPIC_API_KEY, a sign-in of the `ant` CLI,
       or --key-file (outside the repo).
What leaves the machine: the evidence (sky coordinates, times, magnitudes, the tests' numbers)
and the cutout images; nothing personal.
"""
import argparse
import base64
import html
import json
import os
import re
import sys
import time

MODEL = 'claude-haiku-5-5'
VERDICTS = ['possible transient', 'transient on a galaxy', 'galaxy or extended object', 'catalogued star',
            'variable or flaring star', 'detector defect', 'noise or stack artefact', "neighbour's light",
            'moving object', 'unclear']

SYSTEM = """You are an experienced observer of optical counterparts of gamma-ray bursts and X-ray transients
(Swift, Fermi, SVOM, Einstein Probe).  Small robotic telescopes (FRAM-ORM 0.3 m with ~3.5"/px, FRAM-Auger,
D50 0.5 m at Ondrejov ~0.6"/px, SBT, a pair of 0.4 m telescopes at Ondrejov ~1.2"/px; FRAM-LL) observed the
error box of a trigger.  An automatic pipeline produced candidates and collected evidence for and against
each.  You judge ONE candidate: what is it most likely?

What you get:
- the trigger (time T0, position, error-box radius) and the observations (telescope, filter, time range
  after T0, limiting magnitudes, airmass, Moon, sky);
- the candidate: position, distance from the trigger position in error-box radii, which method of which
  observation found it (report = the pipeline's own candidate list; "afterglow stepNN" = a search over
  binned frames; "trail" = a source followed through bins, with a motion significance; "deep object" = in
  the stack only), and the evidence items, each with a sign (+1 for, -1 against, 0 neutral) under one of
  the questions: where (in the error box?), real (a real celestial source, not an artefact?), new (a
  transient, not a known constant source?), info;
- numbers per observation: detections (detected/all of: frames = the pipeline's catalogues; single =
  re-extracted frames, deeper; bin = binned frames; deep = stacks), position scatter against what its S/N
  and the field's astrometry predict, pixel vs sky scatter (a defect stays on the pixel while the field
  drifts), fwhm_ratio (its FWHM over that of sources of its brightness), peak_fraction (its light in the
  brightest pixel, against stars'), variability (chi2 against a constant and the slope in magnitudes per
  decade of time; positive = fading), the colour term (red stars change with airmass differently from the
  calibration field; decidable only over a large enough airmass range), seeing (for extended sources),
  and the catalogue counterpart;
- images: per observation one strip: the archive (Pan-STARRS colour, or DSS2 in the south) of the same
  piece of sky in the same orientation and scale, our deep image, then single frames in time order.  The
  circle marks the candidate.  Light blue = off the chip.  "raw" frames are uncalibrated (bias/dark/flat
  not removed) - hot pixels and gradients are expected there.

How to judge - think like an observer, the numbers and the pictures together:
- A GRB/EP afterglow is a point source, new against the archive (or much brighter than a catalogued
  source at the place), usually fading (+1 to +3 mag per decade of time), sometimes rising at early
  times; seen consistently in all observations deep enough and at the same sky position.  It should be
  inside or near the error box.  Bright ones matter most: never dismiss a bright, consistent, new point
  source lightly.
- A detector defect (hot or RTS pixel, cosmic ray): sharp single-pixel peaks (peak_fraction far above
  stars'), a position fixed to the chip, not in the archive and not in a properly projected deep image,
  in one telescope only.  Several such at once in one camera is a camera problem.
- Noise or a stack artefact: found in one stack or a few bins only, not at the place in single frames that
  are deep enough; a position that wanders; nothing in the archive.
- A galaxy: extended (fwhm_ratio well above 1 in several telescopes), visible as an extended object in the
  archive.  Our aperture magnitudes of a galaxy differ from the survey's PSF or Kron magnitudes by tenths
  of a magnitude or more, and change with seeing: neither is a transient.  A transient on a galaxy would
  appear as a new point source on it, or a nucleus brightening, consistent across telescopes.
- A catalogued star of constant brightness: an archive star at the place with a magnitude close to ours;
  small slow trends are usually calibration, airmass or colour terms (red dwarfs!).  A flare star: a
  catalogued red star with a rapid rise and slower decay; it is real but not the counterpart (unless the
  trigger itself was a stellar flare).
- A neighbour's light: our detection is a few arcsec off a brighter source and nothing is at the place
  itself in single frames.
- A moving object: positions shift steadily with time (the motion significance), nothing in the archive.
- Different telescopes and methods disagreeing is information: a source seen by two telescopes at the
  same position is hard to be an artefact; a source found by one method only and absent from deeper
  single frames of the same telescope is suspicious.
- The pipeline's evidence items are heuristics with fixed thresholds; they can be wrong.  Trust the
  images where they are clear, and say so when you overrule an item.

Answer with the JSON the schema asks for.  verdict: one of the listed kinds.  p_real: probability that
it is a real celestial source (not an artefact).  p_transient: probability that it is a new transient
related to the trigger.  reasons: the few observations that decide it, each short and concrete (cite the
numbers or the image).  doubts: what speaks against your verdict.  decide: what observation or check
would settle it.  Write in English, briefly."""

SCHEMA = {
    'type': 'object',
    'properties': {
        'verdict': {'type': 'string', 'enum': VERDICTS},
        'p_real': {'type': 'number'},
        'p_transient': {'type': 'number'},
        'reasons': {'type': 'array', 'items': {'type': 'string'}},
        'doubts': {'type': 'array', 'items': {'type': 'string'}},
        'decide': {'type': 'string'},
    },
    'required': ['verdict', 'p_real', 'p_transient', 'reasons', 'doubts', 'decide'],
    'additionalProperties': False,
}


CLAUDE_TOKEN = '~/.config/asarina/claude-token'    # claude setup-token's long-lived token (zeus), if any


def _cli_env():
    """claude -p's environment: the long-lived token from CLAUDE_TOKEN when the caller has none (a
    step hook or cron does not read the login shell); else claude's own login (~/.claude)."""
    env = dict(os.environ)
    p = os.path.expanduser(CLAUDE_TOKEN)
    if not env.get('CLAUDE_CODE_OAUTH_TOKEN') and os.path.exists(p):
        tok = open(p).read().strip()
        if tok:
            env['CLAUDE_CODE_OAUTH_TOKEN'] = tok
    return env


def _client(key_file=None):
    import anthropic
    if key_file:
        with open(os.path.expanduser(key_file)) as f:
            return anthropic.Anthropic(api_key=f.read().strip())
    return anthropic.Anthropic()


def candidate_message(ev, cand, d, images=True):
    """The user turn for one candidate: the trigger and observations, the candidate, its strips."""
    facts = dict(trigger=ev.get('trigger'), observations=ev.get('observations'),
                 candidate={k: cand[k] for k in ('id', 'ra', 'dec', 'dist_box', 'found_by', 'evidence', 'numbers')})
    content = [{'type': 'text', 'text': 'The evidence:\n' + json.dumps(facts, indent=1, default=str)}]
    strips = sorted(f for f in os.listdir(d) if re.fullmatch(rf"cand{cand['id']:02d}-cut\d+\.png", f))
    if not images:
        return content
    for f in strips:
        with open(os.path.join(d, f), 'rb') as fh:
            data = base64.standard_b64encode(fh.read()).decode()
        content.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': data}})
    content.append({'type': 'text', 'text': f"{len(strips)} image strip(s) above, one per observation that covers "
                                            f"the place.  What is candidate {cand['id']}?"})
    return content


CLI_MODEL = {'claude-haiku-5-5': 'haiku', 'claude-sonnet-5-5': 'sonnet', 'claude-opus-5-5': 'opus'}
AUTH_WORDS = ('not logged in', 'login', 'log in', 'authenticat', 'unauthori', 'api key', 'oauth', 'credential')


def judge_cli(claude, model, ev, cand, d, timeout=300):
    """The same through `claude -p`: the evidence as text, the strips as files it may Read."""
    import shutil
    import subprocess
    exe = shutil.which(claude) or (claude if os.path.exists(claude) else None)
    if not exe:
        return dict(status='not authorised', error=f"no `{claude}` command here")
    msg = candidate_message(ev, cand, d, images=False)
    strips = sorted(f for f in os.listdir(d) if re.fullmatch(rf"cand{cand['id']:02d}-cut\d+\.png", f))
    prompt = (msg[0]['text'] + '\n\nThe image strips, one per observation covering the place (look at each with the '
              'Read tool): ' + ', '.join(os.path.join(d, f) for f in strips) + f"\n\nWhat is candidate {cand['id']}? "
              'Answer only with the JSON.')
    cmd = [exe, '-p', '--model', CLI_MODEL.get(model, model), '--system-prompt', SYSTEM, '--tools', 'Read',
           '--allowedTools', 'Read', '--restricted', '--strict-mcp-config', '--no-session-persistence',
           '--output-format', 'json', '--json-schema', json.dumps(SCHEMA)]
    try:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=d, env=_cli_env())
    except subprocess.TimeoutExpired:
        return dict(status='unavailable', error=f'no answer in {timeout} s')
    out = (r.stdout or '').strip()
    try:
        env = json.loads(out)
    except json.JSONDecodeError:
        err = (r.stderr or out)[-400:]
        st = 'not authorised' if any(w in err.lower() for w in AUTH_WORDS) else 'failed'
        return dict(status=st, error=f"claude exited {r.returncode}: {err}")
    res = env.get('result')
    if env.get('is_error') or r.returncode:
        err = str(res or env.get('subtype') or r.stderr)[-400:]
        st = ('not authorised' if any(w in err.lower() for w in AUTH_WORDS) else
              'no credit' if 'credit' in err.lower() or 'usage limit' in err.lower() else 'failed')
        return dict(status=st, error=err)
    ans = env.get('structured_output')
    if ans is None:
        try:
            ans = json.loads(res) if isinstance(res, str) else res
        except json.JSONDecodeError:
            m = re.search(r'\{.*\}', res or '', re.S)
            ans = json.loads(m.group(0)) if m else None
    if not isinstance(ans, dict) or not set(SCHEMA['required']) <= set(ans):
        return dict(status='failed', error='no valid JSON in the answer: ' + str(res)[:300])
    u = env.get('usage') or {}
    ans.update(status='ok', model=f"{model} via claude -p", cost_usd=env.get('total_cost_usd'),
               usage=dict(input=u.get('input_tokens'), output=u.get('output_tokens'),
                          cache_read=u.get('cache_read_input_tokens')))
    return ans


def judge_one(client, model, ev, cand, d, effort):
    """{'status': 'ok', ...answer} or {'status': <why not>, 'error': ...}"""
    import anthropic
    try:
        r = client.messages.create(
            model=model, max_tokens=16000,
            system=[{'type': 'text', 'text': SYSTEM, 'cache_control': {'type': 'ephemeral'}}],
            messages=[{'role': 'user', 'content': candidate_message(ev, cand, d)}],
            output_config={'effort': effort, 'format': {'type': 'json_schema', 'schema': SCHEMA}})
    except anthropic.AuthenticationError as e:
        return dict(status='not authorised', error=f"no valid credentials: {e.message}")
    except anthropic.PermissionDeniedError as e:
        return dict(status='not authorised', error=f"the credentials may not use {model}: {e.message}")
    except anthropic.BadRequestError as e:
        if 'credit' in str(e.message).lower():
            return dict(status='no credit', error=e.message)
        return dict(status='failed', error=e.message)
    except anthropic.NotFoundError as e:
        return dict(status='failed', error=f"model {model}: {e.message}")
    except anthropic.RateLimitError as e:
        return dict(status='unavailable', error=f"rate limited: {e.message}")
    except anthropic.APIStatusError as e:
        return dict(status='unavailable', error=f"{e.status_code}: {e.message}")
    except anthropic.APIConnectionError as e:
        return dict(status='unavailable', error=f"no connection: {e}")
    except TypeError as e:      # no credentials at all: the SDK refuses before sending
        if 'api_key' in str(e) or 'auth' in str(e).lower():
            return dict(status='not authorised', error=str(e))
        raise
    if r.stop_reason == 'refusal':
        return dict(status='refused', error=str(getattr(r, 'stop_details', '') or ''))
    if r.stop_reason == 'max_tokens':
        return dict(status='failed', error='answer cut at max_tokens')
    text = next((b.text for b in r.content if b.type == 'text'), '')
    try:
        ans = json.loads(text)
    except json.JSONDecodeError:
        return dict(status='failed', error='no valid JSON in the answer')
    u = r.usage
    ans.update(status='ok', model=model, request_id=getattr(r, '_request_id', None),
               usage=dict(input=u.input_tokens, output=u.output_tokens,
                          cache_read=getattr(u, 'cache_read_input_tokens', 0) or 0))
    return ans


EXPLAIN = {'not authorised': 'the model is not authorised here (no key or sign-in, or an expired one)',
           'no credit': 'the account has no credit for the model',
           'unavailable': 'the model could not be reached',
           'refused': 'the model declined to answer',
           'failed': 'the request failed'}


def section(j, d):
    """The HTML for a candidate's page."""
    if not j:
        return ''
    if j.get('status') != 'ok':
        return (f"<h3>AI opinion</h3><p class=m><b>No opinion: {html.escape(EXPLAIN.get(j['status'], j['status']))}.</b> "
                f"{html.escape(str(j.get('error', '')))}<br>Ask again: <code>python3 -m asarina.pipeline.judge "
                f"{html.escape(d)} --retry</code></p>")
    li = lambda xs: ''.join(f"<li>{html.escape(x)}</li>" for x in xs)
    return (f"<h3>AI opinion <span class=z>({html.escape(j['model'])}, advisory)</span></h3>"
            f"<p><b>{html.escape(j['verdict'])}</b> – real {j['p_real']:.2f}, transient {j['p_transient']:.2f}</p>"
            f"<ul>{li(j['reasons'])}</ul>" + (f"<p>Doubts:</p><ul>{li(j['doubts'])}</ul>" if j['doubts'] else '')
            + f"<p>Would decide it: {html.escape(j['decide'])}</p>")


def _insert(path, block):
    """Put block into the page between markers (replacing an earlier one), before </body>."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        s = f.read()
    s = re.sub(r'<!--judge-->.*?<!--/judge-->', '', s, flags=re.S)
    s = s.replace('</body>', f'<!--judge-->{block}<!--/judge--></body>', 1)
    with open(path, 'w') as f:
        f.write(s)


def write_pages(d, res):
    rows, bad = [], {}
    for cid, j in sorted(res.items(), key=lambda kv: -(kv[1].get('p_transient') or -1)):
        _insert(os.path.join(d, f"cand{int(cid):02d}.html"), section(j, d))
        if j.get('status') == 'ok':
            rows.append(f"<tr><td><a href='cand{int(cid):02d}.html'>{cid}</a></td><td>{html.escape(j['verdict'])}</td>"
                        f"<td>{j['p_real']:.2f}</td><td>{j['p_transient']:.2f}</td>"
                        f"<td>{html.escape(j['reasons'][0] if j['reasons'] else '')}</td></tr>")
        else:
            bad.setdefault(j['status'], []).append(cid)
    block = "<h3>AI opinion (advisory)</h3>"
    if bad:
        block += ''.join(f"<p class=m><b>No opinion for {len(v)} candidate(s): {html.escape(EXPLAIN.get(k, k))}.</b> "
                         f"Ask again: <code>python3 -m asarina.pipeline.judge {html.escape(d)} --retry</code></p>"
                         for k, v in bad.items())
    if rows:
        block += ("<table><tr><th>#</th><th>verdict</th><th>real</th><th>transient</th><th>main reason</th></tr>"
                  + ''.join(rows) + "</table>")
    _insert(os.path.join(d, 'index.html'), block)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('dir', help='an evidence directory (evidence.json and the candidate pages)')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--effort', default='medium', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    ap.add_argument('--top', type=int, default=0, help='only the N best-scored candidates (0: all)')
    ap.add_argument('--only', type=int, nargs='*', help='only these candidate ids')
    ap.add_argument('--retry', action='store_true', help='ask again only where there is no answer yet')
    ap.add_argument('--via', default='cli', choices=['cli', 'api'], help='claude -p (default) or the API')
    ap.add_argument('--claude', default='claude', help='the claude command (--via cli)')
    ap.add_argument('--key-file', help='a file with the API key (keep it outside the repository)')
    ap.add_argument('--dry-run', action='store_true', help='write the requests to DIR/judge-requests/ and stop')
    a = ap.parse_args(argv)
    d = os.path.abspath(a.dir)
    with open(os.path.join(d, 'evidence.json')) as f:
        ev = json.load(f)
    cands = ev['candidates'][:a.top] if a.top else ev['candidates']
    if a.only:
        cands = [c for c in ev['candidates'] if c['id'] in a.only]
    jp = os.path.join(d, 'judge.json')
    res = {}
    if os.path.exists(jp):
        with open(jp) as f:
            res = json.load(f).get('candidates', {})
    if a.retry:
        cands = [c for c in cands if res.get(str(c['id']), {}).get('status') != 'ok']
    if a.dry_run:
        os.makedirs(os.path.join(d, 'judge-requests'), exist_ok=True)
        for c in cands:
            msg = candidate_message(ev, c, d)
            with open(os.path.join(d, 'judge-requests', f"cand{c['id']:02d}.json"), 'w') as f:
                json.dump(dict(model=a.model, system=SYSTEM, text=[x['text'] for x in msg if x['type'] == 'text'],
                               images=sum(x['type'] == 'image' for x in msg)), f, indent=1)
        print(f"{len(cands)} request(s) in {os.path.join(d, 'judge-requests')}")
        return 0
    client = _client(a.key_file) if a.via == 'api' else None
    stop = None
    for c in cands:
        if stop:     # no point asking again with the same credentials
            res[str(c['id'])] = dict(stop)
            continue
        j = (judge_one(client, a.model, ev, c, d, a.effort) if a.via == 'api'
             else judge_cli(a.claude, a.model, ev, c, d))
        j['asked'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        res[str(c['id'])] = j
        if j['status'] in ('not authorised', 'no credit'):
            stop = j
        print(f"#{c['id']:3d} {j['status']:14s} " + (f"{j['verdict']:28s} real {j['p_real']:.2f} transient {j['p_transient']:.2f}"
                                                     if j['status'] == 'ok' else j.get('error', '')), flush=True)
    with open(jp, 'w') as f:
        json.dump(dict(schema='asarina-judge/1', model=a.model, candidates=res), f, indent=1)
    write_pages(d, res)
    nok = sum(j.get('status') == 'ok' for j in res.values())
    if stop:
        how = ("sign in to `claude` (run it once and /login)" if a.via == 'cli' else
               "set ANTHROPIC_API_KEY (or `ant auth login`, or --key-file)")
        print(f"NOT AUTHORISED or no credit: {EXPLAIN[stop['status']]}.  {how}, then: "
              f"python3 -m asarina.pipeline.judge {a.dir} --retry", file=sys.stderr)
    return 0 if nok == len(res) else 2


if __name__ == '__main__':
    sys.exit(main())
