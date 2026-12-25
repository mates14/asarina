#!/usr/bin/env python3
"""flowmap - the processing flow (docs/flow.yaml) as a page: a swimlane diagram, one lane per
machine, data flowing left to right, and the table of every step (what, what starts it, code,
output, log).  Only the standard library and PyYAML; the SVG is drawn here (no graphviz).

  python3 -m asarina.pipeline.flowmap docs/flow.yaml -o ~/public_html/trigger/flow
"""
import argparse, html, json, os, sys, time

NW, NH = 236, 50          # node box
CX, GY = 290, 14          # column pitch, gap between boxes stacked in a lane
LANE_PAD, LEFT = 16, 150  # lane padding, the lane labels' column
e = html.escape


def load(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def layout(doc):
    nodes = {n['id']: n for n in doc['nodes']}
    for n in nodes.values():
        n['to'] = n.get('to') or {}
        for t in n['to']:
            if t not in nodes:
                raise SystemExit(f"flowmap: {n['id']} -> {t}: no such node")
    # column: the longest path from a source (the flow goes left to right)
    col = {}

    def depth(i, seen=()):
        if i in col:
            return col[i]
        if i in seen:
            raise SystemExit(f"flowmap: a cycle through {i}")
        preds = [p for p, n in nodes.items() if i in n['to']]
        col[i] = 1 + max((depth(p, seen + (i,)) for p in preds), default=-1)
        return col[i]
    for i in nodes:
        depth(i)
    # rows inside a lane: the nodes of one lane and column stacked
    hosts = [h['id'] for h in doc['hosts']]
    slot, lane_rows = {}, {h: 1 for h in hosts}
    for h in hosts:
        for c in sorted({col[i] for i, n in nodes.items() if n['host'] == h}):
            ids = [i for i, n in nodes.items() if n['host'] == h and col[i] == c]
            for k, i in enumerate(ids):
                slot[i] = k
            lane_rows[h] = max(lane_rows[h], len(ids))
    lane_y, y = {}, 0
    for h in hosts:
        lane_y[h] = y
        y += lane_rows[h] * (NH + GY) - GY + 2 * LANE_PAD
    pos = {}
    for i, n in nodes.items():
        h = n['host']
        x = LEFT + col[i] * CX
        yy = lane_y[h] + LANE_PAD + slot[i] * (NH + GY)
        # a lone box in a tall lane: centred
        ids = [j for j in nodes if nodes[j]['host'] == h and col[j] == col[i]]
        free = lane_rows[h] - len(ids)
        yy += free * (NH + GY) / 2
        pos[i] = (x, yy)
    width = LEFT + (max(col.values()) + 1) * CX
    return nodes, pos, lane_y, lane_rows, width, y


def svg(doc, nodes, pos, lane_y, lane_rows, width, height):
    flows = doc.get('flows') or {}
    colour = lambda f: (flows.get(f) or {}).get('colour', '#888')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           f'font-family="system-ui,sans-serif" font-size="12">',
           '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>']
    for k, h in enumerate(doc['hosts']):
        y0 = lane_y[h['id']]
        hh = lane_rows[h['id']] * (NH + GY) - GY + 2 * LANE_PAD
        out.append(f'<rect class="lane" x="0" y="{y0}" width="{width}" height="{hh}" fill="{"#f4f6f8" if k % 2 else "#fbfcfd"}"/>')
        out.append(f'<text x="10" y="{y0 + hh / 2 - 4}" font-weight="600">{e(h["label"])}</text>')
        if h.get('note'):
            out.append(f'<title>{e(h["note"])}</title>')
    # edges under the boxes
    for i, n in nodes.items():
        x1, y1 = pos[i][0] + NW, pos[i][1] + NH / 2
        for t, how in n['to'].items():
            x2, y2 = pos[t][0], pos[t][1] + NH / 2
            dx = max(40, (x2 - x1) / 2)
            out.append(f'<path class="edge" data-a="{e(i)}" data-b="{e(t)}" d="M{x1},{y1} C{x1 + dx},{y1} {x2 - dx},{y2} {x2},{y2}" '
                       f'fill="none" stroke="{colour(n.get("flow"))}" stroke-width="1.6" opacity="0.75" marker-end="url(#ar)">'
                       f'<title>{e(n["label"])} → {e(nodes[t]["label"])}: {e(str(how))}</title></path>')
    for i, n in nodes.items():
        x, y = pos[i]
        c = colour(n.get('flow'))
        start = str(n.get('start') or '')
        out.append(f'<g class="node" data-id="{e(i)}" transform="translate({x},{y})" style="cursor:pointer">'
                   f'<rect width="{NW}" height="{NH}" rx="6" fill="#fff" stroke="{c}" stroke-width="2"/>'
                   f'<rect width="6" height="{NH}" rx="3" fill="{c}"/>'
                   f'<text x="12" y="20" font-weight="600">{e(n["label"][:36])}</text>'
                   f'<text x="12" y="38" fill="#666" font-size="11">{e(start.split(" (")[0][:34])}</text>'
                   f'<title>{e(n.get("what") or "")}</title></g>')
    out.append('</svg>')
    return '\n'.join(out)


def table(doc, nodes):
    flows = doc.get('flows') or {}
    rows = []
    for h in doc['hosts']:
        ids = [i for i, n in nodes.items() if n['host'] == h['id']]
        if not ids:
            continue
        rows.append(f'<tr class="host"><th colspan="6">{e(h["label"])}'
                    + (f' <span class="mut">— {e(h["note"])}</span>' if h.get('note') else '') + '</th></tr>')
        for i in ids:
            n = nodes[i]
            to = '<br>'.join(f'→ <a href="#n-{e(t)}">{e(nodes[t]["label"])}</a> <span class="mut">{e(str(v))}</span>'
                             for t, v in n['to'].items())
            f = flows.get(n.get('flow')) or {}
            rows.append(f'<tr id="n-{e(i)}"><td><span class="dot" style="background:{f.get("colour", "#888")}"></span>'
                        f'<b>{e(n["label"])}</b></td><td>{e(n.get("what") or "")}</td><td>{e(str(n.get("start") or ""))}</td>'
                        f'<td><code>{e(str(n.get("code") or ""))}</code></td>'
                        f'<td><code>{e(str(n.get("out") or ""))}</code>'
                        + (f'<br><span class="mut">log</span> <code>{e(str(n["log"]))}</code>' if n.get('log') else '')
                        + f'</td><td>{to}</td></tr>')
    return ('<table><tr><th>step</th><th>what</th><th>started by</th><th>code</th><th>writes</th><th>to</th></tr>'
            + '\n'.join(rows) + '</table>')


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Processing flow</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;color:#222}} h1{{font-size:1.25em}}
.wrap{{overflow-x:auto;border:1px solid #ddd}} .mut{{color:#777}}
table{{border-collapse:collapse;margin-top:16px;width:100%}} td,th{{border-bottom:1px solid #e3e3e3;padding:4px 6px;vertical-align:top;text-align:left;font-size:88%}}
tr.host th{{background:#eef1f4;padding-top:10px}} code{{font-size:92%}} .dot{{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:6px}}
.leg span{{margin-right:14px}} tr:target{{background:#fff6cc}}
svg .dim{{opacity:.12}} svg .hl path, svg path.hl{{stroke-width:3;opacity:1}}
</style></head><body>
<h1>Processing flow: frames to trigger pages and the photometric archive</h1>
<p class="mut">From <code>{src}</code> (asarina repo), drawn {when}. Lanes: the machines; boxes: a program or a store;
arrows: how the data gets there (hover). Click a box: its connections, and its row below.</p>
<p class="leg">{legend}</p>
<div class="wrap">{svg}</div>
{table}
<script>
const svg=document.querySelector('svg');
svg.addEventListener('click',ev=>{{
  const g=ev.target.closest('.node'); const all=svg.querySelectorAll('.node,.edge');
  if(!g){{all.forEach(x=>x.classList.remove('dim','hl'));return}}
  const id=g.dataset.id, keep=new Set([id]);
  svg.querySelectorAll('.edge').forEach(p=>{{const on=p.dataset.a===id||p.dataset.b===id;
    p.classList.toggle('dim',!on);p.classList.toggle('hl',on);if(on){{keep.add(p.dataset.a);keep.add(p.dataset.b)}}}});
  svg.querySelectorAll('.node').forEach(n=>n.classList.toggle('dim',!keep.has(n.dataset.id)));
  location.hash='n-'+id;
}});
</script></body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('flow', help='docs/flow.yaml')
    ap.add_argument('-o', '--out', required=True, help='directory for index.html')
    a = ap.parse_args(argv)
    doc = load(a.flow)
    nodes, pos, lane_y, lane_rows, width, height = layout(doc)
    legend = ' '.join(f'<span><span class="dot" style="background:{f["colour"]}"></span>{e(f["label"])}</span>'
                      for f in (doc.get('flows') or {}).values())
    os.makedirs(a.out, exist_ok=True)
    page = PAGE.format(src=e(os.path.basename(a.flow)), when=time.strftime('%Y-%m-%d %H:%M'), legend=legend,
                       svg=svg(doc, nodes, pos, lane_y, lane_rows, width, height), table=table(doc, nodes))
    p = os.path.join(a.out, 'index.html')
    with open(p + '.tmp', 'w') as f:
        f.write(page)
    os.chmod(p + '.tmp', 0o644)
    os.replace(p + '.tmp', p)
    print(f'{len(nodes)} steps, {sum(len(n["to"]) for n in nodes.values())} links -> {p}')


if __name__ == '__main__':
    sys.exit(main())
