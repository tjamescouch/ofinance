// Runs viewer/finance.mjs for the Python tests: jobs come in on stdin as {name: {do, ...}}, answers go out as JSON.
import * as f from '../viewer/finance.mjs';
import * as kernels from '../viewer/stochastic.sel.mjs';
import * as special from '../viewer/special.mjs';
import {parse, edit, toFragment, fromFragment} from '../viewer/deck.mjs';

const first = v => Array.from(v.slice(0, 64));
const DO = {
  price: ({deck}) => f.price(parse(deck)),
  frames: ({decks}) => { const memo = new Map(); return decks.map(d => f.frame(parse(d), memo)); },    // a drag, frame after frame
  book: ({deck, points}) => f.book(parse(deck), points),
  reweighted: ({deck, t, vol, n}) => { const d = parse(deck), {w, ...r} = f.reweighted(d, f.simulate(d.model, t, new f.Draws(n, d.mc.seed)), vol); return r; },
  parse: ({deck}) => { const d = parse(deck); return {legs: d.legs, model: d.model, notices: d.notices}; },
  paths: ({deck, t, scheme, n = 4096}) => { const s = f.simulate(parse(deck).model, t, new f.Draws(n, 1), scheme); return s.S.map(first); },
  forward: ({deck, T}) => { const {rows, ...r} = f.fokkerPlanck(parse(deck).model, T); return {...r, x: Array.from(r.x), p: Array.from(r.p)}; },
  hedge: ({deck}) => f.hedge(parse(deck)).runs.map(({pnl, ...r}) => r),
  calibrate: ({deck}) => f.calibrate(parse(deck)),
  kernel: ({name, args}) => args.map(a => kernels[name](...a)),
  special: ({name, args}) => args.map(special[name]),
  iv: ({args}) => args.map(a => f.impliedVol(...a)),
  edit: ({deck, edits}) => edits.reduce((t, e) => edit(t, ...e), deck),
  fragment: ({deck}) => fromFragment(toFragment(deck)),
};
let text = '';
for await (const c of process.stdin) text += c;
const out = {};
for (const [name, job] of Object.entries(JSON.parse(text))) {
  try { out[name] = DO[job.do](job); } catch (e) { out[name] = {error: e.message, refused: e.constructor.name === 'Refused', stack: e.constructor.name === 'Refused' ? undefined : e.stack}; }
}
process.stdout.write(JSON.stringify(out, (_, v) => ArrayBuffer.isView(v) ? Array.from(v) : v));
