/* Turns an Edgeboard slip into a SportyBet booking code. It holds no login, sees no stake and places no bet.
   Only pages on the ALLOW list can use it. */
const ALLOW = ['https://iamnawdir.github.io', 'http://localhost:8080'];
const API = 'https://www.sportybet.com/api/ng/orders/share', MAX = 30;
const ok = { eventId: /^sr:match:\d{1,12}$/, marketId: /^\d{1,9}$/, specifier: /^[\w=|:.+-]{0,120}$/, outcomeId: /^[\w:.+-]{1,60}$/ };

export default {
  async fetch(req) {
    const from = req.headers.get('Origin') || '', head = { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', Vary: 'Origin' };
    if (!ALLOW.includes(from)) return new Response('{"error":"This page is not allowed to use the relay."}', { status: 403, headers: head });
    Object.assign(head, { 'Access-Control-Allow-Origin': from, 'Access-Control-Allow-Methods': 'POST', 'Access-Control-Allow-Headers': 'Content-Type', 'Access-Control-Max-Age': '86400' });
    const say = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: head });
    if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers: head });
    if (req.method !== 'POST') return say({ error: 'Send a slip.' }, 405);
    let s; try { s = (await req.json()).selections; } catch { return say({ error: 'The slip could not be read.' }, 400); }
    if (!Array.isArray(s) || !s.length || s.length > MAX) return say({ error: `A slip needs 1 to ${MAX} selections.` }, 400);
    s = s.map(x => ({ eventId: String(x?.eventId ?? ''), marketId: String(x?.marketId ?? ''), specifier: String(x?.specifier ?? ''), outcomeId: String(x?.outcomeId ?? '') }));
    if (s.some(x => Object.keys(ok).some(k => !ok[k].test(x[k])))) return say({ error: 'A selection is not valid.' }, 400);
    let j; try {
      const r = await fetch(API, { method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'application/json', 'User-Agent': 'edgeboard relay (personal, low-rate)' }, body: JSON.stringify({ selections: s.map(x => ({ ...x, specifier: x.specifier || null })) }) });
      j = await r.json();
    } catch { return say({ error: 'SportyBet did not answer the relay.' }, 502); }
    const d = j.data || {}; if (!d.shareCode) return say({ error: /no market|invalid event/i.test(j.message || '') ? 'One of these options is no longer offered on SportyBet.' : 'SportyBet did not return a code.' }, 409);
    const legs = (d.outcomes || []).flatMap(e => e.markets.flatMap(m => m.outcomes.map(o => ({ eventId: e.eventId, marketId: m.id, specifier: m.specifier || '', outcomeId: o.id, odds: +o.odds || null, open: o.isActive === 1 }))));
    return say({ code: d.shareCode, legs });
  }
};
