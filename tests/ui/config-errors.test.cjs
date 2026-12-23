// Run from repository root: node --test tests/ui/config-errors.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = ('window.EMHASS_UI_EN = ' + JSON.stringify(JSON.parse(fs.readFileSync('src/emhass/static/locales/en.json', 'utf8')).ui) + ';') + '\n' + fs.readFileSync('src/emhass/static/configuration_script.js', 'utf8');

function setup(fetchImpl, { box = null } = {}) {
  // as in a browser, setting textContent empties the element
  const el = () => ({ style: {}, innerHTML: '', _text: '', children: [], classList: { add() {}, remove() {} },
    get textContent() { return this._text; }, set textContent(v) { this._text = v; this.children = []; },
    get lastChild() { return this.children[this.children.length - 1]; },
    appendChild(child) { this.children.push(child); return child; }, addEventListener() {} });
  const nodes = {};
  for (const id of ['alert', 'alert-text', 'server-changes', 'loader']) nodes[id] = el();
  const calls = [];
  const ctx = { window: {}, console, setTimeout: () => 0, Response, AbortSignal: { timeout: () => undefined },
    document: { getElementById: id => (id === 'config-box' ? box : nodes[id] || null), getElementsByClassName: () => [],
      createElement: () => el(), createTextNode: text => ({ textContent: text }) },
    fetch: async (url, options) => { calls.push({ url, options }); return fetchImpl(url, options); } };
  vm.createContext(ctx); vm.runInContext(source, ctx);
  return { ctx, nodes, calls };
}
const setConfigCalls = s => s.calls.filter(c => c.url === 'set-config');

test('saving with neither a list nor a box view reports it and sends nothing', async () => {
  const s = setup(async () => new Response('[]', { status: 200 }));
  await s.ctx.saveConfiguration({});
  assert.deepEqual(setConfigCalls(s), []);
  assert.match(s.nodes['alert-text'].textContent, /verifying box or list view/);
});

test('errorAlert shows its text at once and is not a promise', () => {
  const s = setup(async () => null);
  const result = s.ctx.errorAlert('x');
  assert.notEqual(typeof (result && result.then), 'function');
  assert.match(s.nodes['alert-text'].textContent, /x/);
});

test('yamlToJson: a failed request is reported, not thrown', async () => {
  const s = setup(async () => { throw new TypeError('Failed to fetch'); }, { box: { value: 'a: 1' } });
  await s.ctx.yamlToJson();
  assert.equal(s.nodes.alert.style.display, 'block');
  assert.match(s.nodes['alert-text'].textContent, /Unable to convert the YAML: Failed to fetch/);
});

test('yamlToJson: a reply that is not JSON reports its HTTP status', async () => {
  const s = setup(async () => new Response('<html>Bad Gateway</html>', { status: 502 }), { box: { value: 'a: 1' } });
  await s.ctx.yamlToJson();
  assert.match(s.nodes['alert-text'].textContent, /HTTP 502/);
});

test('yamlToJson: the request carries a timeout signal option and the converted JSON fills the box', async () => {
  const box = { value: 'a: 1' };
  const s = setup(async () => new Response('{"a":1}', { status: 200 }), { box });
  await s.ctx.yamlToJson();
  assert.ok('signal' in s.calls[0].options);
  assert.equal(JSON.parse(box.value).a, 1);
});

const FAILURES = [async () => { throw new TypeError('Failed to fetch'); },
  async () => new Response('x', { status: 500 })];
const UNAVAILABLE = /could not be checked/;
const unavailableNotes = box => box.children.filter(c => c.className === 'server-changes-unavailable');

test('loadServerChanges: a failed first request shows that the status is unavailable', async () => {
  for (const reply of FAILURES) {
    const s = setup(reply);
    const box = s.nodes['server-changes'];
    box.style.display = 'none'; // as the page is served
    await s.ctx.loadServerChanges();
    assert.equal(box.style.display, 'block');
    assert.equal(unavailableNotes(box).length, 1);
    assert.match(unavailableNotes(box)[0].textContent, UNAVAILABLE);
  }
});

test('loadServerChanges: a failed refresh keeps a notice already shown and says it may be out of date, once', async () => {
  let fail = false;
  const held = { items: [{ key: 'k', label: 'InfluxDB', confirmed: 'https://a', named: 'https://b', change: {}, can_confirm: true }],
    may_confirm: true, record_unreadable: false };
  const s = setup(async () => { if (fail) throw new TypeError('Failed to fetch'); return new Response(JSON.stringify(held), { status: 200 }); });
  const box = s.nodes['server-changes'];
  await s.ctx.loadServerChanges();
  const shown = box.children.length;
  assert.ok(shown > 0 && unavailableNotes(box).length === 0);
  fail = true;
  await s.ctx.loadServerChanges();
  await s.ctx.loadServerChanges();
  assert.equal(box.style.display, 'block');
  assert.equal(box.children.length, shown + 1, 'the notice stays, with one unavailable line');
  assert.equal(unavailableNotes(box).length, 1);
  // recovery: the next answer replaces the box, with no unavailable line left
  fail = false;
  await s.ctx.loadServerChanges();
  assert.equal(box.children.length, shown);
  assert.equal(unavailableNotes(box).length, 0);
  assert.equal(box.style.display, 'block');
});

test('loadServerChanges: a successful answer with nothing held is not the unavailable state', async () => {
  const s = setup(async () => new Response('{"items":[],"record_unreadable":false}', { status: 200 }));
  const box = s.nodes['server-changes'];
  box.style.display = 'block';
  await s.ctx.loadServerChanges();
  assert.equal(box.style.display, 'none');
  assert.equal(box.children.length, 0);
});

test('loadServerChanges: recovery after a failed first request replaces the unavailable line', async () => {
  let fail = true;
  const s = setup(async () => { if (fail) throw new TypeError('Failed to fetch'); return new Response('{"items":[],"record_unreadable":false}', { status: 200 }); });
  const box = s.nodes['server-changes'];
  await s.ctx.loadServerChanges();
  assert.equal(unavailableNotes(box).length, 1);
  fail = false;
  await s.ctx.loadServerChanges();
  assert.equal(box.style.display, 'none');
  assert.equal(box.children.length, 0);
});

// An answer the page cannot read is the same as no answer: it keeps what is shown and says so
const HELD = { items: [{ key: 'k', label: 'InfluxDB', confirmed: 'https://a', named: 'https://b', change: {}, can_confirm: true }],
  may_confirm: true, record_unreadable: false };
const MALFORMED = ['{"items":[null]}', '{"items":[{"label":"x"},null]}', '{}', '{"items":"x"}', '[]', 'null'];

test('loadServerChanges: an answer it cannot read keeps a notice already shown, whole, and says it may be out of date', async () => {
  let reply = JSON.stringify(HELD);
  const s = setup(async () => new Response(reply, { status: 200 }));
  const box = s.nodes['server-changes'];
  await s.ctx.loadServerChanges();
  const shown = box.children.slice();
  assert.ok(shown.length > 0);
  for (const bad of MALFORMED) {
    reply = bad;
    await assert.doesNotReject(s.ctx.loadServerChanges(), bad);
    assert.equal(box.style.display, 'block', bad);
    assert.deepEqual(box.children.slice(0, shown.length), shown, `${bad}: the notice is not touched`);
    assert.equal(unavailableNotes(box).length, 1, bad);
  }
  // recovery: the next readable answer replaces the box
  reply = JSON.stringify(HELD);
  await s.ctx.loadServerChanges();
  assert.equal(box.children.length, shown.length);
  assert.equal(unavailableNotes(box).length, 0);
  assert.equal(box.style.display, 'block');
});

test('loadServerChanges: an answer it cannot read is unavailable, not "nothing held"', async () => {
  for (const bad of MALFORMED) {
    const s = setup(async () => new Response(bad, { status: 200 }));
    const box = s.nodes['server-changes'];
    box.style.display = 'none';
    await s.ctx.loadServerChanges();
    assert.equal(box.style.display, 'block', bad);
    assert.equal(unavailableNotes(box).length, 1, bad);
  }
});

test('a saved configuration is reported saved whatever the held-server answer after it', async () => {
  for (const held of [...MALFORMED, 'not json']) {
    const s = setup(async url => (url === 'set-config' ? new Response('[]', { status: 200 }) : new Response(held, { status: 200 })),
      { box: { value: '{}' } });
    const reported = [];
    s.ctx.showChangeStatus = (status) => reported.push(status);
    await s.ctx.saveConfiguration({});
    assert.deepEqual(reported, [200], held);
    assert.equal(setConfigCalls(s).length, 1);
  }
});

test('a save is reported saved and the held-server notice is shown after it, then replaced when it is confirmed', async () => {
  let held = JSON.stringify(HELD);
  const s = setup(async url => (url === 'set-config' ? new Response('[]', { status: 200 }) : new Response(held, { status: 200 })),
    { box: { value: '{}' } });
  const reported = [];
  s.ctx.showChangeStatus = (status, log) => reported.push(status);
  await s.ctx.saveConfiguration({});
  const box = s.nodes['server-changes'];
  assert.deepEqual(reported, [200]);
  assert.equal(box.style.display, 'block');
  assert.ok(box.children.length > 0);
  held = '{"items":[],"record_unreadable":false}';
  await s.ctx.saveConfiguration({});
  assert.deepEqual(reported, [200, 200]);
  assert.equal(box.style.display, 'none');
});

test('a saved configuration is reported saved even when showing the held-server notice throws', async () => {
  const s = setup(async () => new Response('[]', { status: 200 }), { box: { value: '{}' } });
  const reported = [];
  s.ctx.showChangeStatus = (status) => reported.push(status);
  s.ctx.loadServerChanges = async () => { throw new Error('x'); };
  await assert.rejects(s.ctx.saveConfiguration({}), /x/);
  assert.deepEqual(reported, [200], 'the save is reported once, as saved');
});
