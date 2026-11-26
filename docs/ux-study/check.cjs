// DOM/state checks only. These do not test layout, accessibility, or user behaviour.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const appModules = path.resolve(__dirname, '../../app/node_modules');
const { JSDOM, VirtualConsole } = require(path.join(appModules, 'jsdom'));
const FakeTimers = require(path.join(appModules, '@sinonjs/fake-timers'));
const html = fs.readFileSync(path.join(__dirname, 'index.html'), 'utf8');
const errors = [];
function open(concept, scenario = 'possible', stored, storageBlocked = false) {
  let clock;
  const virtualConsole = new VirtualConsole();
  virtualConsole.on('jsdomError', error => errors.push(error.message));
  const dom = new JSDOM(html, { url: `https://prototype.invalid/?concept=${concept}&scenario=${scenario}`, runScripts: 'dangerously', virtualConsole,
    beforeParse(window) {
      window.scrollTo = () => {};
      window.fetch = () => { throw new Error('Prototype must not make requests'); };
      window.navigator.mediaDevices = { getUserMedia: () => { throw new Error('Prototype must not capture audio'); } };
      if (stored) window.localStorage.setItem(`vazam-concept-study-v1-${concept}`, JSON.stringify(stored));
      if (storageBlocked) Object.defineProperty(window, 'localStorage', { get() { throw new Error('Storage blocked'); } });
      clock = FakeTimers.withGlobal(window).install({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });
    }
  });
  const click = action => { const element = dom.window.document.querySelector(`[data-action="${action}"]`); assert.ok(element, `Missing action ${action}`); element.click(); };
  const screen = () => dom.window.location.hash.slice(1);
  const text = () => dom.window.document.querySelector('#root').textContent;
  const close = () => { clock.uninstall(); dom.window.close(); };
  return { dom, clock, click, screen, text, close };
}
(async () => {
  for (const concept of ['A', 'B']) {
    for (const scenario of ['possible', 'none', 'offline']) {
      const p = open(concept, scenario);
      assert.ok(p.text().includes(concept === 'A' ? 'Who’s that voice?' : 'One voice.'));
      p.click('record'); assert.equal(p.screen(), 'recording');
      await p.clock.tickAsync(1000); assert.equal(p.dom.window.document.querySelector('#clock').textContent, '0:01');
      p.click('finish'); assert.equal(p.screen(), 'processing');
      await p.clock.tickAsync(1200); assert.equal(p.screen(), scenario === 'possible' ? 'result' : scenario);
      if (scenario === 'possible') {
        assert.ok(p.text().includes('We’re not certain'));
        p.click('favourite'); assert.equal(p.dom.window.document.querySelector('[data-action="favourite"]').getAttribute('aria-pressed'), 'true');
        p.click('krillin'); assert.ok(p.text().includes('not an identification'));
        p.click('actor'); assert.ok(p.text().includes('Selected roles'));
      }
      p.click('collection');
      assert.ok(p.text().includes(scenario === 'possible' ? '★ Favourite' : scenario === 'none' ? 'No match this time' : 'Connection interrupted'));
      const stored = JSON.parse(p.dom.window.localStorage.getItem(`vazam-concept-study-v1-${concept}`));
      p.close();
      const restored = open(concept, scenario, stored); restored.click('collection');
      assert.ok(!restored.text().includes('Your first discovery starts'));
      if (scenario === 'possible') { restored.click('result'); assert.equal(restored.dom.window.document.querySelector('[data-action="favourite"]').getAttribute('aria-pressed'), 'true'); }
      restored.close();
    }
    const cancelled = open(concept); cancelled.click('record'); cancelled.click('finish'); cancelled.click('listen');
    await cancelled.clock.tickAsync(20000); assert.equal(cancelled.screen(), 'listen');
    cancelled.click('collection'); assert.ok(cancelled.text().includes('Your first discovery starts'));
    cancelled.close();
    const back = open(concept); back.click('record'); back.click('finish'); await back.clock.tickAsync(1200);
    back.dom.window.history.back(); await new Promise(resolve => setTimeout(resolve, 20)); await back.clock.tickAsync(3000);
    assert.notEqual(back.screen(), 'result'); assert.notEqual(back.screen(), 'processing');
    back.close();
  }
  const automatic = open('A'); automatic.click('record'); await automatic.clock.tickAsync(16200); assert.equal(automatic.screen(), 'result'); automatic.close();
  const restricted = open('A', 'possible', null, true); restricted.click('record'); restricted.click('finish'); await restricted.clock.tickAsync(1200); restricted.click('favourite'); restricted.click('collection'); assert.ok(restricted.text().includes('★ Favourite')); assert.ok(restricted.text().includes('storage is unavailable')); restricted.close();
  assert.deepEqual(errors, []);
  console.log('PASS: A/B × possible/no-match/offline; saved state; favourite semantics; nested credits; cancellation; browser Back; 15s simulated cutoff; unavailable storage. DOM checks only.');
})().catch(error => { console.error(error); process.exitCode = 1; });
