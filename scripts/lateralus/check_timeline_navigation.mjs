import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

// Uses the rehearsal snapshot. No audio analysis or playback required.
const browser = await chromium.launch({headless:true});
try {
 const page = await browser.newPage({viewport:{width:1600,height:1000}});
 const errors = [];
 page.on('pageerror', error => errors.push(error.message));
 await page.goto((process.argv[2] ?? 'http://127.0.0.1:3191') + '/choreography');
 await page.waitForSelector('#grid td[data-row]');
 const search = page.locator('#lane-search');
 const visible = page.locator('#grid tbody tr:not([hidden])');
 const total = await visible.count();
 await search.fill('  ZOOM chorus  ');
 const found = await visible.count();
 assert(found > 1 && found < total);
 await search.press('Enter');
 assert.equal(await page.locator('#lane-count').textContent(), '1 of ' + found);
 await search.press('Shift+Enter');
 assert.equal(await page.locator('#lane-count').textContent(), found + ' of ' + found);
 await page.locator('#lane-next').click();
 assert.equal(await visible.first().evaluate(row => row.classList.contains('search-hit')), true);
 await search.fill('Linear');
 assert.equal(await visible.count(), 0);
 assert(await page.locator('#lane-next').isDisabled());
 await search.fill('center');
 await page.locator('#lane-filters button[data-group="seed"]').click({modifiers:['Shift']});
 assert.equal(await visible.count(), 0);
 await page.locator('#show-all-lanes').click();
 assert(await visible.count() >= 2);
 await page.locator('#lane-clear').click();
 assert.equal(await visible.count(), total);

 const cell = (row,scene) => page.locator('#grid td[data-row="'+row+'"][data-scene="'+scene+'"]');
 await page.locator('#lane-filters button[data-group="seed"]').click();
 await cell(3,0).focus();
 await page.keyboard.press('ArrowRight');
 await page.keyboard.press('ArrowDown');
 assert(await cell(8,1).evaluate(node => node === document.activeElement));
 await page.keyboard.press('Home');
 assert(await cell(8,0).evaluate(node => node === document.activeElement));
 await page.keyboard.press('Enter');
 assert(await cell(8,0).evaluate(node => node === document.activeElement && node.classList.contains('selected')));
 await search.fill('zoom');
 await page.locator('[data-jump="crossover_low_hz crossover_high_hz"]').first().press('Space');
 assert.equal(await search.inputValue(), '');
 assert(await cell(15,0).isVisible());
 assert.deepEqual(errors, []);
 console.log('Timeline navigation passed across ' + total + ' lanes');
} finally {
 await browser.close();
}
