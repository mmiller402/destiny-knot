// ==UserScript==
// @name         Destiny Knot reasoning
// @namespace    destiny-knot
// @version      0.2
// @description  Shows the Destiny Knot bot's reasoning (search payoff tables, worlds, win %) inside Pokemon Showdown, live and in replays. Needs src/python/reasoning_server.py running.
// @match        https://play.pokemonshowdown.com/*
// @match        https://*.psim.us/*
// @match        https://replay.pokemonshowdown.com/*
// @grant        GM_xmlhttpRequest
// @grant        unsafeWindow
// @connect      127.0.0.1
// @run-at       document-idle
// ==/UserScript==

/*
 * The panel is off until the "DK" button is clicked (the setting is remembered per site). While off
 * it requests nothing. Data comes only from the reasoning server on this computer (127.0.0.1).
 *
 * It follows the battle's displayed turn: live, the bot's latest decision, and while it is still
 * thinking, its current mix (updated about every 2 s); after a game (rewinding
 * in the battle room) or in a replay, the turn being shown. The same file runs as a userscript
 * (Tampermonkey: GM_xmlhttpRequest) and as a plain script on the server's own replay pages.
 */
(function () {
	'use strict';
	const W = typeof unsafeWindow !== 'undefined' ? unsafeWindow : window;
	if (W.__dkReasoning) return;
	W.__dkReasoning = true;

	const SERVER = 'http://127.0.0.1:8765';
	const ON_SERVER = !!W.DK_CONTEXT;  // the reasoning server's own replay pages (127.0.0.1 or localhost)
	const STORE = 'dkReasoningPanel';
	// Sequential blue, light -> dark (win % in the heatmap)
	// Categorical slots 1-4 (blue, orange, aqua, yellow) for the options in the mix-over-time chart
	const SERIES = {light: ['#257de0', '#f47230', '#00b894', '#f2a600'], dark: ['#338ced', '#e76624', '#00a888', '#d28e05']};
	const RAMP = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced',
		'#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e'];

	const settings = Object.assign({on: false, left: null, top: 70, width: 620, height: 640, bot: null, scale: 'relative'},
		JSON.parse(localStorage.getItem(STORE) || '{}'));
	const save = () => localStorage.setItem(STORE, JSON.stringify(settings));

	// UI state (not saved)
	const ui = {key: '', data: null, fetching: false, fetchedAt: 0, turn: null, decision: 0, world: 0, cell: null, rendered: '',
		live: null, liveFetching: false, liveFetchedAt: 0};

	// ---------------------------------------------------------------------------------------
	// data

	function request(path) {
		if (ON_SERVER) return fetch(path).then(r => r.json());
		if (typeof GM_xmlhttpRequest === 'function') {
			return new Promise((resolve, reject) => GM_xmlhttpRequest({
				method: 'GET', url: SERVER + path,
				onload: r => { try { resolve(JSON.parse(r.responseText)); } catch (e) { reject(e); } },
				onerror: reject, ontimeout: reject, timeout: 5000,
			}));
		}
		return fetch(SERVER + path).then(r => r.json());
	}

	/** The battle on screen: {server, tag, battle, replay} or null. */
	function current() {
		if (W.DK_CONTEXT && W.Replays && W.Replays.battle) {
			return {server: W.DK_CONTEXT.server, tag: W.DK_CONTEXT.tag, battle: W.Replays.battle, replay: true};
		}
		if (W.PS && W.PS.rooms) {  // the new (Preact) client
			for (const room of [W.PS.room, W.PS.leftPanel, W.PS.rightPanel]) {
				if (room && room.battle && room.id && room.id.startsWith('battle-')) {
					const server = W.PS.server && W.PS.server.id === 'showdown' ? 'showdown' : 'local';
					return {server, tag: room.id, battle: room.battle, replay: false};
				}
			}
			return null;
		}
		if (W.app && W.app.rooms) {  // the classic client
			for (const room of [W.app.curRoom, W.app.curSideRoom]) {
				if (room && room.battle && room.id && room.id.startsWith('battle-')) {
					const server = W.Config && W.Config.server && W.Config.server.id === 'showdown' ? 'showdown' : 'local';
					return {server, tag: room.id, battle: room.battle, replay: false};
				}
			}
			return null;
		}
		if (location.hostname === 'replay.pokemonshowdown.com' && W.battle && W.battle.id) {
			return {server: 'showdown', tag: W.battle.id, battle: W.battle, replay: true};
		}
		return null;
	}

	function poll() {
		if (!settings.on) return;
		const ctx = current();
		const key = ctx ? ctx.server + '|' + ctx.tag : '';
		if (key !== ui.key) {
			Object.assign(ui, {key, data: null, fetchedAt: 0, turn: null, decision: 0, world: 0, cell: null, live: null, liveFetchedAt: 0});
		}
		const live = ctx && !ctx.replay && !ctx.battle.ended;
		if (!live) ui.live = null;
		else if (Date.now() - ui.liveFetchedAt > 1000 && !ui.liveFetching) {  // the search being run right now
			ui.liveFetching = true;
			request(`/api/live?server=${encodeURIComponent(ctx.server)}&tag=${encodeURIComponent(ctx.tag)}`)
				.then(data => { if (ui.key === key) ui.live = data.live || null; })
				.catch(() => {})
				.finally(() => { ui.liveFetching = false; ui.liveFetchedAt = Date.now(); render(ctx); });
		}
		const due = Date.now() - ui.fetchedAt > (live || !ui.data ? 2000 : 15000);
		if (ctx && due && !ui.fetching) {
			ui.fetching = true;
			request(`/api/battle?server=${encodeURIComponent(ctx.server)}&tag=${encodeURIComponent(ctx.tag)}`)
				.then(data => { ui.data = data; ui.error = null; })
				.catch(() => { ui.error = `Can't reach the reasoning server (${SERVER}). Start src/python/reasoning_server.py.`; })
				.finally(() => { ui.fetching = false; ui.fetchedAt = Date.now(); render(ctx); });
		}
		render(ctx);
	}

	// ---------------------------------------------------------------------------------------
	// helpers

	const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
	const pct = v => (v == null ? '' : (v * 100 < 1 && v > 0 ? (v * 100).toFixed(2) : (v * 100).toFixed(1)));
	const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;

	function decisionValue(r) {
		if (r.search && r.search.worlds && r.search.worlds.length) {
			const ws = r.search.worlds, total = ws.reduce((a, w) => a + (w.weight || 1), 0);
			return ws.reduce((a, w) => a + (w.weight || 1) * w.value_before, 0) / total;
		}
		return typeof r.value === 'number' ? r.value : null;
	}

	function rampColor(t) {
		const i = Math.max(0, Math.min(RAMP.length - 1, Math.round(t * (RAMP.length - 1))));
		return {bg: RAMP[i], ink: i >= 7 ? '#ffffff' : '#191919'};
	}

	function hpText(changes) {
		if (!changes || !changes.length) return 'no HP changes';
		return changes.map(([name, a, b]) => `${esc(name)} ${a}→${b}%${b === 0 ? ' (fainted)' : ''}`).join(', ');
	}

	// ---------------------------------------------------------------------------------------
	// rendering

	function render(ctx) {
		const root = panel();
		root.classList.toggle('dk-dark', isDark());
		root.style.display = settings.on ? '' : 'none';
		toggleButton().classList.toggle('dk-active', settings.on);
		if (!settings.on) return;
		const body = root.querySelector('.dk-body');
		let html;
		if (!ctx) {
			html = '<p class="dk-muted">Open a battle or a replay to see the bot\'s reasoning.</p>';
		} else if (ui.error) {
			html = `<p class="dk-muted">${esc(ui.error)}</p>`;
		} else if (!ui.data) {
			html = '<p class="dk-muted">Loading…</p>';
		} else {
			html = renderBattle(ctx);
		}
		if (html !== ui.rendered) {
			const scroll = body.scrollTop;
			body.innerHTML = html;
			body.scrollTop = scroll;
			ui.rendered = html;
		}
	}

	function renderBattle(ctx) {
		const bots = Object.keys(ui.data.bots || {});
		for (const b of Object.keys(ui.live || {})) if (!bots.includes(b) && ui.data.bots) bots.push(b);
		if (!bots.length) return `<p class="dk-muted">No logged decisions for ${esc(ctx.tag)} (${esc(ctx.server)} server).</p>`;
		if (!bots.includes(settings.bot)) settings.bot = bots[0];
		const records = ui.data.bots[settings.bot] || [];
		const thinking = ui.live && ui.live[settings.bot];
		if (!records.length) return renderLive(thinking);
		const first = records[0];
		const turn = ctx.battle.turn || 0;
		if (turn !== ui.turn) Object.assign(ui, {turn, decision: 0, cell: null});

		let html = '<div class="dk-row">';
		html += bots.length > 1
			? bots.map(b => `<button class="dk-tab${b === settings.bot ? ' dk-sel' : ''}" data-bot="${esc(b)}">${esc(b)}</button>`).join('')
			: `<b>${esc(settings.bot)}</b>`;
		html += ` <span class="dk-muted">(${esc(first.role || '?')}) vs ${esc(first.opponent || '?')}</span></div>`;
		html += renderChart(records, turn, ctx);

		const result = records.find(r => r.kind === 'result');
		const atTurn = records.filter(r => r.turn === turn && ['turn', 'replacement', 'rejected'].includes(r.kind));
		const liveNow = thinking && thinking.turn === turn && !ctx.battle.ended;
		if (liveNow) html += renderLive(thinking);
		if (turn === 0) {
			const tp = records.find(r => r.kind === 'team preview');
			html += tp ? `<h3>Team preview</h3><p>Leads <b>${tp.leads.map(esc).join(', ')}</b>; back ${tp.back.map(esc).join(', ')}</p>
				<p class="dk-muted">Their team: ${tp.opponent_team.map(esc).join(', ')}</p>` : '<p class="dk-muted">No team preview logged.</p>';
		} else if (!atTurn.length && !liveNow) {
			html += `<p class="dk-muted">No decision logged for turn ${turn} yet.</p>`;
		} else {
			const choices = atTurn.filter(r => r.kind !== 'rejected');
			if (choices.length > 1) {
				html += '<div class="dk-row">' + choices.map((r, k) => `<button class="dk-tab${k === ui.decision ? ' dk-sel' : ''}" data-decision="${k}">` +
					`Turn ${r.turn}${r.kind === 'replacement' ? ' replacement' : ''}${k && choices[k - 1].kind === r.kind ? ' (again)' : ''}</button>`).join('') + '</div>';
			}
			const rejected = atTurn.filter(r => r.kind === 'rejected');
			for (const r of rejected) html += `<p class="dk-note">Showdown rejected a choice this turn and the bot chose again: ${esc(r.message)}</p>`;
			if (choices.length) html += renderDecision(choices[Math.min(ui.decision, choices.length - 1)]);
		}
		if (result) html += `<p class="dk-muted">Result: ${esc(result.result)} after ${esc(result.turns)} turns.</p>`;
		return html;
	}

	function renderChart(records, turn, ctx) {
		const points = records.filter(r => r.kind === 'turn').map(r => ({turn: r.turn, v: decisionValue(r)})).filter(p => p.v != null);
		if (!points.length) return '';
		const W_ = 560, H = 110, L = 34, R = 10, T = 10, B = 22;
		const maxTurn = Math.max(...points.map(p => p.turn), 2);
		const x = t => L + (W_ - L - R) * (t - 1) / Math.max(1, maxTurn - 1);
		const y = v => T + (H - T - B) * (1 - v);
		const seekable = ctx.replay || ctx.battle.ended;
		let svg = `<svg class="dk-chart" viewBox="0 0 ${W_} ${H}" width="${W_}" height="${H}" role="img" aria-label="Bot's estimated win % by turn">`;
		for (const g of [0, 0.5, 1]) {
			svg += `<line x1="${L}" x2="${W_ - R}" y1="${y(g)}" y2="${y(g)}" class="dk-grid"/><text x="${L - 6}" y="${y(g) + 4}" text-anchor="end" class="dk-axis">${g * 100}%</text>`;
		}
		const step = Math.max(1, Math.ceil(maxTurn / 12));
		for (let t = 1; t <= maxTurn; t += step) svg += `<text x="${x(t)}" y="${H - 6}" text-anchor="middle" class="dk-axis">${t}</text>`;
		svg += `<polyline fill="none" stroke="#257de0" stroke-width="2" stroke-linejoin="round" points="${points.map(p => `${x(p.turn)},${y(p.v)}`).join(' ')}"/>`;
		for (const p of points) {
			const on = p.turn === turn;
			svg += `<g class="dk-pt${seekable ? ' dk-seek' : ''}" data-seek="${p.turn}"><circle cx="${x(p.turn)}" cy="${y(p.v)}" r="10" fill="transparent"/>` +
				`<circle cx="${x(p.turn)}" cy="${y(p.v)}" r="${on ? 6 : 4}" fill="#257de0" class="dk-ring"${on ? ' stroke-width="3"' : ''}/>` +
				`<title>Turn ${p.turn}: ${pct(p.v)}% estimated win chance${seekable ? ' (click to go to this turn)' : ''}</title></g>`;
		}
		return `<h3>Estimated win % by turn</h3>${svg}</svg>`;
	}

	function renderDecision(r) {
		let html = `<h3>Turn ${r.turn}${r.kind === 'replacement' ? ' (replacement)' : ''}</h3>`;
		html += `<p>Chose <b>${r.chosen.map(esc).join(' &nbsp;|&nbsp; ')}</b></p>`;
		html += `<p class="dk-muted">${esc(r.how)}${r.seconds != null ? `, ${r.seconds} s` : ''}${decisionValue(r) != null ? `; estimated win chance before the turn ${pct(decisionValue(r))}%` : ''}</p>`;
		if (r.effort) {
			html += `<p class="dk-small dk-muted">${r.effort.worlds_drawn} worlds drawn (${r.effort.worlds} different), ${r.effort.simulations} simulated turns` +
				(r.timer ? `; Showdown timer ${r.timer.turn_left} s this turn, ${r.timer.total_left} s total, ${r.timer.planned} s planned` : '') + '</p>';
		}
		if (r.model) {
			for (const slot of ['a', 'b']) {
				html += `<p class="dk-small"><b>Network, slot ${slot}:</b> ` + r.model[slot].map(([l, p]) => `${esc(l)} ${(p * 100).toFixed(0)}%`).join(', ') + '</p>';
			}
		}
		const s = r.search;
		if (!s || !s.worlds || !s.worlds.length) return html;

		html += '<h3>Final mix</h3><table class="dk-mix"><tr><th>Weight</th><th>Win % after turn</th><th>Our action</th></tr>';
		for (const [label, weight, value] of s.mix.slice(0, 8)) {
			html += `<tr><td><span class="dk-bar"><span style="width:${(weight * 100).toFixed(1)}%"></span></span> ${(weight * 100).toFixed(0)}%</td>` +
				`<td class="dk-num">${pct(value)}</td><td>${esc(label)}</td></tr>`;
		}
		html += '</table>';
		if (r.progress && r.progress.length > 1) {
			html += renderProgress(r.progress, 'How the mix moved while it searched');
		}

		const k = Math.min(ui.world, s.worlds.length - 1);
		html += '<h3>Worlds</h3><div class="dk-row">' + s.worlds.map((w, i) =>
			`<button class="dk-tab${i === k ? ' dk-sel' : ''}" data-world="${i}" title="Their back line: ${esc(w.opp_back.join(', '))}${w.weight > 1 ? `; drawn ${w.weight} times` : ''}">World ${i + 1}${w.weight > 1 ? ` ×${w.weight}` : ''}</button>`).join('');
		html += `<span class="dk-scale">Colour: <button class="dk-tab${settings.scale === 'relative' ? ' dk-sel' : ''}" data-scale="relative" title="Lightest to darkest = lowest to highest win % in this table">this table</button>` +
			`<button class="dk-tab${settings.scale === 'absolute' ? ' dk-sel' : ''}" data-scale="absolute" title="Lightest = 0%, darkest = 100%">0-100%</button></span></div>`;
		return html + renderWorld(s.worlds[k]);
	}

	/** The decision being searched right now (see play.py's live snapshots). */
	function renderLive(l) {
		if (!l) return '<p class="dk-muted">No logged decisions yet.</p>';
		const share = l.planned > 0 ? Math.min(1, l.elapsed / l.planned) : 0;
		let html = `<div class="dk-live"><h3><span class="dk-pulse"></span>Thinking: turn ${esc(l.turn)}${l.kind === 'replacement' ? ' (replacement)' : ''}</h3>`;
		html += `<div class="dk-progress" role="progressbar" aria-valuemin="0" aria-valuemax="${esc(l.planned)}" aria-valuenow="${esc(l.elapsed)}">` +
			`<span style="width:${(share * 100).toFixed(1)}%"></span></div>`;
		html += `<p class="dk-small dk-muted">${esc(l.elapsed)} s of ${esc(l.planned)} s planned · ${esc(l.worlds_drawn)} worlds drawn ` +
			`(${esc(l.worlds)} different) · ${Number(l.simulations || 0).toLocaleString()} simulated turns · updates every 2 s</p>`;
		if (!l.mix || !l.mix.length) return html + '<p class="dk-muted">Building the first worlds…</p></div>';
		html += '<table class="dk-mix"><tr><th>Weight now</th><th>Win % after turn</th><th>Our action</th></tr>';
		for (const [label, weight, value] of l.mix) {
			html += `<tr><td><span class="dk-bar"><span style="width:${(weight * 100).toFixed(1)}%"></span></span> ${(weight * 100).toFixed(0)}%</td>` +
				`<td class="dk-num">${pct(value)}</td><td>${esc(label)}</td></tr>`;
		}
		html += '</table>';
		if (l.history && l.history.length > 1) html += renderProgress(l.history, 'How the mix has moved so far');
		return html + '</div>';
	}

	/** Line chart of each leading option's weight over the search: history = [[seconds, [[label, weight], ...]], ...]. */
	function renderProgress(history, title) {
		history = history.filter(([, mix]) => mix && mix.length);
		if (history.length < 2) return '';
		const last = history[history.length - 1][1];
		const labels = last.slice(0, 4).map(([label]) => label);  // the 4 heaviest at the end, in that order
		const colors = SERIES[isDark() ? 'dark' : 'light'];
		const weightAt = (mix, label) => { const e = mix.find(([l]) => l === label); return e ? e[1] : 0; };
		const W_ = 560, H = 120, L = 34, R = 10, T = 8, B = 22;
		const tMax = Math.max(1, history[history.length - 1][0]);
		const x = t => L + (W_ - L - R) * t / tMax;
		const y = v => T + (H - T - B) * (1 - v);
		let svg = `<svg class="dk-chart" viewBox="0 0 ${W_} ${H}" width="${W_}" height="${H}" role="img" aria-label="Weight of the leading options over the search">`;
		for (const g of [0, 0.5, 1]) {
			svg += `<line x1="${L}" x2="${W_ - R}" y1="${y(g)}" y2="${y(g)}" class="dk-grid"/><text x="${L - 6}" y="${y(g) + 4}" text-anchor="end" class="dk-axis">${g * 100}%</text>`;
		}
		for (const t of [0, tMax / 2, tMax]) svg += `<text x="${x(t)}" y="${H - 6}" text-anchor="middle" class="dk-axis">${Math.round(t)} s</text>`;
		labels.forEach((label, k) => {
			const pts = history.map(([t, mix]) => `${x(t).toFixed(1)},${y(weightAt(mix, label)).toFixed(1)}`).join(' ');
			svg += `<polyline fill="none" stroke="${colors[k]}" stroke-width="2" stroke-linejoin="round" points="${pts}"/>`;
		});
		// hover: one band per snapshot with every option's weight at that moment
		history.forEach(([t, mix], n) => {
			const x0 = n ? (x(history[n - 1][0]) + x(t)) / 2 : L, x1 = n < history.length - 1 ? (x(t) + x(history[n + 1][0])) / 2 : W_ - R;
			const tip = `${t} s:\n` + labels.map(label => `${(weightAt(mix, label) * 100).toFixed(0)}%  ${label}`).join('\n');
			svg += `<g class="dk-band"><rect x="${x0.toFixed(1)}" y="${T}" width="${Math.max(1, x1 - x0).toFixed(1)}" height="${H - T - B}" fill="transparent"/>` +
				`<line x1="${x(t).toFixed(1)}" x2="${x(t).toFixed(1)}" y1="${T}" y2="${H - B}" class="dk-cross"/>` +
				labels.map((label, k) => `<circle cx="${x(t).toFixed(1)}" cy="${y(weightAt(mix, label)).toFixed(1)}" r="4" fill="${colors[k]}" class="dk-ring dk-dot"/>`).join('') +
				`<title>${esc(tip)}</title></g>`;
		});
		svg += '</svg>';
		const legend = '<ul class="dk-key">' + labels.map((label, k) =>
			`<li><span class="dk-swatch" style="background:${colors[k]}"></span>${(weightAt(last, label) * 100).toFixed(0)}% ${esc(label)}</li>`).join('') + '</ul>';
		return `<h3>${esc(title)}</h3>` + svg + legend;
	}

	function renderWorld(w) {
		let html = `<p class="dk-small">Their Pokémon in this world: ${w.opp_back.map(esc).join(', ')}. ` +
			`Assumed Stat Points (HP/Atk/Def/SpA/SpD/Spe): ${Object.entries(w.opp_stat_points).map(([n, sp]) => `${esc(n)} ${esc(sp)}`).join('; ')}. ` +
			`Estimated win chance now: ${pct(w.value_before)}%.</p>`;
		const values = w.payoff.flat();
		const lo = Math.min(...values), hi = Math.max(...values);
		const t = v => settings.scale === 'absolute' ? v : (hi > lo ? (v - lo) / (hi - lo) : 0.5);

		html += '<table class="dk-heat"><tr><th class="dk-corner">Our action (network %, played %) ↓ / their action →</th>';
		w.opp.forEach(([label, prior], j) => { html += `<th class="dk-col" title="${esc(label)} (network ${(prior * 100).toFixed(0)}%)">c${j + 1}</th>`; });
		html += '</tr>';
		w.own.forEach(([label, prior], i) => {
			const played = w.strategy[i];
			html += `<tr><th class="dk-rowh"><div>${esc(label)}</div><div class="dk-muted">network ${(prior * 100).toFixed(0)}% · played ${(played * 100).toFixed(0)}%` +
				`<span class="dk-bar dk-bar-s"><span style="width:${(played * 100).toFixed(1)}%"></span></span></div></th>`;
			w.payoff[i].forEach((v, j) => {
				const c = rampColor(t(v));
				const sel = ui.cell && ui.cell[0] === i && ui.cell[1] === j;
				html += `<td class="dk-cell${sel ? ' dk-cellsel' : ''}" data-cell="${i},${j}" style="background:${c.bg};color:${c.ink}" ` +
					`title="${esc(label)}\nvs ${esc(w.opp[j][0])}\nwin ${pct(v)}% after the turn (click for each simulated turn)">${pct(v)}</td>`;
			});
			html += '</tr>';
		});
		html += '</table>';
		html += '<ol class="dk-legend">' + w.opp.map(([label, prior], j) => `<li value="${j + 1}"><b>c${j + 1}</b> <span class="dk-muted">${(prior * 100).toFixed(0)}%</span> ${esc(label)}</li>`).join('') + '</ol>';
		if (ui.cell && w.outcomes && w.own[ui.cell[0]] && w.opp[ui.cell[1]]) html += renderCell(w, ui.cell[0], ui.cell[1]);
		else html += '<p class="dk-muted">Click a cell to see each simulated turn for that pair of actions.</p>';
		return html;
	}

	function renderCell(w, i, j) {
		const seeds = (w.outcomes[i] || [])[j] || [];
		let html = `<div class="dk-detail"><p><b>Us:</b> ${esc(w.own[i][0])}<br><b>Them (c${j + 1}):</b> ${esc(w.opp[j][0])}<br>` +
			`Mean win chance after the turn: <b>${pct(w.payoff[i][j])}%</b> over ${seeds.length} simulated turn${seeds.length === 1 ? '' : 's'}</p>`;
		html += '<table class="dk-seeds"><tr><th>Sim</th><th>Win %</th><th>Our HP</th><th>Their HP</th></tr>';
		seeds.forEach(([v, ours, theirs], n) => {
			html += `<tr><td>${n + 1}</td><td class="dk-num">${pct(v)}</td><td>${hpText(ours)}</td><td>${hpText(theirs)}</td></tr>`;
		});
		return html + '</table></div>';
	}

	// ---------------------------------------------------------------------------------------
	// panel, toggle button, interaction

	function isDark() {
		const theme = W.PS && W.PS.prefs && W.PS.prefs.theme;  // new client: 'light', 'dark' or 'system'
		if (theme === 'dark') return true;
		if (theme === 'system') return window.matchMedia('(prefers-color-scheme: dark)').matches;
		return document.documentElement.classList.contains('dark') || (document.body && document.body.classList.contains('dark'));
	}

	let panelEl = null, buttonEl = null;

	function toggleButton() {
		if (buttonEl) return buttonEl;
		buttonEl = document.createElement('button');
		buttonEl.className = 'dk-toggle';
		buttonEl.textContent = 'DK';
		buttonEl.title = 'Destiny Knot reasoning panel (on/off)';
		buttonEl.addEventListener('click', () => {
			settings.on = !settings.on;
			save();
			ui.rendered = '';
			if (settings.on) { ui.fetchedAt = 0; poll(); } else render(null);
		});
		document.body.appendChild(buttonEl);
		return buttonEl;
	}

	function panel() {
		if (panelEl) return panelEl;
		injectStyle();
		panelEl = document.createElement('div');
		panelEl.className = 'dk-panel';
		const left = settings.left == null ? Math.max(8, window.innerWidth - settings.width - 16) : settings.left;
		Object.assign(panelEl.style, {left: left + 'px', top: settings.top + 'px', width: settings.width + 'px', height: settings.height + 'px'});
		panelEl.innerHTML = '<div class="dk-head"><b>Destiny Knot reasoning</b><button class="dk-close" title="Hide (same as the DK button)">×</button></div><div class="dk-body"></div>';
		document.body.appendChild(panelEl);

		// drag by the header
		const head = panelEl.querySelector('.dk-head');
		head.addEventListener('mousedown', e => {
			if (e.target.closest('button')) return;
			const dx = e.clientX - panelEl.offsetLeft, dy = e.clientY - panelEl.offsetTop;
			const move = ev => { panelEl.style.left = Math.max(0, ev.clientX - dx) + 'px'; panelEl.style.top = Math.max(0, ev.clientY - dy) + 'px'; };
			const up = () => { document.removeEventListener('mousemove', move); document.removeEventListener('mouseup', up); remember(); };
			document.addEventListener('mousemove', move);
			document.addEventListener('mouseup', up);
			e.preventDefault();
		});
		panelEl.addEventListener('mouseup', remember);  // after resizing
		panelEl.querySelector('.dk-close').addEventListener('click', () => toggleButton().click());

		panelEl.querySelector('.dk-body').addEventListener('click', e => {
			const el = e.target.closest('[data-bot],[data-decision],[data-world],[data-scale],[data-cell],[data-seek]');
			if (!el) return;
			const d = el.dataset;
			if (d.bot) Object.assign(settings, {bot: d.bot}), Object.assign(ui, {decision: 0, world: 0, cell: null}), save();
			else if (d.decision) Object.assign(ui, {decision: +d.decision, world: 0, cell: null});
			else if (d.world) Object.assign(ui, {world: +d.world, cell: null});
			else if (d.scale) settings.scale = d.scale, save();
			else if (d.cell) {
				const [i, j] = d.cell.split(',').map(Number);
				ui.cell = ui.cell && ui.cell[0] === i && ui.cell[1] === j ? null : [i, j];
			} else if (d.seek) {
				const ctx = current();
				if (ctx && (ctx.replay || ctx.battle.ended) && typeof ctx.battle.seekTurn === 'function') ctx.battle.seekTurn(+d.seek);
			}
			render(current());
		});
		return panelEl;
	}

	function remember() {
		Object.assign(settings, {left: panelEl.offsetLeft, top: panelEl.offsetTop, width: panelEl.offsetWidth, height: panelEl.offsetHeight});
		save();
	}

	function injectStyle() {
		const style = document.createElement('style');
		style.textContent = `
.dk-toggle{position:fixed;right:0;top:45%;z-index:100001;writing-mode:vertical-rl;padding:10px 4px;border:1px solid #c8c8c8;border-right:0;
  border-radius:6px 0 0 6px;background:#ffffff;color:#191919;font:bold 12px Verdana,sans-serif;cursor:pointer;opacity:.75}
.dk-toggle:hover{opacity:1}.dk-toggle.dk-active{background:#257de0;color:#fff;border-color:#257de0;opacity:1}
.dk-panel{position:fixed;z-index:100000;display:flex;flex-direction:column;min-width:420px;min-height:200px;resize:both;overflow:hidden;
  background:#ffffff;color:#191919;border:1px solid #c8c8c8;border-radius:8px;box-shadow:0 6px 24px rgba(0,0,0,.18);font:12px/1.45 Verdana,sans-serif}
.dk-head{display:flex;justify-content:space-between;align-items:center;padding:6px 10px;border-bottom:1px solid #e4e4e4;cursor:move;user-select:none}
.dk-close{border:0;background:none;font-size:18px;line-height:1;cursor:pointer;color:inherit}
.dk-body{overflow:auto;padding:4px 12px 12px;flex:1}
.dk-panel h3{font-size:12px;margin:12px 0 4px}.dk-panel p{margin:4px 0}
.dk-muted{color:#666666}.dk-small{font-size:11px}
.dk-note{background:#fff4dc;border-left:3px solid #f2a600;padding:4px 8px}
.dk-row{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin:6px 0}
.dk-tab{border:1px solid #c8c8c8;background:#f9f9f9;color:inherit;border-radius:4px;padding:2px 8px;cursor:pointer;font:inherit}
.dk-tab.dk-sel{background:#257de0;border-color:#257de0;color:#fff}
.dk-scale{margin-left:auto;display:flex;gap:4px;align-items:center}
.dk-chart .dk-grid{stroke:#e4e4e4;stroke-width:1}.dk-chart .dk-axis{fill:#666666;font-size:10px}
.dk-chart .dk-ring{stroke:#ffffff;stroke-width:2}.dk-chart .dk-seek{cursor:pointer}
.dk-mix{border-collapse:collapse;width:100%}.dk-mix td,.dk-mix th{padding:2px 6px;text-align:left;border-bottom:1px solid #eeeeee}
.dk-mix th,.dk-seeds th{color:#666666;font-weight:normal}
.dk-num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.dk-bar{display:inline-block;width:60px;height:8px;background:#e4e4e4;border-radius:4px;vertical-align:middle;overflow:hidden}
.dk-bar>span{display:block;height:100%;background:#257de0;border-radius:4px}
.dk-bar-s{width:44px;margin-left:6px}
.dk-heat{border-collapse:separate;border-spacing:2px;margin-top:6px}
.dk-heat th{font-weight:normal}.dk-corner{font-size:10px;color:#666666;text-align:left;max-width:220px}
.dk-col{cursor:help;min-width:34px}.dk-rowh{text-align:left;max-width:230px;font-size:11px;padding-right:6px}
.dk-cell{min-width:34px;height:30px;text-align:center;font-size:10px;font-variant-numeric:tabular-nums;border-radius:3px;cursor:pointer}
.dk-cell:hover{outline:2px solid #191919}.dk-cellsel{outline:3px solid #f47230}
.dk-legend{margin:6px 0;padding-left:0;list-style:none;font-size:11px}
.dk-detail{margin-top:8px;padding:8px;border:1px solid #e4e4e4;border-radius:6px;background:#f9f9f9}
.dk-seeds{border-collapse:collapse;width:100%;font-size:11px}.dk-seeds td,.dk-seeds th{padding:2px 6px;text-align:left;border-bottom:1px solid #e4e4e4;vertical-align:top}
.dk-panel.dk-dark{background:#191919;color:#efefef;border-color:#383838}
.dk-dark .dk-head{border-color:#383838}.dk-dark .dk-muted,.dk-dark .dk-corner,.dk-dark .dk-mix th,.dk-dark .dk-seeds th{color:#9c9c9c}
.dk-dark .dk-tab{background:#262626;border-color:#383838}.dk-dark .dk-tab.dk-sel{background:#338ced;border-color:#338ced}
.dk-dark .dk-chart .dk-grid{stroke:#383838}.dk-dark .dk-chart .dk-axis{fill:#9c9c9c}.dk-dark .dk-chart .dk-ring{stroke:#191919}
.dk-dark .dk-mix td,.dk-dark .dk-seeds td{border-color:#2c2c2c}.dk-dark .dk-bar{background:#383838}
.dk-dark .dk-detail{background:#202020;border-color:#383838}.dk-dark .dk-cell:hover{outline-color:#efefef}
.dk-dark .dk-note{background:#3a2f12}
.dk-live{border:1px solid #257de0;border-radius:6px;padding:2px 10px 8px;margin:8px 0}
.dk-pulse{display:inline-block;width:8px;height:8px;border-radius:50%;background:#257de0;margin-right:6px;animation:dkpulse 1.2s ease-in-out infinite}
@keyframes dkpulse{50%{opacity:.25}}
.dk-progress{height:8px;background:#e4e4e4;border-radius:4px;overflow:hidden;margin:4px 0}
.dk-progress>span{display:block;height:100%;background:#257de0;border-radius:4px;transition:width .4s}
.dk-chart .dk-cross{stroke:#191919;stroke-width:1;opacity:0}.dk-chart .dk-dot{opacity:0}
.dk-chart .dk-band:hover .dk-cross{opacity:.35}.dk-chart .dk-band:hover .dk-dot{opacity:1}
.dk-key{list-style:none;padding:0;margin:4px 0;font-size:11px}.dk-key li{margin:1px 0}
.dk-swatch{display:inline-block;width:12px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.dk-dark .dk-live{border-color:#338ced}.dk-dark .dk-pulse,.dk-dark .dk-progress>span{background:#338ced}
.dk-dark .dk-progress{background:#383838}.dk-dark .dk-chart .dk-cross{stroke:#efefef}
@media (prefers-reduced-motion:reduce){.dk-pulse{animation:none}.dk-progress>span{transition:none}}`;
		document.head.appendChild(style);
	}

	// ---------------------------------------------------------------------------------------

	function start() {
		toggleButton();
		render(null);
		setInterval(poll, 700);
		poll();
	}
	if (document.body) start();
	else document.addEventListener('DOMContentLoaded', start);
})();
