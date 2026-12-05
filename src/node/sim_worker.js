// Destiny Knot simulator worker: Pokemon Showdown's battle simulator behind a JSON-lines protocol.
//
// Python (src/python/simulator.py) starts several of these and sends one JSON request per line:
//   {"id": 1, "cmd": "build", "key": "...", "spec": {...}}   build a battle in a given position, keep it
//   {"id": 2, "cmd": "step", "key": "...", "pov": "p1", "choices": [{"p1": "...", "p2": "..."}], "seeds": [[1,2,3,4], ...]}
//        for every (choices, seed) pair: copy the kept battle, play one turn, report the POV player's
//        view of what happened (protocol lines), whether the battle ended, and who won
//   {"id": 3, "cmd": "drop", "key": "..."}                    forget a kept battle
// and gets one JSON line back: {"id": 1, "ok": true, ...} or {"id": 1, "ok": false, "error": "..."}.
//
// Building a position: a fresh battle is started with both teams (the Pokemon each side brought, the
// active ones first), then HP, status, boosts, items, abilities, PP, Mega Evolution, volatile effects,
// side conditions, weather, terrain and field effects are overwritten with the observed values.

'use strict';
const path = require('path');
const readline = require('readline');

const SIM = path.resolve(__dirname, '../../showdown-server/dist/sim');
const {Battle} = require(path.join(SIM, 'battle.js'));
const {PRNG} = require(path.join(SIM, 'prng.js'));

const kept = new Map(); // key -> serialized battle

function setStatus(battle, pokemon, spec) {
	if (!spec.status || spec.status === 'fnt') return;
	pokemon.status = spec.status;
	pokemon.statusState = battle.initEffectState({id: spec.status, target: pokemon});
	if (spec.status === 'slp') {
		pokemon.statusState.startTime = 2;
		pokemon.statusState.time = Math.max(1, spec.sleep_turns_left || 1);
	} else if (spec.status === 'tox') {
		pokemon.statusState.stage = Math.max(0, spec.status_counter || 0);
	} else if (spec.status === 'frz') {
		pokemon.statusState.startTime = 3;
		pokemon.statusState.time = Math.max(1, 3 - (spec.status_counter || 0));
	}
}

function addVolatiles(battle, pokemon, spec, foes) {
	for (const v of spec.volatiles || []) {
		try {
			if (v.id === 'encore' && v.move) pokemon.lastMove = battle.dex.getActiveMove(v.move);
			const source = v.id === 'leechseed' ? foes[0] || null : null;
			if (!pokemon.addVolatile(v.id, source)) continue;
			const state = pokemon.volatiles[v.id];
			if (!state) continue;
			if (v.duration) state.duration = v.duration;
			if (v.move) state.move = v.move;
			if (v.id === 'confusion' && v.duration) state.time = v.duration;
		} catch (e) {
			// an effect that can't be recreated is skipped rather than failing the whole build
		}
	}
	if (spec.protect_counter > 0) {
		pokemon.addVolatile('stall');
		if (pokemon.volatiles.stall) pokemon.volatiles.stall.counter = Math.pow(3, spec.protect_counter);
	}
	if (spec.last_move) {
		pokemon.lastMove = battle.dex.getActiveMove(spec.last_move);
		if (['choiceband', 'choicescarf', 'choicespecs'].includes(pokemon.item)) {
			pokemon.addVolatile('choicelock');
			if (pokemon.volatiles.choicelock) pokemon.volatiles.choicelock.move = spec.last_move;
		}
	}
}

function patchPokemon(battle, side, pokemon, spec, foes) {
	if (spec.mega && pokemon.canMegaEvo) battle.actions.runMegaEvo(pokemon);
	if (spec.ability && spec.ability !== pokemon.ability) {
		pokemon.ability = spec.ability;
		pokemon.abilityState = battle.initEffectState({id: spec.ability, target: pokemon});
	}
	if (spec.item !== undefined && spec.item !== pokemon.item) {
		pokemon.item = spec.item || '';
		pokemon.itemState = battle.initEffectState({id: pokemon.item, target: pokemon});
	}
	if (spec.fainted || spec.hp === 0) {
		pokemon.hp = 0;
		pokemon.fainted = true;
		pokemon.status = 'fnt';
	} else {
		const hp = spec.hp_exact ?? Math.max(1, Math.round(spec.hp_percent * pokemon.maxhp / 100));
		pokemon.hp = Math.min(Math.max(1, hp), pokemon.maxhp);
		setStatus(battle, pokemon, spec);
	}
	pokemon.boosts = Object.assign({atk: 0, def: 0, spa: 0, spd: 0, spe: 0, accuracy: 0, evasion: 0}, spec.boosts || {});
	(spec.pp || []).forEach((pp, i) => {
		if (pp !== null && pokemon.moveSlots[i]) pokemon.moveSlots[i].pp = Math.max(0, Math.min(pp, pokemon.moveSlots[i].maxpp));
	});
	pokemon.activeTurns = spec.first_turn ? 0 : 1;
	pokemon.activeMoveActions = spec.first_turn ? 0 : 1;
	if (pokemon.isActive && !pokemon.fainted) addVolatiles(battle, pokemon, spec, foes);
}

function patchSide(battle, side, spec) {
	for (const id of Object.keys(side.sideConditions)) side.removeSideCondition(id);
	for (const cond of spec.conditions || []) {
		side.addSideCondition(cond.id, 'debug');
		const state = side.sideConditions[cond.id];
		if (!state) continue;
		if (cond.duration) state.duration = cond.duration;
		if (cond.layers) state.layers = cond.layers;
	}
	const foes = side.foe.active.filter(p => p && !p.fainted);
	side.pokemon.forEach((pokemon, i) => patchPokemon(battle, side, pokemon, spec.mons[i] || {}, foes));
	if (spec.mega_used) for (const pokemon of side.pokemon) pokemon.canMegaEvo = false;
}

function patchField(battle, spec) {
	const field = battle.field;
	field.clearWeather();
	if (spec.weather) {
		field.setWeather(spec.weather.id, 'debug');
		if (spec.weather.duration) field.weatherState.duration = spec.weather.duration;
	}
	field.clearTerrain();
	if (spec.terrain) {
		field.setTerrain(spec.terrain.id, 'debug');
		if (spec.terrain.duration) field.terrainState.duration = spec.terrain.duration;
	}
	for (const id of Object.keys(field.pseudoWeather)) field.removePseudoWeather(id);
	for (const pw of spec.pseudo_weather || []) {
		field.addPseudoWeather(pw.id, 'debug');
		if (field.pseudoWeather[pw.id] && pw.duration) field.pseudoWeather[pw.id].duration = pw.duration;
	}
}

function build(spec) {
	const battle = new Battle({formatid: spec.format, seed: spec.seed || [1, 2, 3, 4]});
	for (const role of ['p1', 'p2']) battle.setPlayer(role, {name: spec.sides[role].name, team: spec.sides[role].team});
	for (const role of ['p1', 'p2']) {
		const order = spec.sides[role].team.map((_, i) => i + 1).join('');
		if (!battle.choose(role, `team ${order}`)) throw new Error(`team preview failed for ${role}`);
	}
	if (battle.ended) throw new Error('battle ended during setup');
	for (const role of ['p1', 'p2']) patchSide(battle, battle.getSide(role), spec.sides[role]);
	patchField(battle, spec.field || {});
	battle.turn = spec.turn || battle.turn;
	battle.makeRequest('move');
	const snapshot = battle.toJSON();
	const requests = {};
	for (const side of battle.sides) requests[side.id] = side.activeRequest;
	return {snapshot, requests, hp: battle.sides.map(s => s.pokemon.map(p => [p.species.id, p.hp, p.maxhp]))};
}

// The POV player's view of the log: their own lines with exact HP, everyone else's public lines
function perspective(lines, pov) {
	const out = [];
	for (let i = 0; i < lines.length; i++) {
		const line = lines[i];
		if (line.startsWith('|split|')) {
			const who = line.slice(7);
			out.push(who === pov ? lines[i + 1] : lines[i + 2]);
			i += 2;
		} else {
			out.push(line);
		}
	}
	return out;
}

function step(key, pov, choiceSets, seeds) {
	const snapshot = kept.get(key);
	if (!snapshot) throw new Error(`no battle kept under ${key}`);
	const results = [];
	for (const choices of choiceSets) {
		for (const seed of seeds) {
			const battle = Battle.fromJSON(snapshot);
			battle.prng = new PRNG(seed);
			const start = battle.log.length;
			let error = null;
			for (const role of ['p1', 'p2']) {
				if (!choices[role]) continue;
				if (!battle.choose(role, choices[role])) {
					error = `${role} choice "${choices[role]}" rejected: ${battle.getSide(role).choice.error}`;
					break;
				}
			}
			if (error) {
				results.push({error});
				continue;
			}
			results.push({
				log: perspective(battle.log.slice(start), pov),
				ended: battle.ended,
				winner: battle.ended ? (battle.winner === battle.getSide(pov).name ? 'self' : battle.winner ? 'opponent' : 'tie') : null,
			});
		}
	}
	return results;
}

const rl = readline.createInterface({input: process.stdin});
rl.on('line', line => {
	let request;
	try {
		request = JSON.parse(line);
		let reply;
		if (request.cmd === 'build') {
			const built = build(request.spec);
			kept.set(request.key, built.snapshot);
			reply = {requests: built.requests, hp: built.hp};
		} else if (request.cmd === 'step') {
			reply = {results: step(request.key, request.pov, request.choices, request.seeds)};
		} else if (request.cmd === 'drop') {
			kept.delete(request.key);
			reply = {};
		} else if (request.cmd === 'ping') {
			reply = {pong: true};
		} else {
			throw new Error(`unknown command ${request.cmd}`);
		}
		process.stdout.write(JSON.stringify({id: request.id, ok: true, ...reply}) + '\n');
	} catch (e) {
		process.stdout.write(JSON.stringify({id: request ? request.id : null, ok: false, error: String(e && e.stack || e)}) + '\n');
	}
});
