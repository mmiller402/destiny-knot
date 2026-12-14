// Validates many Showdown team exports at once with Showdown's own team validator.
//
//   node validate_teams.js <format-id> < teams.json
//
// Reads a JSON array of team exports on stdin and writes a JSON array with one list of problems per
// team (an empty list = legal).

'use strict';
const path = require('path');

const DIST = path.resolve(__dirname, '../../showdown-server/dist');
const {Teams} = require(path.join(DIST, 'sim/teams.js'));
const {TeamValidator} = require(path.join(DIST, 'sim/team-validator.js'));

let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { input += chunk; });
process.stdin.on('end', () => {
	const validator = TeamValidator.get(process.argv[2]);
	const results = JSON.parse(input).map(text => {
		try {
			const team = Teams.import(text);
			if (!team || !team.length) return ['the team could not be read'];
			return validator.validateTeam(team) || [];
		} catch (e) {
			return [String(e && e.message || e)];
		}
	});
	process.stdout.write(JSON.stringify(results));
});
