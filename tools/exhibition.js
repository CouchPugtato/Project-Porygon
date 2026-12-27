'use strict';

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const {randomInt} = require('node:crypto');
const {BattleStream, getPlayerStreams} = require('../external/pokemon-showdown/dist/sim');
const {drivePlayer} = require('./counterfactual_rollout');
const champions = require('../performance/champions');
const {resources} = require('../performance/scheduler');
const os = require('node:os');

const format = 'gen9randomdoublesbattle';
const room = 'battle-' + format + '-1';
const root = path.resolve(__dirname, '../external/pokemon-showdown-client/play.pokemonshowdown.com');
const host = '127.0.0.1:8765';
const origin = 'http://' + host;
const page = fs.readFileSync(path.join(root, 'testclient-old.html'), 'utf8')
    .replace('https://play.pokemonshowdown.com/config/config.js', '/config/config.js')
    .replace('../config/testclient-key.js', '/connection.js')
    .replace('<head>', `<head><script>
        window.addEventListener('error', event => {
            if (event.message) document.title = event.message + ' ' + event.lineno;
        });
    </script>`)
    .replace('window.app = new App();', 'connectLocal();');

function connectLocal() {
    Config.server = {id: 'localhost', host: 'localhost', port: 8765};
    App.prototype.initializeConnection = function () {
        const events = new EventSource('/events');
        this.socket = {
            readyState: 1,
            close: () => events.close(),
            send(data) {
                if (!data.startsWith('battle-')) return;
                fetch('/choice', {method: 'POST', body: data});
            },
        };
        events.onopen = () => this.trigger('init:socketopened');
        events.onmessage = event => this.receive(JSON.parse(event.data));
        events.addEventListener('finished', () => events.close());
        events.onerror = () => {
            events.close();
            alert('Exhibition disconnected. Reload to reconnect.');
        };
    };
    window.app = new App();
}

let game;

async function play(match, context) {
    const {policy, limits} = context;
    const seed = randomInt(1, 2147483647);
    const check = async () => {
        await limits.gate.waitForCapacity(() => !match.finished);
        if (os.freemem() < 4 * 1024 ** 3) throw Error('memory reserve exhausted');
    };
    await check();
    const bot = await champions.player(context, match.lane, seed, check);
    try {
        const player = bot.player(0, seed);
        await player.start();
        const streams = getPlayerStreams(new BattleStream());
        match.streams = streams;
        // separate player streams for private requests and damage rolls
        const opponent = drivePlayer(streams[match.side], player, room, 'Porygon', format);
        const human = async () => {
            for await (const chunk of streams[match.side === 'p1' ? 'p2' : 'p1']) {
                if (chunk.startsWith('|request|')) {
                    const request = JSON.parse(chunk.slice(9));
                    if (!request) continue;
                    request.rqid = ++match.turn;
                    request.noCancel = true;
                    match.send('>' + room + '\n|request|' + JSON.stringify(request));
                } else {
                    match.send('>' + room + '\n' + chunk);
                }
            }
        };
        const result = Promise.all([opponent, human()]);
        const names = match.side === 'p1' ? ['Porygon','Trainer'] : ['Trainer','Porygon'];
        await streams.omniscient.write(`>start {"formatid":"${format}"}\n>player p1 {"name":"${names[0]}"}\n>player p2 {"name":"${names[1]}"}`);
        const [outcome] = await result;
        const summary = {format, policy: policy.name, id: policy.id, lane: match.lane, side: match.side,
            result: outcome.result.result, forfeit: !!match.forfeit, decisions: bot.records.length,
            reviews: bot.records.filter(r => r.review).length, rated: false, trainingEligible: false};
        if (context.save) await context.save(summary);
        console.log('Finished', bot.records.length, 'decisions');
        return summary;
    } finally {
        await bot.close();
    }
}

function attach(response, context) {
    response.writeHead(200, {'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store'});
    if (game && !game.finished) {
        game.response.end('event: finished\ndata: closed\n\n');
        game.response = response;
        for (const line of game.history) response.write(line);
        return;
    }
    const index = context.index++;
    const match = game = {
        lane: index % context.ctx.parents.length, side: index % 2 ? 'p1' : 'p2',
        response, history: [], turn: 0,
        send(message) {
            const line = 'data: ' + JSON.stringify(message) + '\n\n';
            this.history.push(line);
            this.response.write(line);
        },
    };
    match.send('|formats|[Gen 9] Random Doubles Battle,f');
    match.send('|updateuser| Trainer|1|1');
    match.send('>' + room + '\n|init|battle\n|title|Trainer vs. Porygon');
    play(match, context).catch(error => {
        console.error(error);
        match.send('|popup|Match failed. Reload to try again.');
    }).finally(() => {
        match.finished = true;
        match.response.end('event: finished\ndata: closed\n\n');
    });
}

async function serve(req, res, context) {
    const url = new URL(req.url, origin);
    const file = url.pathname;
    if (req.headers.host !== host || (req.headers.origin && req.headers.origin !== origin)) {
        return res.writeHead(403).end();
    }
    if (file === '/events') return attach(res, context);
    if (file === '/choice' && req.method === 'POST' && req.headers.origin === origin) {
        let data = '';
        for await (const chunk of req) {
            data += chunk;
            if (data.length > 512) return res.writeHead(413).end();
        }
        const [id, command, turn] = data.split('|');
        if (id !== room || !game?.streams || game.finished) return res.writeHead(409).end();
        if (command === '/forfeit') {
            game.forfeit = true;
            await game.streams.omniscient.write('>forcewin ' + game.side);
        }
        else if (+turn === game.turn && /^\/choose [a-z0-9 ,\-]+$/i.test(command)) {
            await game.streams[game.side === 'p1' ? 'p2' : 'p1'].write(command.slice(8));
        }
        return res.writeHead(204).end();
    }
    if (file === '/') return res.writeHead(200, {'Content-Type': 'text/html'}).end(page);
    if (file === '/connection.js') return res.writeHead(200, {'Content-Type': 'text/javascript'}).end(String(connectLocal));
    const type = {'.js':'text/javascript', '.css':'text/css', '.png':'image/png', '.woff':'font/woff', '.woff2':'font/woff2'}[path.extname(file)];
    if (!type || !/^\/[\w./-]+$/.test(file) || file.includes('..')) return res.writeHead(404).end();
    const local = file === '/config/config.js' ? path.join(root, '../config/config.js') : path.join(root, file);
    if (!fs.existsSync(local)) return res.writeHead(302, {Location: 'https://play.pokemonshowdown.com' + file}).end();
    res.writeHead(200, {'Content-Type': type});
    fs.createReadStream(local).pipe(res);
}

function results(records, policy) {
    const games = records.filter(r => r.id === policy.id && r.format === format && r.rated === false &&
        r.trainingEligible === false && ['win', 'draw', 'loss'].includes(r.result));
    const completed = games.filter(r => !r.forfeit);
    const wins = completed.filter(r => r.result === 'win').length;
    const draws = completed.filter(r => r.result === 'draw').length;
    return {policy: policy.name, games: completed.length, wins, draws, losses: completed.length - wins - draws,
        forfeits: games.length - completed.length, score: completed.length ? (wins + draws / 2) / completed.length : null};
}

async function main(name, reportOnly) {
    process.env.OMP_NUM_THREADS = '1';
    const context = await champions.load(name);
    context.limits = await resources(require('../performance/trial.json'));
    const directory = path.resolve('models/diagnostics/exhibition');
    await fs.promises.mkdir(directory, {recursive: true});
    const ledger = path.join(directory, context.policy.name + '.jsonl');
    const records = fs.existsSync(ledger) ? fs.readFileSync(ledger,'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line)) : [];
    if (reportOnly) return console.log('Unrated local games', results(records, context.policy));
    context.index = records.length;
    context.save = async summary => {
        await fs.promises.appendFile(ledger, JSON.stringify({...summary, time: new Date().toISOString()}) + '\n');
        records.push(summary);
        console.log('Unrated local games', results(records, context.policy));
    };
    http.createServer((req, res) => serve(req, res, context).catch(error => {
        console.error(error);
        res.destroy();
    })).listen(8765, '127.0.0.1', () => console.log(context.policy.name, origin));
}
if (require.main === module) main(process.argv.slice(2).find(arg => arg !== '--results'), process.argv.includes('--results'))
    .catch(error => {console.error(error); process.exitCode = 1;});
module.exports = {play, results};
