'use strict';

const path = require('node:path');
const {read, publish, digest} = require('../tools/entity_trial');
const {resources, parallel} = require('./scheduler');
const {Resident} = require('./resident');
const {checkpoints,source,base} = require('./learning_check');
const {expand} = require('./rosters');
const {pair} = require('./campaign');

async function run() {
    const settings = await read(path.join(__dirname,'campaign.json'));
    const previous = await read(source('plan.json'));
    const {stages} = expand(previous,settings.opponents.length);
    const parents = await checkpoints(previous,250000);
    const limits = await resources(settings);
    const results = await parallel(stages,2,limits,Date.now()+900000,async (teams,lane) => {
        const model = parents[lane.index%3];
        const worker = new Resident(model,1,'cpu');
        const history = new Resident(previous.parents[(lane.index+1)%3],1,'cpu');
        try {
            await Promise.all([worker,history].map(w => w.receive(-1,'ready')));
            const games = [];
            for (let i=0;i<128;i++) {
                await lane.check();
                const opponent = ['random','historical','tactical'][Math.floor(i/2)%3];
                const game = await worker.game(0,teams,'training',207100000+lane.index*1000,i,opponent,history,pair(i));
                games.push({index:i, opponent, teams:game.teams, decisions:game.decisions});
            }
            console.log('stage',lane.index+1,'valid games',games.length);
            return {seed:model.seed,teams:digest(teams),games};
        } finally {await Promise.all([worker.close(),history.close()]);}
    });
    await publish(path.join(base,'run_0473_roster_check.json'),{results});
}

if (require.main === module) run().catch(error => {console.error(error);process.exitCode=1;});
