'use strict';

const compatibleSources = '7ad36d61b4bd72da81114faa2ea274fea43dc94c31fa70fa938f9074f2745719';

function configure(config) {
    config.fixedWork = true;
    config.decisionMs = Infinity;
    config.rebuildMs = Infinity;
    config.gameMs = Infinity;
}

module.exports = { compatibleSources, configure };
