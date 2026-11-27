# Behavioral Suite Explorer

Open `index.html` for the explorer and its usage guide. The checked-in `data/data.js` contains the scores, groupings and normalization anchors used at runtime. `assets/` contains the input result and classification tables. The original bundle generator is not included in this supplement.

The DMC Noise and Scale spokes use the non-neutral perturbation settings in the bundled data. Additional tables remain available under `assets/`. The neutral scale of 1 is represented by the base results.

Run `node verify.js` from this directory for the bundled reference checks. Set `SPR_CSV` to the paper's SPR augmentation reference CSV to enable the optional comparison.
