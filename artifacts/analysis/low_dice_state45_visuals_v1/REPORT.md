# Low-Dice State 4/State 5 test cases: full locked Stage-06 metrics

Cohort: union of cases whose locked Stage-06 State 4 or State 5 Dice is strictly below 0.30 (`n=14`). All numerical values below come directly from locked Stage-06 record files; figures are a separate visualization-only re-inference pass.

| Case | Point type / region | State 3 Dice / IoU / HD95 / NSD | State 4 Dice / IoU / HD95 / NSD | State 5 Dice / IoU / HD95 / NSD | Failure (3/4/5) |
|---|---|---|---|---|---|
| BraTS2021_00044 | inner / ET | 0.9394 / 0.8857 / 1.4142135623730951 / 0.9911971830985915 | 0.9510 / 0.9067 / 1.0 / 0.9967904630903255 | 0.0000 / 0.0000 / NA / NA | 0/0/1 |
| BraTS2021_00066 | inner / ED | 0.9619 / 0.9266 / 1.0 / 0.993340782122905 | 0.0000 / 0.0000 / NA / NA | 0.0000 / 0.0000 / NA / NA | 0/1/1 |
| BraTS2021_00117 | boundary / ET | 0.8865 / 0.7962 / 5.0990195135927845 / 0.8515738741904714 | 0.0000 / 0.0000 / NA / NA | 0.0000 / 0.0000 / 57.79359762030912 / 0.000700218818380744 | 0/1/0 |
| BraTS2021_00336 | boundary / ET | 0.9564 / 0.9165 / 1.4142135623730951 / 0.9726344793036509 | 0.0000 / 0.0000 / NA / NA | 0.9660 / 0.9343 / 1.4142135623730951 / 0.9808447481524999 | 0/1/0 |
| BraTS2021_00402 | boundary / ET | 0.8882 / 0.7989 / 5.0990195135927845 / 0.8310742091604124 | 0.0000 / 0.0000 / NA / NA | 0.0000 / 0.0000 / NA / NA | 0/1/1 |
| BraTS2021_00537 | inner / NCR | 0.7041 / 0.5433 / 18.788294228055936 / 0.6233012707377339 | 0.0969 / 0.0509 / 70.79548008171143 / 0.14221075104355863 | 0.0964 / 0.0506 / 70.79548008171143 / 0.14139899843705145 | 0/0/0 |
| BraTS2021_00542 | inner / ED | 0.8926 / 0.8061 / 4.47213595499958 / 0.8124970039787163 | 0.2991 / 0.1759 / 38.29229507368527 / 0.44753222898738054 | 0.2968 / 0.1743 / 38.3275357934736 / 0.4423582425835524 | 0/0/0 |
| BraTS2021_00607 | boundary / ED | 0.2613 / 0.1503 / 50.20956084253277 / 0.3335701063326015 | 0.2610 / 0.1501 / 48.95916665957459 / 0.38815888838544027 | 0.2602 / 0.1496 / 50.16971197844373 / 0.3859771063663416 | 0/0/0 |
| BraTS2021_00805 | boundary / ED | 0.9110 / 0.8365 / 3.1622776601683795 / 0.8924202952487285 | 0.9534 / 0.9109 / 1.4142135623730951 / 0.972585469557264 | 0.0000 / 0.0000 / NA / NA | 0/0/1 |
| BraTS2021_00840 | boundary / ED | 0.9088 / 0.8329 / 3.605551275463989 / 0.8742924644386474 | 0.0000 / 0.0000 / NA / NA | 0.0000 / 0.0000 / NA / NA | 0/1/1 |
| BraTS2021_01179 | boundary / ED | 0.0000 / 0.0000 / NA / NA | 0.0000 / 0.0000 / NA / NA | 0.0000 / 0.0000 / NA / NA | 1/1/1 |
| BraTS2021_01405 | boundary / NCR | 0.1288 / 0.0688 / 46.216880033165374 / 0.18823900362604445 | 0.1198 / 0.0637 / 49.58830507286975 / 0.16247139588100687 | 0.1195 / 0.0635 / 50.122348628358196 / 0.16405484818805094 | 0/0/0 |
| BraTS2021_01448 | boundary / ET | 0.0003 / 0.0001 / 41.737273509418415 / 0.0004776309504855915 | 0.0003 / 0.0001 / 41.352146256270665 / 0.003713619483547802 | 0.0003 / 0.0001 / 41.31948655602212 / 0.0038078753786239725 | 0/0/0 |
| BraTS2021_01640 | inner / NCR | 0.7095 / 0.5498 / 10.198039027185569 / 0.6554362104937794 | 0.0000 / 0.0000 / NA / NA | 0.7231 / 0.5663 / 8.306623862918075 / 0.6724241513968159 | 0/1/0 |

## Complete per-case metrics

The CSV and JSON files beside this report include all stored scalar Stage-06 metrics for every state: Dice, IoU, sensitivity, precision, relative-volume error, predicted/GT volume, HD95, NSD, drift fraction, drift maximum distance, failure, and State-5 stability diagnostics.

## Image convention

For each case, the PNG has four rows (GT, State 3, State 4, State 5) and three columns (axial, coronal, sagittal FLAIR views). Green contour is GT, red is prediction, and yellow cross is the locked prompt.
