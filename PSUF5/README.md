# PSUF 5 · Klasifikacija CT-rezin

[Zvezek](python/main.ipynb) vsebuje tri modele za razvrščanje pacientov glede na resnost okužbe. Vsakemu pacientu pripada ena napoved, izračunana kot povprečje napovedi desetih rezin. Pragove smo izbrali na validacijski množici.

## Pregled rezultatov

Odpri `python/main.ipynb` v okolju Jupyter ali VS Code. Delovna mapa jedra naj bo `PSUF5/python`. V prvi programski celici pusti `MODE = "results"` in izberi **Run All**. Za izvajanje v okolju Jupyter zadoščata NumPy in Matplotlib. Grafi so prikazani tudi v shranjenem zvezku.

| Model | Testni AUC | Točnost |
|---|---:|---:|
| SimpleCNN | 0,7051 | 62,2 % |
| ResNet18 brez predhodnega učenja | 0,8407 | 75,6 % |
| ResNet18 z utežmi ImageNet | 0,9189 | 85,6 % |

[Preglednica](python/test_results/metrics.csv) vsebuje tudi pragove, občutljivost, specifičnost in števila za [matrike zmede](python/test_results/confusion.png). Za [ROC-krivulje](python/test_results/roc.png) zvezek uporabi [shranjene koordinate](python/test_results/roc_points.csv). Učne krivulje prebere iz datotek `AUCS.npy` in `LOSSES.npy` v `python/trained_models/`.

## Lokalno testiranje in učenje

Za oba načina potrebuješ še PyTorch, torchvision, scikit-learn in obdelane podatke v `PSUF5/data/processed/`. V tej mapi morajo biti `train_info.json`, `val_info.json`, `test_info.json` in pripadajoče rezine v mapah `mild/` in `severe/`.

- `MODE = "test"` ponovi testiranje treh izbranih modelov. Če imaš ločeni arhiv `PSUF5_final_weights.zip`, ga razširi v `PSUF5/python/`. Uteži bodo v podmapah `trained_models/` na poteh iz [izbora modelov](python/test_results/selection.json).
- `MODE = "train"` začne novo učenje, določi pragove in izvede testiranje. Za začetne uteži ImageNet je potreben dostop do strežnika PyTorch ali že prenesene uteži v predpomnilniku.

Po spremembi načina ponovno zaženi jedro in vse celice. Vsak nov zagon učenja ali testiranja piše v svojo mapo pod `python/local_runs/`. Git prezre to mapo, uteži, CT-podatke in posamične napovedi. Pred deljenjem po lokalnem učenju zaženi in shrani zvezek v načinu `results`, ker lahko izpisi celic vsebujejo CT-rezine.
