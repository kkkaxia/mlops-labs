<a id="readme-top"></a>

<p align="right"><a href="README.md">English</a> | <b>Polski</b></p>

<img src="docs/banner.png" alt="Baner z tytułem i wykresem: strojenie daje 0,6 punktu w samym szukaniu i traci 0,4 punktu na nowych wierszach, w granicach szumu" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/mlops-labs/ci.yml?style=for-the-badge&label=testy&color=1e2648)](https://github.com/kkkaxia/mlops-labs/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![Licencja: MIT](https://img.shields.io/badge/licencja-MIT-b5470f?style=for-the-badge)](LICENSE)

# Laboratoria z MLOps

Jedno polecenie, `dvc repro --force`, przygotowuje dane, trenuje model, liczy metryki i zapisuje uruchomienie w MLflow. Każdy, kto je wykona, dostanie te same
liczby. Laboratoria mierzą potem, ile do tego modelu dodaje Optuna: 50 prób podnosi wynik w samym szukaniu o 0,6 punktu, ale nowe dane tego
zysku nie potwierdzają. Potwierdzają go na tabeli 36 razy większej.

[Laboratoria](#laboratoria) | [Strojenie](#czy-strojenie-pomaga) | [Znalezione błędy](#błędy-znalezione-przy-przepisywaniu) | [Uruchomienie](#uruchomienie) | [Struktura](#struktura)

## Laboratoria

Opisy laboratoriów są po angielsku.

<table>
<tr>
<td width="50%"><a href="labs/01_versions/README.md"><img src="docs/cards/01_versions.png" alt="Które z trzech etapów uruchamiają się ponownie po czterech rodzajach zmian" width="100%"></a><br><b><a href="labs/01_versions/README.md">1. Wersje danych i etapów</a></b><br>DVC powtarza tylko te etapy, do których zmiana dociera. Siedem kroków porównanych z grafem pipeline'u.</td>
<td width="50%"><a href="labs/02_tuning/README.md"><img src="docs/cards/02_tuning.png" alt="Zysk ze strojenia: +0,6 w szukaniu, -0,4 na nowych wierszach" width="100%"></a><br><b><a href="labs/02_tuning/README.md">2. Strojenie z Optuną</a></b><br>100 szukań: 50 podziałów 569 guzów, 10 podziałów 20 640 okręgów, 20 ziaren losowych, 20 tabel z losowymi odpowiedziami.</td>
</tr>
<tr>
<td><a href="labs/02_pruning/README.md"><img src="docs/cards/02_pruning.png" alt="Wytrenowane drzewa: 100% bez przerywania, 100% w pierwszej wersji, 58% teraz" width="100%"></a><br><b><a href="labs/02_pruning/README.md">2. Przerywanie słabych prób</a></b><br>Przerywanie (pruning) oszczędza 42% drzew. W pierwszej wersji nie oszczędzało nic, bo pytanie padało po treningu.</td>
<td><a href="labs/03_tracking/README.md"><img src="docs/cards/03_tracking.png" alt="Błędne odpowiedzi: zawsze 6 przy innych ziarnach, od 1 do 10 przy innych podziałach" width="100%"></a><br><b><a href="labs/03_tracking/README.md">3. Uruchomienia w MLflow</a></b><br>Te same ustawienia dają 93,0% albo 99,3%, zależnie od podziału danych.</td>
</tr>
</table>

## Czy strojenie pomaga?

Optuna pokazuje najlepszy wynik walidacji krzyżowej, jaki znalazła. Jest to najwyższa z 50 liczb, więc część tego wyniku to szczęście. Żeby sprawdzić, ile
z niego zostaje, każdy podział danych na część treningową i testową ma własne szukanie, a zwycięzca jest porównany z domyślnym lasem losowym na wierszach, których szukanie nie używało.

<img src="docs/tuning.gif" alt="Animacja 50 prób Optuny na 569 guzach: najlepszy wynik w szukaniu rośnie do 0,7 punktu ponad domyślny las, a na nowych wierszach te same lasy kończą na 0,0. We wszystkich 50 szukaniach: +0,6 ± 0,5 w szukaniu, -0,4 ± 1,1 na nowych wierszach" width="100%">

Po lewej pierwsze z siedmiu szukań, których zyski są tak samo blisko średniej. Obie tabele opisuje [laboratorium 2](labs/02_tuning/README.md).

- **569 guzów:** w samym szukaniu dokładność rośnie o 0,6 punktu. Na nowych wierszach różnica wynosi -0,4 ± 1,1 punktu, czyli mieści się w granicach szumu.
  Niewielkiego zysku nie można wykluczyć.
- **20 640 okręgów Kalifornii:** zysk na nowych wierszach to 0,9 ± 0,4 punktu R2, we wszystkich 10 podziałach. Ta metoda znajduje więc zysk, jeśli on istnieje.
- **Losowe odpowiedzi:** poprawny wynik to 50%, a szukanie podaje średnio 54,5%.

„W granicach szumu” znaczy, że różnica jest mniejsza niż połowa szerokości jej 95-procentowego przedziału. Krok po kroku pokazuje to
[notatnik](notebooks/tour.ipynb).

## Błędy znalezione przy przepisywaniu

Każdy skutek został powtórzony przez uruchomienie pierwszej wersji albo jej ustawień. Liczby z laboratorium 2 dotyczą tabeli 569 guzów.

| Lab | Błąd | Skutek | Teraz |
|---|---|---|---|
| 1 | dane w DVC z magazynem na jednym komputerze | nikt inny nie mógł pobrać `housing.csv` | skrypt pobierania, MD5 takie samo jak na zajęciach |
| 1 | dwie listy pakietów | pandas 3.0.6 w jednej, 3.1.0 w drugiej | jedna lista, najniższe wersje sprawdzone |
| 2 | szukanie bez ustalonego ziarna, ocenione na jednym podziale | 20 ziaren dało 20 różnych zwycięzców | ustalone ziarna, 50 podziałów |
| 2 | pytanie o przerwanie zadane po treningu | 377 z 800 prób „przerwanych”, żadnego oszczędzonego drzewa | pytanie po każdym drzewie, o 42% mniej drzew |
| 2 | wiersze wklejone z instrukcji do `pruning.py` | `SyntaxError`, plik się nie uruchamiał | usunięte |
| 3 | adres serwera wpisany w kodzie | bez serwera błąd po około czterech minutach | lokalny folder, serwer w zmiennej |

## Uruchomienie

```bash
git clone https://github.com/kkkaxia/mlops-labs.git
cd mlops-labs
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
dvc repro --force
```

Trwa to kilka sekund i musi dać metryki zapisane w [`metrics.json`](metrics.json). Wyniki są w gicie, więc bez `--force` świeżo sklonowane repozytorium
pominęłoby ostatni etap. Potem zwykłe `dvc repro` uruchamia tylko to, co się zmieniło. Ustawienia są
w [`params.yaml`](params.yaml). Serwer ani konto nie są potrzebne. Uruchomienia można obejrzeć po wpisaniu
`mlflow ui --port 5050 --backend-store-uri sqlite:///mlflow/mlflow.db`.

Każde laboratorium ma własny skrypt, na przykład `python labs/01_versions/run.py`, który zapisuje obok siebie `figure.png` i `results.json`. Laboratoria 1 i 2
pobierają raz tabelę California Housing (0,4 MB).

Testy: `pytest`, kilka minut. Uruchamiają laboratoria od nowa i porównują liczby z zapisanymi. Szukania z laboratorium 2 trwają godziny, więc ich wyniki są
zapisane: testy powtarzają jeden podział z przerywaniem, od nowa oceniają czterech zapisanych zwycięzców i sprawdzają, czy pozostałe wiersze są możliwe.
Notatnik sprawdza `pytest --nbmake notebooks`.

## Struktura

```text
dvc.yaml, params.yaml    etapy pipeline'u i ich ustawienia
labs/                    osobny folder na każde laboratorium: opis, skrypt, rysunek, liczby
notebooks/               jeden notatnik, pytanie o strojenie krok po kroku
src/mlopslab/
  stages/                prepare, train, evaluate
  tracking.py            metryki i MLflow
  tuning.py, pruning.py  szukanie parametrów z Optuną
  evaluate.py            różnica dwóch wyników z przedziałem
  versions.py            uruchamia pipeline w kopii i podaje, które etapy ruszyły
  data.py, housing.py    dwie tabele
data/                    jedna otwarta tabela, źródła i licencje
tests/                   małe przykłady ze znaną odpowiedzią
```

## Ograniczenia

- Wszystko działa na jednym komputerze. Nie ma wspólnego magazynu danych, rejestru modeli ani wdrożenia.
- Strojone były tylko lasy losowe, w zakresach z zajęć. Inny model mógłby zyskać więcej na małej tabeli.
- Sąsiednie okręgi mogą trafić na obie strony podziału, więc dla nowego regionu R2 byłoby pewnie niższe. Porównanie dwóch lasów jest uczciwe, bo oba dostają te same
  wiersze.

## O projekcie

Zadania z przedmiotu Infrastruktura chmurowa i MLOps na Politechnice Lubelskiej, semestr zimowy 2026/2027. Pierwsze wersje są
w [historii repozytorium](https://github.com/kkkaxia/mlops-labs/commits/main), kod został przepisany w grudniu 2026. Dane i licencje opisuje
[`data/README.md`](data/README.md).

Kontakt: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">do góry</a>)</p>
