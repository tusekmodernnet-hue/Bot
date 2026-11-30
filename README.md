# Bot — system badawczy dla kontraktów perpetual na kryptowaluty

System bada, testuje i waliduje strategie na kontraktach perpetual. Handel realny jest wyłączony.

**Stan na 2026-11-26: badania trwają.** Właściciel polecił szukać dalej, aż do skutku. Dwanaście prerejestrowanych rund
(210 prób: dzienne, godzinowe, SMC/ICT i day trading na 15m, scalping na zleceniach limit na 1m, przepływ zleceń,
likwidacje, otwarcie sesji NY, baza kontraktów kwartalnych wobec fundingu, carry spot–perpetual na wielu monetach,
arbitraż statystyczny Avellanedy i Lee, short nowych tokenów i nowych kontraktów, wiek tokena, kontrola ryzyka
tych shortów, short po gwałtownym wzroście, short przy skrajnie ujemnym fundingu i wcześniejsze wejście w short nowego kontraktu) nie dało strategii, która przeszłaby walidację. Najlepszy trop to R9A (wspólna pula shortów nowych
kontraktów z koszykiem altcoinów): Sharpe OOS 1,30 i obsunięcie −24,5%, ale DSR 0,59 i PBO 0,51 nie spełniają
kryteriów, a większość zysku OOS przypada na styczeń–maj 2025 (Sharpe OOS bez 2025: 0,67).
Short po gwałtownym wzroście płynnych tokenów (R10A) traci (Sharpe OOS −0,90), więc przewaga R9A nie przenosi się
na gwałtowne wzrosty starszych tokenów. Short starszych tokenów przy skrajnie ujemnym fundingu (R11A) też traci
(Sharpe OOS −0,83): shorty mają rację co do ceny tylko nieznacznie, a funding, który płacą, jest wyższy.
Wejście w short nowego kontraktu dzień wcześniej, na zamknięciu dnia debiutu (R12A), daje prawie to samo co R9A
(Sharpe OOS 1,29, obsunięcie −22,7%, korelacja dziennych wyników z R9A 0,93), więc nie zmienia oceny tropu.
Holdout (od 2025-06-01) nigdy nie został otwarty.
Wyniki: `research/results/`, rejestr prób: `research/registry.jsonl`, prerejestracje: `research/preregistration.md`.
Pełny opis danych, architektury, protokołu badawczego i limitów ryzyka znajduje się w dokumencie projektu
„System Quant Krypto — Etap 1”. Zasady, których kod nie może łamać, są w [CLAUDE.md](CLAUDE.md).

## Stan prac

| Etap | Stan |
| --- | --- |
| 1. Research danych, architektura, protokół | Gotowe |
| 2. Fundament: dane, magazyn, backtest, statystyka, rejestr | Gotowe, 303 testy przechodzą |
| 3. Odkrywanie i walidacja strategii (H1–H7, ML, rundy 2–12) | W toku: 210 prób w dwunastu rundach, brak kandydata |
| 4. Paper trading i raport końcowy | Nie startuje: brak strategii, która przeszła walidację |

## Szybki start

```bash
pip install -e ".[dev]"
python -m pytest                                    # testy na przypadkach o znanym wyniku
cqs symbols > symbols.txt                           # wszystkie kontrakty USDT, łącznie ze zdjętymi z giełdy
cqs download --symbols BTCUSDT ETHUSDT --interval 1h --metrics
cqs validate --symbols BTCUSDT ETHUSDT --interval 1h
```

Dane trafiają do `data/` i nie są commitowane. Każdy plik z archiwum jest weryfikowany sumą SHA-256.

## Moduły

| Moduł | Rola |
| --- | --- |
| `cqs.data.archive` | Klient publicznego archiwum Binance: listing, pobieranie, sumy kontrolne, cache |
| `cqs.data.parsers` | Parsowanie plików z nagłówkiem i bez, znaczniki czasu w ms i µs |
| `cqs.data.validate` | Luki, duplikaty, błędne świece OHLC i kontrakty-zombie po delistingu |
| `cqs.data.store` | Magazyn Parquet + DuckDB, manifest źródeł, odcisk danych dla eksperymentów |
| `cqs.data.guard` | Blokada holdoutu (od 2025-06-01), otwierana tylko jawnie i z wpisem w rejestrze |
| `cqs.data.universe` | Uniwersum point-in-time: wiek, aktywny obrót, płynność, kontrakty zdjęte z giełdy |
| `cqs.data.spotmap` | Dopasowanie perpetual → para spot (z mnożnikiem kontraktu), daty pierwszych notowań, pobranie danych rundy 7 |
| `cqs.data.quarterly`, `cqs.data.deribit` | Kontrakty kwartalne Binance (dostawa, odcięcie rekordów po dostawie) i dane Deribit (świece 1h, funding godzinowy) |
| `cqs.data.hyperliquid` | Publiczne API Hyperliquid dla rundy 13: lista kontraktów z wycofanymi, świece 1d, funding godzinowy, tylko dane sprzed holdoutu |
| `cqs.data.okx` | Archiwum dzienne OKX dla rund 19 i 20 (świece 1m i funding wszystkich swapów, z wycofanymi): dni UTC składane z dwóch plików UTC+8, okresy notowań łączone ponad zmianą formatu z 20.08.2023, wartości kontraktów z plików albo z obrotu na Binance, SHA-256 każdego pliku; plików z godzinami holdoutu nie pobiera |
| `cqs.data.coinmetrics` | Coin Metrics Community dla rund 14 i 21: mapa symboli futures Binance (z wycofanymi) i szacowana podaż tokenów w obiegu (CapMrktEstUSD / PriceUSD), tylko dane sprzed holdoutu |
| `cqs.data.unlocks` | Harmonogramy odblokowań tokenów dla rundy 21 z adapterów DefiLlama (publiczne lustro, przypięty commit): `tools/ts_ast_dump.js` tylko parsuje pliki TypeScript, a ograniczony ewaluator liczy wpisy cliff i step kategorii zespołu i inwestorów; kodu adapterów nie uruchamia. Wynik w `research/data/unlock_*` |
| `cqs.data.positioning` | Wskaźniki pozycjonowania z archiwum Binance (zbiór metrics, migawki co 5 minut) dla rundy 22: stosunki long/short top traderów i wszystkich rachunków oraz wskaźnik taker, dzienne średnie z liczbą migawek z wartością (archiwum nie ma wskaźników top traderów od 31.12.2021 do 14.12.2022); plików z dniami holdoutu nie pobiera |
| `cqs.data.minute_windows` | Świece 1m (transakcje i indeks premii) z archiwum Binance tylko dla wybranych dni, z manifestem dni brakujących i sum SHA-256, dla rund 16 i 18 (osobne magazyny); dzień bez pliku dziennego brany z pliku miesięcznego; dni holdoutu odrzucane przed zapytaniem |
| `cqs.data.agg_windows` | Transakcje zagregowane (aggTrades) z archiwum Binance w krótkich oknach wokół wybranych chwil, ze stroną agresora (bid/ask), manifestem dni brakujących i sum SHA-256, dla rundy 17; okna sięgające holdoutu odrzucane przed zapytaniem |
| `cqs.backtest.engine` | Wykonanie na otwarciu następnej świecy, koszty, funding, stopy, wymuszone zamknięcia, pasmo rebalansu od kapitału albo od wagi docelowej |
| `cqs.backtest.limit_sim` | Konserwatywna symulacja zleceń limit na świecach 1m (wypełnienie tylko przy przejściu ceny) |
| `cqs.backtest.costs` | Model kosztów: prowizja, slippage, test warunków skrajnych (koszty ×2) |
| `cqs.backtest.metrics` | Sharpe, Sortino, Calmar, obsunięcia i ich czas, CAGR, metryki transakcji, ryzyko ogona |
| `cqs.research.stats` | Probabilistic i Deflated Sharpe Ratio, PBO metodą CSCV |
| `cqs.research.registry` | Rejestr eksperymentów `research/registry.jsonl`, w tym nieudanych |
| `cqs.research.benchmarks` | Benchmarki, które musi pobić każda strategia |
| `cqs.research.run_family`, `run_ext` | Pełna ocena rodziny: warianty, walk-forward, PBO, DSR, reżimy, koszty ×2 |
| `cqs.research.ml_meta` | Meta-model LightGBM z purgingiem i embargo oraz jego punkt odniesienia |
| `cqs.research.run_round3` … `run_round22` | Rundy 3–22 (od rundy 5: DSR z wariancją estymatora 1/T; od rundy 6: zwrot ponad bony od depozytu; runda 6: potwierdzenie na Deribit; runda 13: replikacja R9A na Hyperliquid; runda 14: rozwodnienie podaży; runda 15: różnica fundingu Binance i Deribit; runda 16: przechwycenie fundingu wokół rozliczenia; runda 17: ruch ceny w sekundach po rozliczeniu; runda 18: short w godzinach po debiucie; runda 19: replikacja R9A na OKX; runda 20: arbitraż fundingu altów Binance i OKX; runda 21: short przed odblokowaniem tokenów zespołu i inwestorów; runda 22: podążanie za pozycjami top traderów Binance) |
| `cqs.research.final_r9a` | Test końcowy R9A na holdoucie: gotowy, uruchamiany tylko za zgodą właściciela (blokada holdoutu, cytat zgody, jednorazowo) |
| `cqs.research.diag_gross`, `diag_gross_round5` | Diagnostyka wyników przed kosztami rund 3 i 5 (nie jest próbą) |
| `cqs.research.diag_capacity_r9a` | Diagnostyka pojemności R9A: wpływ na cenę z modelu pierwiastkowego wobec poślizgu z backtestu (nie jest próbą) |
| `cqs.strategies` | Prerejestrowane rodziny H1–H7, rundy 2–6 (`intraday`: SMC/ICT, ORB, VWAP; `scalping`: plany zleceń limit; `orderflow`: przepływ agresora, OI, ORB NY z filtrem; `basis`: kontrakt frontowy, baza, funding; `carry_multi`, `statarb`, `listings`: runda 7; `supply`: runda 8; `listing_risk`: rundy 9, 12, 13 i 19; `pumps`: runda 10; `short_demand`: runda 11; `hl_listings`: runda 13; `dilution`: runda 14; `funding_spread`: runda 15; `funding_capture`: runda 16; `ex_funding`: runda 17; `listing_day`: runda 18; `okx_listings`: runda 19; `funding_arb`: runda 20; `unlocks`: runda 21; `top_traders`: runda 22) |

## Zasady czasu (brak look-ahead)

- Decyzja z zamknięcia świecy *t* jest wykonywana na otwarciu świecy *t+1*.
- Dane metrics (OI, long/short) są dostępne 5 minut po znaczniku czasu, dane dzienne spoza giełdy 1 dzień później.
- Funding obciąża pozycję utrzymywaną w chwili rozliczenia: long płaci dodatnią stawkę, short ją otrzymuje.
- Stop wypełnia się po cenie stopu, a przy luce po gorszym otwarciu.
- Pozycja w kontrakcie, który przestał być notowany, jest zamykana po ostatniej cenie z 2% dodatkowego poślizgu.
