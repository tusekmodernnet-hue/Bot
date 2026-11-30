# Bot — system badawczy dla kontraktów perpetual na kryptowaluty

System bada, testuje i waliduje strategie na kontraktach perpetual. Handel realny jest wyłączony.

**Stan na 2026-11-30: badania trwają.** Właściciel polecił szukać dalej, aż do skutku. Trzydzieści dwie
prerejestrowane rundy (246 prób) nie dały strategii, która przeszłaby walidację. Sprawdzone rodziny: reguły dzienne
i godzinowe, SMC/ICT i day trading na 15m, scalping na zleceniach limit na 1m, przepływ zleceń i likwidacje, otwarcie
sesji NY, baza i funding (carry, rozliczenia, różnice między giełdami, cash-and-carry na kontraktach kwartalnych),
arbitraż statystyczny, short nowych tokenów i kontraktów (Binance i OKX), rozwodnienie podaży, odblokowania tokenów,
pozycje top traderów, kombinacja 28 wskaźników technicznych w przekroju (CTREND z pracy w JFQA, runda 23: Sharpe
−0,76), sprzedaż jednodniowych opcji BTC i ETH na Deribit (runda 25: Sharpe −1,85), weekendowy kalendarz tych
opcji (runda 26), cotygodniowa sprzedaż straddle'a opcji miesięcznych z dziennym zabezpieczeniem delty (runda 27:
Sharpe −0,55, strata w każdym roku 2020–2025) oraz cash-and-carry na kontraktach kwartalnych 12 altcoinów Binance
COIN-M (runda 28: Sharpe 0,63, DSR 0,10, korelacja z R24A 0,67), a także czynnik adopcji sieci z danych on-chain
Coin Metrics (runda 29: Sharpe −0,11, obsunięcie −56,6%), długoterminowe odwrócenie z 52 tygodni (runda 30:
Sharpe −0,00), wariancja śróddzienna z 15-minutowych zwrotów (runda 31: Sharpe −0,41, obsunięcie −55,9%), trend
z kanału Donchiana tylko long na 20 najpłynniejszych perpach (runda 32: Sharpe 0,46, obsunięcie −15,3%, słabiej niż
SMA200 na BTC i ETH) i przekrojowy basis kontraktów kwartalnych COIN-M z dziennym rebalansem (runda 33: Sharpe
−0,59, obsunięcie −65,1%; bez kosztów Sharpe 0,61, ale obrót około 135× rocznie zjadł zysk).
Najlepsze tropy:
- R9A (wspólna pula shortów nowych kontraktów z koszykiem altcoinów): Sharpe OOS 1,30 i obsunięcie −24,5%, ale DSR
  0,59 i PBO 0,51 nie spełniają kryteriów, a większość zysku OOS przypada na styczeń–maj 2025. Ta sama reguła na OKX
  (R19A) dała Sharpe 0,24, co osłabia trop.
- R21A (short 14 dni przed odblokowaniem co najmniej 1% podaży dla zespołu i inwestorów): Sharpe 0,90, obsunięcie
  −10,1%, DSR 0,28; zyski tylko w latach 2024–2025.
- R24A (long spot BTC i ETH, short najbliższego kontraktu kwartalnego, gdy zablokowana baza bije bony 3M): Sharpe
  ponad bony 1,19, obsunięcie −3,7%, +13,6% w 3,4 roku, dodatni w każdym reżimie i na Deribit (1,05). DSR 0,49
  i 9 wejść przy progu 10 nie spełniają kryteriów; rok 2023 −1,4%. Korelacja z R9A i R21A bliska zera.
- R26A (sprzedaż straddle'a opcji dziennych Deribit w sobotę o 08:00 UTC, kupno w niedzielę): wzór dni tygodnia z
  diagnostyki rundy 25 (lata 2022–2025) potwierdzony na wcześniejszych, niewidzianych danych 2020–2021. Sharpe ponad
  bony 0,99, obsunięcie −12,8%, PSR 0,92, ale DSR 0,37; kupno w niedzielę na BTC nie zarobiło.

Holdout (od 2025-06-01) nigdy nie został otwarty.
Wyniki: `research/results/`, rejestr prób: `research/registry.jsonl`, prerejestracje: `research/preregistration.md`.
Pełny opis danych, architektury, protokołu badawczego i limitów ryzyka znajduje się w dokumencie projektu
„System Quant Krypto — Etap 1”. Zasady, których kod nie może łamać, są w [CLAUDE.md](CLAUDE.md).

## Stan prac

| Etap | Stan |
| --- | --- |
| 1. Research danych, architektura, protokół | Gotowe |
| 2. Fundament: dane, magazyn, backtest, statystyka, rejestr | Gotowe, 486 testów przechodzi |
| 3. Odkrywanie i walidacja strategii (H1–H7, ML, rundy 2–33) | W toku: 246 prób w trzydziestu dwóch rundach, brak kandydata |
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
| `cqs.data.store` | Magazyn Parquet + DuckDB, manifest źródeł, odcisk danych dla eksperymentów; odcięcie miesiąca (`until`, pliki holdoutu nie trafiają na dysk) i uzupełnianie dni niepełnych w plikach miesięcznych z plików dziennych (`fill_days`) |
| `cqs.data.guard` | Blokada holdoutu (od 2025-06-01), otwierana tylko jawnie i z wpisem w rejestrze |
| `cqs.data.universe` | Uniwersum point-in-time: wiek, aktywny obrót, płynność, kontrakty zdjęte z giełdy |
| `cqs.data.spotmap` | Dopasowanie perpetual → para spot (z mnożnikiem kontraktu), daty pierwszych notowań, pobranie danych rundy 7 |
| `cqs.data.quarterly`, `cqs.data.deribit` | Kontrakty kwartalne Binance USDⓈ-M i COIN-M (dostawa, odcięcie rekordów po dostawie, kontrakty altcoinów COIN-M pobierane do 05.2025) i dane Deribit (świece 1h, funding godzinowy) |
| `cqs.data.deribit_options` | Opcje Deribit dla rund 25–27 (runda 26: soboty i niedziele 2020–2021, drobniejsza siatka strike'ów, osobne zbiory; runda 27: opcje miesięczne sprzedawane w piątki 2020–2025 i ich świece godzinowe do wygaśnięcia): świece 1m wygasłych opcji od 08:00 do 08:59 (call i put przy cenie bieżącej), perpetual w tych minutach, ceny rozliczenia; rekordy od początku holdoutu odrzucane przed zapisem |
| `cqs.data.hyperliquid` | Publiczne API Hyperliquid dla rundy 13: lista kontraktów z wycofanymi, świece 1d, funding godzinowy, tylko dane sprzed holdoutu |
| `cqs.data.okx` | Archiwum dzienne OKX dla rund 19 i 20 (świece 1m i funding wszystkich swapów, z wycofanymi): dni UTC składane z dwóch plików UTC+8, okresy notowań łączone ponad zmianą formatu z 20.08.2023, wartości kontraktów z plików albo z obrotu na Binance, SHA-256 każdego pliku; plików z godzinami holdoutu nie pobiera |
| `cqs.data.coinmetrics` | Coin Metrics Community dla rund 14, 21 i 29: mapa symboli futures Binance (z wycofanymi), szacowana podaż tokenów w obiegu (CapMrktEstUSD / PriceUSD) i liczba adresów z saldem (AdrBalCnt, tylko aktywa z darmowego katalogu), tylko dane sprzed holdoutu |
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
| `cqs.research.run_round3` … `run_round33` | Rundy 3–33 (od rundy 5: DSR z wariancją estymatora 1/T; od rundy 6: zwrot ponad bony od depozytu; runda 6: potwierdzenie na Deribit; runda 13: replikacja R9A na Hyperliquid; runda 14: rozwodnienie podaży; runda 15: różnica fundingu Binance i Deribit; runda 16: przechwycenie fundingu wokół rozliczenia; runda 17: ruch ceny w sekundach po rozliczeniu; runda 18: short w godzinach po debiucie; runda 19: replikacja R9A na OKX; runda 20: arbitraż fundingu altów Binance i OKX; runda 21: short przed odblokowaniem tokenów zespołu i inwestorów; runda 22: podążanie za pozycjami top traderów Binance; runda 23: CTREND, kombinacja 28 wskaźników technicznych w przekroju; runda 24: cash-and-carry spot / kontrakt kwartalny wobec bonów; runda 25: sprzedaż jednodniowych straddle'i ATM na Deribit; runda 26: weekendowy kalendarz tych opcji na danych 2020–2021; runda 27: cotygodniowa sprzedaż straddle'a opcji miesięcznych z dziennym zabezpieczeniem delty perpetualem; runda 28: cash-and-carry rundy 24 na kontraktach kwartalnych 12 altcoinów Binance COIN-M; runda 29: czynnik adopcji sieci NET, tygodniowy wzrost liczby adresów z saldem z Coin Metrics; runda 30: długoterminowe odwrócenie, ujemny zwrot z 52 tygodni; runda 31: wariancja zrealizowana z 15-minutowych zwrotów z 28 dni, long najniższej i short najwyższej tercyli; runda 32: trend z kanału Donchiana według Zarattiniego, Paganiego i Barbona, tylko long, co miesiąc 20 najpłynniejszych perpów; runda 33: przekrojowy basis kontraktów kwartalnych Binance COIN-M według Chi, Hao, Hu i Ran, codziennie long tercyla o najwyższym basis i short tercyla o najniższym) |
| `cqs.research.final_r9a` | Test końcowy R9A na holdoucie: gotowy, uruchamiany tylko za zgodą właściciela (blokada holdoutu, cytat zgody, jednorazowo) |
| `cqs.research.diag_gross`, `diag_gross_round5`, `diag_round25` | Diagnostyka wyników przed kosztami rund 3, 5 i 25 (nie jest próbą) |
| `cqs.research.diag_capacity_r9a` | Diagnostyka pojemności R9A: wpływ na cenę z modelu pierwiastkowego wobec poślizgu z backtestu (nie jest próbą) |
| `cqs.strategies` | Prerejestrowane rodziny H1–H7, rundy 2–6 (`intraday`: SMC/ICT, ORB, VWAP; `scalping`: plany zleceń limit; `orderflow`: przepływ agresora, OI, ORB NY z filtrem; `basis`: kontrakt frontowy, baza, funding; `carry_multi`, `statarb`, `listings`: runda 7; `supply`: runda 8; `listing_risk`: rundy 9, 12, 13 i 19; `pumps`: runda 10; `short_demand`: runda 11; `hl_listings`: runda 13; `dilution`: runda 14; `funding_spread`: runda 15; `funding_capture`: runda 16; `ex_funding`: runda 17; `listing_day`: runda 18; `okx_listings`: runda 19; `funding_arb`: runda 20; `unlocks`: runda 21; `top_traders`: runda 22; `ctrend`: runda 23; `cash_carry`: rundy 24 i 28; `short_straddle`: runda 25; `weekend_straddle`: runda 26; `hedged_straddle`: runda 27; `network`: runda 29; `lt_reversal`: runda 30; `realized_var`: runda 31; `donchian_trend`: runda 32; `basis_xs`: runda 33) |

## Zasady czasu (brak look-ahead)

- Decyzja z zamknięcia świecy *t* jest wykonywana na otwarciu świecy *t+1*.
- Dane metrics (OI, long/short) są dostępne 5 minut po znaczniku czasu, dane dzienne spoza giełdy 1 dzień później.
- Funding obciąża pozycję utrzymywaną w chwili rozliczenia: long płaci dodatnią stawkę, short ją otrzymuje.
- Stop wypełnia się po cenie stopu, a przy luce po gorszym otwarciu.
- Pozycja w kontrakcie, który przestał być notowany, jest zamykana po ostatniej cenie z 2% dodatkowego poślizgu.
