# Prerejestracja hipotez — krok 3

Data rejestracji: 2026-11-24. Ten plik powstał **przed** pierwszym testem którejkolwiek strategii. Commit z tym
plikiem jest dowodem, że definicje i siatki parametrów nie zostały dopasowane do wyników. Każda późniejsza
zmiana wymaga nowego wpisu w sekcji „Zmiany” z uzasadnieniem i liczy się jako nowe próby w rejestrze.

## Wspólne zasady

- **Dane:** okres badawczy 2020-01-01 – 2025-05-31. Holdout (od 2025-06-01) pozostaje zablokowany.
- **Uniwersum:** point-in-time top 50 kontraktów USDT według średniego dziennego obrotu z 30 dni. Kontrakt musi
  mieć co najmniej 90 dni notowań i co najmniej 20 mln USDT dziennego obrotu (`UniverseRules()`).
- **Decyzje:** strategie dzienne decydują na zamknięciu dnia UTC i wykonują transakcję na otwarciu kolejnej
  świecy. Strategie godzinowe decydują na zamknięciu godziny.
- **Koszty:** prowizja taker 0,05% za stronę. Slippage wynosi 2 pb dla BTC i ETH oraz 10 pb dla pozostałych
  kontraktów. Funding jest rzeczywisty. Test warunków skrajnych liczy koszty ×2.
- **Wielkość pozycji:** każda pozycja ma docelową zmienność 15% rocznie / √(liczba pozycji), liczoną z
  odchylenia dziennych zwrotów z 30 dni. Portfel ma limit dźwigni brutto 2×, maksymalnie 1× na pozycję
  w BTC i ETH oraz 0,25× na pozycję w pozostałych kontraktach.
- **Benchmarki:** `BENCH/buy_and_hold` (1× BTC, rebalansowane dziennie) oraz `BENCH/trend_sma200`.
- **Ocena:** walk-forward z 24 miesiącami treningu i 3 miesiącami testu, przesuwany co 3 miesiące. W oknie
  treningowym wybierany jest wariant o najwyższym Sharpe, a wynik out-of-sample to sklejone okna testowe.
  Dla każdej rodziny liczę PBO (CSCV, 16 bloków) na wszystkich wariantach oraz Deflated Sharpe z liczbą prób
  z rejestru.

## Rodziny hipotez i siatki parametrów

### H1 — trend czasowy (time-series momentum)
- Sygnał: znak zwrotu z ostatnich L dni. Pozycja long przy zwrocie > 0, short (lub brak pozycji) przy ≤ 0.
- L ∈ {20, 40, 60, 90, 120} dni; tryb ∈ {long/short, tylko long}. **10 wariantów.**
- Rynki: BTC i ETH razem oraz osobno całe uniwersum (walidacja krzyżowa).

### H2 — momentum i odwrócenie przekrojowe
- H2a, momentum: ranking zwrotu z L dni z pominięciem ostatniego dnia, L ∈ {7, 14, 30, 60, 90}. Long górny
  kwintyl, short dolny kwintyl, rebalans co 7 dni. Neutralność ∈ {dolarowa, beta do BTC}. **10 wariantów.**
- H2b, krótkoterminowe odwrócenie: ranking zwrotu z L ∈ {1, 3} dni, odwrotnie do momentum (long przegrani,
  short zwycięzcy), rebalans dzienny, neutralność dolarowa. **2 warianty.**

### H3 — tłok w pozycjach (funding i open interest)
- H3a, przekrojowo: ranking średniego fundingu z W dni, W ∈ {1, 3, 7, 14}. Long dolny kwintyl (najtańszy
  long), short górny kwintyl, rebalans dzienny, neutralność dolarowa. **4 warianty.**
- H3b, BTC i ETH w czasie: short, gdy z-score fundingu z 30 dni > Z, a OI wzrósł o więcej niż 10% w 3 dni.
  Long przy warunkach lustrzanych. Wyjście po H dniach. Z ∈ {1,5; 2,0}, H ∈ {3, 7}. **4 warianty.**
  OI z metryk 5-minutowych z opóźnieniem 5 minut.

### H4 — carry (premia za funding)
- Long spot i short perpetual na BTC i ETH, gdy średni funding z 3 dni w ujęciu rocznym > T. Wyjście, gdy
  spadnie poniżej T/2. T ∈ {5%, 10%, 20%}. **3 warianty.** Koszty liczone na dwóch nogach. Wymaga danych spot.

### H5 — reżim zmienności
- Nakładka na H1–H3, nie samodzielna strategia. Ekspozycja skalowana odwrotnie do zmienności z 30 dni
  albo stała. Porównanie wariantu z nakładką i bez niej. **2 warianty na każdą rodzinę bazową.**

### H6 — fałszywe wybicia (świece godzinowe)
- Cena przebija maksimum (minimum) z N godzin, a w ciągu M świec zamyka się z powrotem wewnątrz zakresu.
  Wtedy wchodzę w przeciwnym kierunku. Stop za ekstremum wybicia, wyjście na środku zakresu albo po 24 h.
- N ∈ {24, 72, 168}, M ∈ {1, 3}. **6 wariantów.** Rynki: BTC, ETH i top 20 uniwersum.

### H7 — filtry zewnętrzne
- Bramka nakładana na najlepszą rodzinę z H1–H6: Fear & Greed (skrajne wartości < 20 lub > 80), MVRV
  (powyżej 3,0) i VIX (powyżej 30). Każdy filtr działa osobno, z opóźnieniem 1 dnia. **3 warianty.**

### ML — meta-model
- Gradient boosting (LightGBM) łączący sygnały H1–H7 oraz zmienność i funding jako cechy. Etykieta to znak
  zwrotu z kolejnych 5 dni. Walk-forward z purgingiem 5 dni i embargo 5 dni.
- Model zostaje tylko wtedy, gdy out-of-sample pobije równoważoną kombinację sygnałów (risk parity).
  **Uruchamiany dopiero po H1–H7.**

## Kryteria akceptacji

Zgodnie z dokumentem z kroku 1: Sharpe OOS ≥ 1,0, DSR ≥ 0,95, PBO ≤ 0,25, maksymalne obsunięcie ≤ 25%, wynik
dodatni przy kosztach ×2, stabilność między reżimami i lepszy wynik niż oba benchmarki.

## Zmiany

- **2026-11-24, przed pierwszym testem: szczegóły wykonania, które nie są strojone.**
  - Strategie dzienne mają pasmo rebalansu 2% kapitału, żeby nie płacić za mikrokorekty wynikające z dryfu wag.
  - Strategie przekrojowe wymagają co najmniej 10 kontraktów z sygnałem. Przy mniejszej liczbie pozycji nie ma.
  - Strategie dzienne symuluję na świecach dziennych: decyzja na zamknięciu dnia UTC, wykonanie na otwarciu
    następnego.
  - Walk-forward pomija koszt przełączenia między wariantami przy zmianie wyboru. Ten koszt jest mały
    w porównaniu z dziennym rebalansem, ale go odnotowuję.
  - Reżimy rynku wyznacza BTC: hossa przy zwrocie z 90 dni > +20%, bessa przy < −20%, w pozostałych
    przypadkach konsolidacja. Wysoka zmienność to zrealizowana zmienność 30-dniowa BTC > 80% rocznie.
- **2026-11-24, przed testami H3b–H7: doprecyzowanie bez strojenia.**
  - H4: wielkość 1× brutto na parę spot/perp, dzielona równo między BTC i ETH. Prowizja spot jest wyższa niż
    na futures, więc noga spot ma +5 pb poślizgu (łącznie ok. 0,12% za stronę).
  - H5: wariant „bez nakładki” to cała siatka rodziny bazowej z wyłączonym celowaniem zmienności portfela
    (stała ekspozycja brutto 1×). Rodziny bazowe: H1 (BTC+ETH), H2a i H3a.
  - H7: bramka zeruje ekspozycję w dniu aktywnym. Nakładam ją na każdy z 10 wariantów H1 (BTC+ETH), czyli
    rodziny o najlepszym wyniku OOS z H1–H6, i ponownie przeprowadzam walk-forward. To 30 prób.

- **2026-11-24, przed testem H6 na top 20: szczegóły wykonania, bez zmiany siatki.**
  - Wynik H6 na BTC+ETH jest już znany (Sharpe OOS −1,11). Ten test wykonuję, bo był prerejestrowany. Jego 6 prób
    dopisuję do rodziny H6 (razem 12), więc DSR liczy obie części.
  - Uniwersum: point-in-time top 20 według średniego obrotu z 30 dni (`UniverseRules(top_n=20)`), z kontraktami
    zdjętymi z giełdy. Przynależność z zamknięcia dnia d pozwala otwierać transakcje od dnia d+1. Otwarta transakcja
    biegnie do swojego wyjścia, także gdy kontrakt wypadnie z top 20.
  - Limity pozycji jak we wspólnych zasadach: 1× na BTC i ETH, 0,25× na pozostałe kontrakty. Limit brutto 2×:
    nowe wejścia są proporcjonalnie zmniejszane w chwili otwarcia, otwartych transakcji nie tnę.
- **2026-11-24, przed testem meta-modelu ML: pełna specyfikacja, bez strojenia.** Wyniki H1–H7 są znane; model
  ma stałe hiperparametry i jedną wersję, więc nie ma czego dopasować do tych wyników.
  - Rynek: BTC i ETH, jeden model dla obu kontraktów. Decyzja na zamknięciu dnia, wykonanie na otwarciu następnego.
  - Cechy, wszystkie znane na zamknięciu dnia t: zwroty z L ∈ {1, 3, 20, 40, 60, 90, 120} dni (H1, H2b);
    percentyl zwrotu z 30 dni z pominięciem ostatniego dnia w przekroju uniwersum top 50 (H2a); suma fundingu
    z W ∈ {1, 3, 7, 14} dni i jego z-score z 30 dni (H3, H4); percentyl 14-dniowego fundingu w przekroju (H3a);
    zmiana OI z 3 dni z opóźnieniem 5 minut (H3b); zmienność zrealizowana z 30 dni (H5); suma kierunków wejść H6
    (N = 24, M = 1) z godzin dnia t (H6); Fear & Greed, MVRV i VIX z opóźnieniem 1 dnia (H7).
  - Etykieta: 1, gdy zwrot od otwarcia t+1 do otwarcia t+6 jest dodatni, w przeciwnym razie 0.
  - Model: LightGBM (binary) ze stałymi parametrami: 200 drzew, learning rate 0,05, 15 liści, minimum 50
    obserwacji w liściu, bagging 0,8 co iterację, feature fraction 0,8, seed 0.
  - Walk-forward: te same okna co rodziny (24 miesiące treningu, 3 miesiące testu, pierwszy test od 01.2022).
    Purging: w treningu zostają tylko dni, których etykieta jest znana przed początkiem testu (t + 6 ≤ start).
    Embargo: dodatkowe 5 dni przerwy przed testem.
  - Pozycja: long przy p > 0,5, w przeciwnym razie short, z tym samym rozmiarem co H1 (cel zmienności 15%,
    limit 1× na pozycję i 2× brutto) i pasmem rebalansu 2%.
  - Punkt odniesienia, czyli równoważona kombinacja sygnałów: znak średniej z sześciu kierunków o równej wadze:
    H1 (średnia znaków zwrotów z 20, 40, 60, 90 i 120 dni), H2a (+1 w górnym kwintylu momentum, −1 w dolnym),
    H2b (minus znak zwrotu z 3 dni), H3a (−1 w górnym kwintylu fundingu, +1 w dolnym), H3b (minus znak z-score
    fundingu, gdy |z| > 1,5) i H6 (znak sumy wejść z dnia). Rozmiar pozycji jak w modelu. H4 i H7 nie dają
    kierunku dla BTC i ETH, więc są tylko cechami modelu.
  - Rodzina „ML”, 2 próby. DSR liczę z liczbą wszystkich prób w rejestrze, bo model korzysta z całego programu
    badań. Model zostaje tylko wtedy, gdy spełni kryteria akceptacji i pobije punkt odniesienia out-of-sample.
  - Doprecyzowanie przed uruchomieniem: cel zmienności portfela potrzebuje 60 dni własnych pozycji strategii.
    Dlatego model i punkt odniesienia dostają sygnały od początku pierwszego okna testowego, przez pierwsze 60 dni
    są płaskie, a wynik OOS obu liczę od 61. dnia. Obie strategie mają identyczne okno oceny.

## Runda 2 (prerejestracja 2026-11-25, przed jakimkolwiek testem tej rundy)

Runda 1 (111 prób) nie dała kandydata. Właściciel wybrał jedną, ostatnią rundę 2 z najwyżej trzema hipotezami.
Dwie pierwsze wynikają z obserwacji rundy 1, więc są obciążone wiedzą o tych danych. Dlatego kryterium DSR
w tej rundzie liczę z liczbą **wszystkich** prób w rejestrze (cały program badań), a nie tylko danej rodziny.
Holdout pozostaje zablokowany. Jeśli runda 2 nie da kandydata, kończę szukanie strategii kierunkowych na tych
danych. Wspólne zasady (koszty, rozmiar pozycji, walk-forward 24/3, PBO, reżimy, koszty ×2) bez zmian.

### R2A — carry powyżej stopy wolnej od ryzyka
- Uzasadnienie: carry ma sens tylko wtedy, gdy daje więcej niż bony skarbowe przy tym samym kapitale. H4 tego
  nie sprawdzał i w OOS zarobił mniej niż bony.
- Long spot i short perpetual na BTC i ETH (konstrukcja, wielkość i koszty jak w H4), gdy średni funding z 3 dni
  w ujęciu rocznym przewyższa rentowność 3-miesięcznych bonów USA (FRED DTB3, opóźnienie 1 dnia) o więcej niż M.
  Wyjście, gdy nadwyżka spadnie poniżej M/2. M ∈ {2,5%; 5%; 10%}. **3 warianty.**
- Ocena na zwrocie ponad stopę wolną od ryzyka: od dziennego zwrotu odejmuję rentowność bonów naliczoną na
  kapitale zaangażowanym w nogę spot (wolny kapitał leży w bonach). Wszystkie kryteria akceptacji, łącznie
  z walk-forward i PBO, liczę na tej nadwyżce. Założenie: noga spot służy jako zabezpieczenie shorta perpetual.

### R2B — funding przekrojowo z niskim obrotem
- Uzasadnienie: H3a otrzymał funding równy 134% kapitału, ale koszty obrotu (93× rocznie) zjadły wynik.
- Ranking średniego fundingu z W dni, long dolny kwintyl, short górny kwintyl, neutralność dolarowa, rebalans
  co R dni (zamiast codziennie), wyjścia wymuszone przez uniwersum natychmiast. W ∈ {7, 14}, R ∈ {7, 14}.
  **4 warianty.**

### R2C — premia za ryzyko zmienności z rynku opcji
- Uzasadnienie: gdy zmienność implikowana jest wysoka względem zrealizowanej, rynek płaci za przejęcie ryzyka,
  co w literaturze dla akcji zapowiada wyższe zwroty (Bollerslev, Tauchen, Zhou 2009). Dla kryptowalut nie testowałem.
- VRP = DVOL z Deribit (30-dniowa zmienność implikowana, zamknięcie dnia, opóźnienie 1 dnia jak dla danych spoza
  giełdy wykonania) minus zmienność zrealizowana z 30 dni z dziennych zwrotów perpetual, oba w ujęciu rocznym.
  Sygnał: z-score VRP z 90 dni. Long, gdy z > Z; w trybie long/short także short, gdy z < −Z; w pozostałych
  dniach brak pozycji. Rozmiar jak w H1, rebalans dzienny z pasmem 2%. Z ∈ {0; 1}, tryb ∈ {tylko long,
  long/short}. **4 warianty.** Rynki: BTC i ETH.
- DVOL istnieje od 2021-03-24, więc okna walk-forward liczę od 2021-07-01: pierwszy test od 2023-07-01, OOS
  około 23 miesięcy. Benchmarki porównuję w tym samym oknie.

Razem 11 prób (rodziny R2A, R2B, R2C).

## Runda 3 (prerejestracja 2026-11-25, przed jakimkolwiek testem tej rundy)

Właściciel 2026-11-25 cofnął decyzję o zamknięciu i polecił szukać dalej: scalping, day trading, swing, SMC/ICT
i ich kombinacje. „Do skutku” nie zmienia progów: każda runda jest prerejestrowana, wszystkie próby trafiają
do rejestru, a holdout (od 2025-06-01) otwieram jeden raz, tylko dla kandydata, który przejdzie wszystkie kryteria.

### Wspólne zasady rundy 3
- Rynki: BTCUSDT i ETHUSDT perpetual. Koszty: prowizja taker 0,05% i poślizg 2 pb na stronę, funding rzeczywisty.
- Świece: 15m z archiwum, 1h z archiwum, 4h agregowane z 1h (granice 00, 04, …, 20 UTC), dzień UTC.
- Wykonanie: decyzja na zamknięciu świecy, wejście na otwarciu następnej. Stop działa w trakcie świecy (po cenie
  stopu albo po gorszym otwarciu przy luce). Cel i wyjście czasowe sprawdzam na zamknięciu świecy, wyjście
  następuje na otwarciu kolejnej. Jedna transakcja naraz na kontrakt; sygnały w trakcie transakcji są ignorowane,
  chyba że wariant odwraca pozycję (R3D).
- Rozmiar: ryzyko 0,5% kapitału do stopu, najwyżej 1× na kontrakt (razem najwyżej 2×). Strategie bez naturalnego
  stopu mają stop ochronny 3× ATR(14): z interwału 1h dla strategii na 15m, z własnego interwału dla 1h i 4h.
- ATR(14): średni true range 14 ostatnich świec, łącznie z bieżącą. Cel „2R” = cena decyzji ± 2 × (cena decyzji − stop).
- Sesje w UTC: Azja 00:00–06:00, killzone Londynu 07:00–10:00, killzone Nowego Jorku 12:00–15:00. Otwarcie giełdy
  w Nowym Jorku: 09:30 czasu nowojorskiego (z uwzględnieniem zmiany czasu).
- Ocena jak w rundach 1–2: walk-forward 24/3 na dziennych zwrotach, PBO (CSCV, 16 bloków), koszty ×2, reżimy,
  benchmarki. Kryterium stabilności doprecyzowuję: Sharpe OOS ≥ 0 w hossie, bessie i konsolidacji.
- Korekta na wielokrotne testowanie (DSR): N = wszystkie próby w rejestrze z wszystkich rund (bez benchmarków).
  Wariancję Sharpe liczę na próbach rundy 3, czyli w bieżącej przestrzeni poszukiwań. W rundzie 2 liczyłem ją na
  całym rejestrze, ale kilka wariantów carry o dziennym Sharpe około 0,3 zawyża ją tak, że oczekiwany najlepszy
  Sharpe przypadkowej strategii wynosi 4,7 rocznie, czego nie spełni żadna strategia kierunkowa. To przeczy
  założeniu DSR o wspólnym rozkładzie prób. Dla przejrzystości podaję też DSR z wariancją całego rejestru.
  Zmiana nie zmienia żadnego werdyktu rund 1–2: wszystkie odrzucone hipotezy odpadały także na innych kryteriach.

### R3A — sweep maksimum lub minimum poprzedniego dnia (PDH/PDL), 15m
- Short: high świecy > PDH, a ta świeca albo jedna z M−1 kolejnych zamyka się poniżej PDH. Stop: najwyższe high od
  pierwszego przebicia. Long lustrzanie przy PDL. Najwyżej jedna transakcja na stronę dziennie.
- Cel: 2R albo środek zakresu poprzedniego dnia (sygnał pomijam, gdy cel leży po złej stronie ceny). Wyjście
  najpóźniej na zamknięciu dnia UTC.
- Filtr czasu: cały dzień albo tylko gdy świeca powrotu zamyka się w killzone Londynu lub Nowego Jorku.
- M ∈ {1, 4}, cel ∈ {2R, środek dnia poprzedniego}, filtr ∈ {cały dzień, killzones}. **8 wariantów.**

### R3B — sweep zakresu azjatyckiego w killzone Londynu (Judas swing), 15m
- Zakres azjatycki: high i low świec 00:00–05:45 UTC. Między 07:00 a 10:00 UTC przebicie high zakresu i zamknięcie
  z powrotem poniżej w ciągu M świec → short; lustrzanie przy low → long. Stop za ekstremum sweepu.
- Cel: przeciwna krawędź zakresu albo 2R. Wyjście najpóźniej o 16:00 UTC. Jedna transakcja dziennie na kontrakt.
- M ∈ {1, 2}, cel ∈ {przeciwna krawędź, 2R}. **4 warianty.**

### R3C — fair value gap z retestem
- Byczy FVG na świecy t: low[t] > high[t−2], a korpus świecy t−1 przekracza 1× ATR(14) (przemieszczenie). Luka
  jest ważna przez 24 świece. Pierwsza świeca, której low wchodzi w lukę (low ≤ low[t]), a zamknięcie zostaje
  powyżej high[t−2] → long. Stop: niższe z high[t−2] i low świecy retestu. Cel 2R, wyjście czasowe po 24 świecach.
  Niedźwiedzi FVG lustrzanie.
- Filtr: brak albo zgodność z trendem dziennym (long tylko, gdy zamknięcie poprzedniego dnia > SMA(50) dziennej,
  short tylko, gdy < SMA(50)).
- Interwał ∈ {15m, 1h}, filtr ∈ {brak, trend dzienny}. **4 warianty.**

### R3D — struktura rynku: BOS i CHoCH (swing)
- Swing high na świecy i: high[i] jest maksimum świec i−k..i+k; znany dopiero na zamknięciu świecy i+k. Swing low
  lustrzanie.
- Zamknięcie powyżej ostatniego potwierdzonego swing high → long; poniżej ostatniego swing low → short. Przeciwny
  sygnał odwraca pozycję. Stop: ostatni potwierdzony swing po przeciwnej stronie.
- k ∈ {3, 5}, interwał ∈ {1h, 4h}. **4 warianty.**

### R3E — wybicie zakresu otwarcia (ORB), 15m
- Zakres otwarcia: high i low pierwszych N minut sesji. Pierwsze zamknięcie powyżej zakresu → long, poniżej →
  short, jedna transakcja na sesję. Stop: przeciwna krawędź zakresu. Wyjście: koniec dnia UTC (sesja UTC) albo
  16:00 czasu nowojorskiego (sesja NY).
- Sesja ∈ {dzień UTC od 00:00, giełda NY od 09:30}, N ∈ {15, 30, 60}. **6 wariantów.**

### R3F — momentum śróddzienne, 15m
- O godzinie H UTC: znak zwrotu od otwarcia dnia UTC do tej chwili → pozycja w tym kierunku do końca dnia UTC.
  Stop ochronny jak we wspólnych zasadach. H ∈ {12, 16, 20}. **3 warianty.**

### R3G — powrót do VWAP, 15m
- VWAP liczony od 00:00 UTC z ceny typowej (high+low+close)/3. Odchylenie d = close/VWAP − 1, z = d / odchylenie
  standardowe d z poprzednich 30 dni. Między 02:00 a 22:00 UTC: z > K → short, z < −K → long. Wyjście, gdy
  zamknięcie przetnie VWAP, najpóźniej na koniec dnia UTC. Stop ochronny jak we wspólnych zasadach.
- K ∈ {2, 3}. **2 warianty.**

### R3H — korekta w trendzie (swing), 4h
- Trend: zamknięcie poprzedniego dnia > SMA(S) dziennej → tylko long; < SMA(S) → tylko short. Long, gdy RSI(2)
  na 4h < T; short, gdy RSI(2) > 100 − T. Wyjście, gdy RSI(2) > 70 (short: < 30) albo po 30 świecach 4h.
  Stop ochronny jak we wspólnych zasadach.
- T ∈ {5, 10}, S ∈ {50, 200}. **4 warianty.**

Razem 35 prób (rodziny R3A–R3H). Scalping prerejestruję osobno, gdy będzie gotowa symulacja wypełnień zleceń
limit (scalping na zleceniach rynkowych przy koszcie ok. 0,14% za pełną transakcję nie ma sensu ekonomicznego).

### Doprecyzowania definicji rundy 3 (2026-11-25, przed uruchomieniem testów)
Ustalone przy pisaniu kodu, przed jakimkolwiek wynikiem. Nie zmieniają siatki parametrów ani liczby prób.
- Sesja NY (R3E): tylko dni robocze (pn–pt), 09:30–16:00 czasu nowojorskiego z uwzględnieniem zmiany czasu.
  Święta giełdowe w USA nie są wyłączone (brak kalendarza świąt). Brak wejścia na ostatniej świecy sesji.
- Limity transakcji w R3A (jedna na stronę dziennie) i R3B (jedna dziennie) liczę na faktycznie otwartych
  transakcjach. Sygnał pominięty, bo trwa inna transakcja albo cel leży po złej stronie ceny, nie zużywa limitu.
  Gdy na jednej świecy sweep występuje po obu stronach, sygnał pomijam jako niejednoznaczny.
- R3D: BOS/CHoCH to pierwsze zamknięcie za potwierdzonym swingiem, który nie został jeszcze przebity. Każdy
  poziom daje sygnał najwyżej raz; ponowne zamknięcie za tym samym poziomem po wyjściu ze stopu nie jest nowym BOS.
- RSI(2) liczony metodą Wildera. Trend dzienny (R3C, R3H) z dziennych świec archiwum.
- Decyzje z 1h i 4h umieszczam na ostatniej świecy 15m danej świecy 1h/4h; stop ustalony na jej zamknięciu
  obowiązuje na wszystkich świecach 15m następnej świecy 1h/4h. Po stopie strategia jest płaska do następnego
  sygnału. Każda decyzja jest wykonywana (bez progu rebalansowania).
- Przed uruchomieniem zrobiłem test techniczny (bez zapisu do rejestru) na danych z 2021 r., żeby sprawdzić,
  czy każda decyzja strategii trafia do silnika. Wykazał błąd: silnik blokował nowe wejście tuż po stopie, gdy
  miało tę samą wielkość co zatrzymana pozycja. Dodałem do silnika opcję `reenter_after_stop` (domyślnie wyłączoną,
  więc rundy 1–2 się nie zmieniają) i używam jej w rundzie 3. Po teście nie zmieniłem żadnej definicji ani
  parametru. Wyniki tego testu (2021, bez kosztów ×2 i bez walk-forward) nie są wynikami rundy.

### R3X — połączenie rodzin rundy 3 (dopisane 2026-11-25 w trakcie obliczeń rundy 3, przed obejrzeniem jakiegokolwiek wyniku)
- Portfel: średnia z równymi wagami dziennych zwrotów OOS ośmiu rodzin R3A–R3H, każda z wariantem wybranym przez
  jej własny walk-forward. Bez dodatkowych parametrów i bez wyboru rodzin po wynikach. **1 próba.**
- Kryteria jak dla rodzin, z wyjątkiem PBO, którego nie da się policzyć dla jednej strategii: podaję PBO składników.

## Runda 4 — scalping na zleceniach limit (prerejestracja 2026-11-25, przed jakimkolwiek testem tej rundy)

Scalping na zleceniach rynkowych kosztuje ok. 0,14% za pełną transakcję, więc testuję go tylko z wejściem
zleceniem limit (prowizja maker 0,02%). Dane: świece 5m (sygnały) i 1m (symulacja wypełnień) z archiwum Binance,
BTCUSDT i ETHUSDT perpetual, 2020-01 do 2025-05. Holdout bez zmian.

### Symulacja wypełnień (konserwatywna)
- Zlecenie limit wystawiam na zamknięciu świecy 5m z sygnałem; jest aktywne przez podany czas na świecach 1m.
- Kupno limit wypełnia się tylko wtedy, gdy low świecy 1m jest **niżej** niż cena zlecenia (cena przeszła przez
  poziom, samo dotknięcie nie wystarcza); sprzedaż lustrzanie. Wypełnienie po cenie zlecenia, prowizja maker
  0,02%, bez poślizgu. Zlecenia, które w chwili wystawienia byłyby od razu wykonalne, nie są wystawiane.
- Take profit: zlecenie limit (maker, ta sama reguła przejścia ceny), aktywne od świecy 1m po wejściu.
- Stop loss: stop rynkowy, uruchomiony, gdy low ≤ stop (long); wypełnienie po stopie albo po gorszym otwarciu
  przy luce, plus poślizg 2 pb i prowizja taker 0,05%. Wyjście czasowe: na otwarciu następnej świecy 1m, taker
  0,05% + 2 pb.
- Gdy w jednej świecy 1m mieszczą się i take profit, i stop, zakładam stop. W świecy wejścia stop może zadziałać,
  take profit nie.
- Rozmiar: ryzyko 0,5% kapitału do stopu, najwyżej 1× na kontrakt. Jedna pozycja albo jeden zestaw zleceń na
  kontrakt naraz. Funding rzeczywisty za pozycje trzymane w chwili rozliczenia.
- Koszty ×2: maker 0,04%, taker 0,10%, poślizg 4 pb.

### S1 — powrót do VWAP z wejściem limit (5m)
- VWAP od 00:00 UTC z ceny typowej świec 5m. d = close/VWAP − 1; σ = odchylenie standardowe d z poprzednich
  30 dni (świece 5m).
- Na każdym zamknięciu 5m między 02:00 a 22:00 UTC, bez pozycji: kupno limit po VWAP·(1 − K·σ) i sprzedaż limit
  po VWAP·(1 + K·σ), ważne 5 minut. Po wypełnieniu jednej strony druga jest anulowana.
- Take profit: VWAP z chwili wystawienia. Stop: w tej samej odległości od wejścia co take profit, po przeciwnej
  stronie (1:1). Wyjście czasowe po 60 minutach.
- Filtr trendu: brak albo tylko w kierunku trendu 1h (long, gdy ostatnie zamknięte 1h > EMA(50) z 1h; short,
  gdy poniżej).
- K ∈ {2, 3}, filtr ∈ {brak, trend 1h}. **4 warianty.**

### S2 — wejście limit za krawędzią zakresu azjatyckiego w killzone Londynu (Judas swing)
- Zakres azjatycki: high i low świec 00:00–06:00 UTC. A = ATR(14) z świec 1h, znany o 07:00 UTC.
- O 07:00 UTC: sprzedaż limit po high zakresu + x·A i kupno limit po low zakresu − x·A, ważne do 10:00 UTC.
  Najwyżej jedna transakcja dziennie na kontrakt; po wypełnieniu jednej strony druga jest anulowana.
- Take profit: środek zakresu azjatyckiego. Stop: 1·A za ceną wejścia. Wyjście najpóźniej o 16:00 UTC.
- x ∈ {0, 0,5}. **2 warianty.**

### Ocena rundy 4
- Jak w rundzie 3 (walk-forward 24/3, PBO, koszty ×2, reżimy z Sharpe ≥ 0, benchmarki, DD ≤ 25%, Sharpe OOS ≥ 1).
- DSR: N = wszystkie próby w rejestrze; wariancja Sharpe z prób rund 3 i 4 (przestrzeń strategii śróddziennych).
- Kandydat musi dodatkowo przejść paper trading na żywym rynku, bo symulacja na świecach 1m nie oddaje kolejki
  zleceń ani pełnego ryzyka niekorzystnej selekcji wypełnień.

## Runda 5 — przepływ zleceń, likwidacje i otwarcie sesji w Nowym Jorku (prerejestracja 2026-11-25, przed testem)

Właściciel polecił szukać dalej. Rundy 1–4 (164 próby) nie dały kandydata. Runda 5 wykorzystuje informacje, których
dotąd nie testowałem: wolumen kupującego agresora ze świec Binance (`taker_buy_volume`) i open interest co 5 minut
(dostępny 5 minut po znaczniku czasu, BTC od 09.2020, ETH od 12.2021). Dwie rodziny (R5C, R5D) wynikają z diagnostyki
rundy 3 bez kosztów na danych badawczych, więc oznaczam je jako **hipotezy inspirowane danymi**. Holdout tych
obserwacji nie widział i rozstrzyga o każdym kandydacie.

### Wspólne zasady rundy 5
- Rynki BTCUSDT i ETHUSDT perpetual, dane badawcze 2020-01 do 2025-05. Koszty: taker 0,05% + poślizg 2 pb na stronę,
  maker 0,02% (wypełnienia limit według reguł rundy 4), funding rzeczywisty. Ryzyko 0,5% kapitału do stopu, najwyżej
  1× na kontrakt. Decyzja na zamknięciu świecy, wejście rynkowe na otwarciu następnej (jak w rundzie 3).
- Przepływ agresora świecy: I = (2·taker_buy_volume − volume) / volume ∈ [−1, 1]; dla kilku świec sumy w liczniku
  i mianowniku.
- Stop ochronny 3× ATR(14) ze świec 1h, znany na zamknięciu świecy decyzji (jak w rundzie 3).
- Ocena jak w rundzie 3: walk-forward 24/3, PBO, koszty ×2, reżimy (Sharpe ≥ 0 w hossie, bessie i konsolidacji),
  obsunięcie ≤ 25%, Sharpe OOS ≥ 1, lepszy niż benchmarki w tym samym oknie.
- **Zmiana metody DSR (od tej rundy):** SR0 = √(1/T)·[(1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))], gdzie T to liczba dni,
  na których szacuję Sharpe prób (cały okres badawczy), a N to wszystkie próby w rejestrze poza benchmarkami.
  Uzasadnienie: w rundach 3–4 wariancja Sharpe między próbami (zawyżona przez warianty z Sharpe −10, zdominowane przez
  koszty) dawała oczekiwany najlepszy wynik przypadkowej strategii 6 rocznie, czego nie da się osiągnąć. DSR modeluje
  szczęście strategii bez przewagi, a jego wariancja to wariancja estymatora Sharpe, ok. 1/T (Lo 2002). Próg zostaje
  0,95; dla N ≈ 174 oznacza to Sharpe OOS ok. 2 rocznie. Podaję też DSR z wariancją między próbami. Zmiana nie wpływa
  na werdykty rund 1–4: żadna rodzina nie spełniła tam progu Sharpe OOS ≥ 1.

### R5A — kontynuacja przepływu agresora, świece 1h
- F_L = przepływ agresora z ostatnich L świec 1h; z = (F_L − średnia) / odchylenie standardowe F_L z poprzednich
  30 dni (bez bieżącej świecy).
- Bez pozycji: z > 2 → long, z < −2 → short. Wyjście po 4 świecach 1h albo na stopie ochronnym.
- L ∈ {1, 4}. **2 warianty.** Uzasadnienie: poinformowani uczestnicy częściej używają zleceń rynkowych, więc
  nierównowaga agresywnych zleceń może zapowiadać krótkotrwałą kontynuację.

### R5B — odbicie po wymuszonych likwidacjach, świece 15m + OI
- Zwrot świecy r = close/open − 1; σ = odchylenie standardowe zwrotów 15m z poprzednich 30 dni. ΔOI = zmiana OI między
  ostatnimi odczytami dostępnymi na zamknięciu tej i poprzedniej świecy.
- Long (likwidacja longów): r < −k·σ, ΔOI < −1% i I < −0,2. Short (likwidacja shortów): r > k·σ, ΔOI < −1% i I > 0,2.
- Wyjście po 4 godzinach albo na stopie ochronnym. k ∈ {3, 4}. **2 warianty.** Uzasadnienie: wymuszone zamknięcia
  pozycji nie niosą informacji, więc ich wpływ na cenę powinien częściowo się cofnąć.

### R5C — sweep z absorpcją agresora (ICT + przepływ zleceń), 15m, inspirowana danymi
- Sweep jak w R3A z M = 4, bez filtra killzones, cel: środek zakresu poprzedniego dnia, najwyżej jedna transakcja na
  stronę dziennie, wyjście najpóźniej na koniec dnia UTC.
- Dodatkowy warunek: przepływ agresora na świecach sweepu (od pierwszego przebicia do świecy powrotu) po stronie
  przebicia. Short po sweepie PDH tylko, gdy I > θ (agresywni kupujący przebili poziom, ale cena wróciła pod niego);
  long po sweepie PDL tylko, gdy I < −θ.
- θ ∈ {0, 0,1}. **2 warianty.** Inspiracja: R3A (M = 4, bez killzones) miała bez kosztów Sharpe ok. 1,0.

### R5D — wybicie zakresu otwarcia sesji NY z tańszym wykonaniem i filtrem zmienności, inspirowana danymi
- Sesja i zakres jak w R3E (dni robocze, od 09:30 czasu nowojorskiego, pierwsze N minut), jedna transakcja na sesję,
  stop na przeciwnej krawędzi zakresu, wyjście o 16:00 czasu nowojorskiego.
- Filtr: sesję handluję tylko wtedy, gdy ATR(14) ze świec 1h podzielony przez cenę, znany o 09:30, jest nie niższy niż
  mediana z poprzednich 60 sesji (większy oczekiwany ruch przy stałym koszcie w punktach bazowych).
- Wykonanie: rynkowe (jak R3E) albo limit: po pierwszym zamknięciu świecy 15m za zakresem zlecenie limit na krawędzi
  zakresu (kupno na górnej, sprzedaż na dolnej), ważne do 12:00 czasu nowojorskiego, symulowane na świecach 1m
  według reguł rundy 4; stop i wyjście o 16:00 po cenie rynkowej.
- N ∈ {15, 30}, wykonanie ∈ {rynkowe, limit}. **4 warianty.** Inspiracja: ORB sesji NY w R3E miał bez kosztów
  Sharpe 1,5–1,9, a po kosztach 0,0–0,3.

Razem 10 prób (N w programie wzrośnie do ok. 174). Jeśli runda 5 nie da kandydata, kończę reguły na świecach z
archiwum Binance i rekomenduję nowe źródło danych (płatna księga zleceń) albo inny rynek.

### Doprecyzowania rundy 5 przed uruchomieniem (2026-11-25, przed jakimkolwiek wynikiem)
- Open interest: rekordy z zerowym OI w archiwum Binance (463 dla BTC, 198 dla ETH, m.in. 7–8.03.2022 dla obu
  kontraktów) to puste odczyty, nie stan rynku. Pomijam je, jak pominąłby je system działający na żywo, i używam
  ostatniego niezerowego odczytu dostępnego na zamknięciu świecy.
- T w nowej metodzie DSR = 1978 dni (01.01.2020–31.05.2025): na tylu dniach liczony jest Sharpe każdej próby w rejestrze.
- PBO: podział CSCV, w którym żaden wariant nie ma zwrotów w części in-sample, pomijam, bo nie ma w nim zwycięzcy do
  oceny (R5B handluje rzadko). W rundach 1–4 taki podział nie wystąpił (obliczenie by się przerwało), więc ich wyniki
  się nie zmieniają.
- R5A liczy sygnał na świecach 1h, a silnik wykonuje decyzje na świecach 15m (jak R3D na 1h): wejście na otwarciu
  następnej godziny, stop sprawdzany na świecach 15m.
- R5D z limitem: zlecenie aktywne od pierwszej świecy 1m po zamknięciu świecy 15m z sygnałem do świecy 11:59 czasu
  nowojorskiego włącznie; wyjście czasowe na otwarciu świecy 16:00.
- Przed rundą 5 rejestr ma 164 próby (bez benchmarków), po niej 174.

### Erratum (2026-11-25, po rundzie 5)
- Uzasadnienie zmiany metody DSR było nieprecyzyjne: progu Sharpe OOS ≥ 1 nie spełniła żadna rodzina rund 3–4, ale
  w rundach 1–2 spełniły go H4 (3,69) i R2A (3,04). Werdykty się nie zmieniają, bo obie odpadają na innych
  kryteriach niezależnie od metody DSR: H4 na PBO 0,96, obie na Sharpe w bessie (−3,89 i −3,05).

## Runda 6 — baza kalendarzowa kontraktów kwartalnych wobec fundingu, neutralnie rynkowo (prerejestracja 2026-11-26, przed jakimkolwiek testem tej rundy)

Właściciel wybrał kierunek rundy 6 na karcie decyzji 26.11.2026. Kontrakt kwartalny wycenia z góry koszt dźwigni do dnia dostawy
(bazę), a perpetual płaci stopę zmienną (funding). Jeśli baza systematycznie różni się od późniejszego fundingu, para
long perpetual / short kwartalny (albo odwrotnie) zarabia bez ekspozycji na kierunek rynku. W rundach 1–2 jedyny
stabilny zwrot po kosztach dało carry (H4, R2A), ale oba odpadły w bessie; bazy kwartalnej nie testowałem. Przed tym
zapisem sprawdziłem tylko kompletność danych, daty notowania kontraktów i spread kontraktów kwartalnych (do modelu
kosztów). Statystyk bazy nie oglądałem. Poziom fundingu BTC i ETH znam z rund 1–2. Kod rundy (commit d447658)
powstał przed tym zapisem i był uruchamiany tylko na danych syntetycznych w testach.

### Wspólne zasady rundy 6
- Rynek prób: Binance USDⓈ-M, BTCUSDT i ETHUSDT perpetual oraz ich kontrakty kwartalne (od BTCUSDT_210326 i
  ETHUSDT_210326), świece 1h z archiwum, dane badawcze do 31.05.2025. Dostawa jest o 08:00 UTC w dniu z symbolu.
  Rekordy archiwum po dostawie (np. BTCUSDT_230929 do 14.11.2023) nie są transakcjami, więc je odcinam.
- Decyzja raz dziennie na zamknięciu świecy 23:00 UTC (t = 00:00 UTC), wykonanie obu nóg na otwarciu następnej świecy.
- Kontrakt frontowy w t: spośród kontraktów notowanych co najmniej 24 h przed t (od pierwszej świecy z wolumenem), ze
  świecą w t i z co najmniej 7 dniami do dostawy, ten z najbliższą dostawą. Trzymany kontrakt roluję na pierwszej
  decyzji, w której przestaje spełniać warunek (6 dni i 8 godzin przed dostawą). Do 08.2023 Binance wystawiał następny
  kontrakt 2–10 dni przed dostawą bieżącego. Gdy żaden kontrakt nie spełnia warunku, moneta jest bez pozycji: według
  harmonogramu 26 dni na monetę w latach 2021–2023, z tego 18 w okresie OOS.
- Baza roczna b = (F/P − 1) · 365/D, gdzie F i P to zamknięcia świecy decyzji, a D to dni od t do dostawy.
- Funding f = suma stawek perpetuala rozliczonych w ciągu 30 dni przed t i znanych w t (rozliczenie + 5 min ≤ t),
  pomnożona przez 365/30. Suma, a nie średnia, działa tak samo przy rozliczeniu co 8 h (Binance) i co godzinę
  (Deribit).
- Stan na monetę: +1 = short baza (long perpetual, short kwartalny), −1 = long baza, 0 = bez pozycji. Każda noga ma
  0,5× kapitału: przy obu monetach łącznie 1× long i 1× short, czyli dźwignia 2:1, jak limit dla klienta detalicznego
  w UE. Wagi ustawiam tylko przy wejściu, wyjściu, zmianie kierunku i rollu. Między nimi silnik trzyma liczbę
  kontraktów, więc obie nogi dryfują z ceną, a zabezpieczenie zostaje moneta za monetę.
- Koszty: taker 0,05% od każdej transakcji, poślizg 2 pb na perpetualu i 3 pb na kontrakcie kwartalnym, funding
  rzeczywisty na nodze perpetual. Roll to zamknięcie starego i otwarcie nowego kontraktu po pełnym koszcie.
  Uzasadnienie 3 pb: w próbie 4 dni z lat 2023–2024 (bookTicker Binance) mediana połowy spreadu kontraktów
  kwartalnych wynosiła 0,02–0,67 pb, a o pełnych godzinach najwyżej 1,35 pb. Szczyt księgi miał jednak tylko
  500–1500 USD, więc większe zlecenie zejdzie głębiej w księgę.
- Każda decyzja musi mieć świecę wykonania na obu nogach. W danych nie ma luk (sprawdzone), a runner przerywa, gdyby
  jedna noga nie mogła zostać wykonana.
- Miara: zwrot ponad bony 3M (FRED DTB3, opóźnienie 1 dnia) od kapitału związanego jako depozyt. Depozyt to 50%
  nominału brutto, najwyżej cały kapitał; przy obu monetach w pozycji jest to cały kapitał. Reszta leży w bonach, jak
  w R2A. Wszystkie kryteria liczę na tej mierze. Sharpe bez odejmowania bonów podaję tylko informacyjnie.
- Ocena jak w rundzie 5:
  - walk-forward 24/3 z pierwszym oknem testowym 01.2022, więc OOS to 2022-01..2025-05; pierwszy wybór w R6B
    ma ok. 11 miesięcy danych;
  - PBO, koszty ×2, reżimy (Sharpe ≥ 0 w hossie, bessie i konsolidacji), obsunięcie ≤ 25%;
  - Sharpe OOS ≥ 1 i wyższy niż benchmarki w tym samym oknie;
  - DSR ≥ 0,95 z wariancją zerową 1/T (T = 1978 dni) i N = wszystkie próby programu (177). Wymaga to Sharpe OOS
    ok. 2,1 rocznie.
- R6A ma jeden wariant, więc nie ma w niej wyboru: PBO nie ma zastosowania i ten warunek uznaję za spełniony. Wpływ
  wielu prób ujmuje DSR liczony dla całego programu.
- Warunek dodatkowy kandydata: dodatni łączny zwrot ponad bony w OOS przy kosztach bazowych na Deribit.
  - Te same reguły: BTC i ETH, perpetual i kontrakty kwartalne (dostawa 08:00 UTC w ostatni piątek marca, czerwca,
    września i grudnia), świece 1h, funding godzinowy.
  - W każdym oknie walk-forward używam wariantu wybranego na Binance, bez strojenia.
  - Kontrakty Deribit są odwrotne (nominał w USD, rozliczenie w monecie); P&L traktuję liniowo w USD, co jest
    przybliżeniem.
  - Dane Deribit (sprawdzone pod kątem kompletności): świece 1h bez brakujących godzin, znaczniki czasu zgodne z
    Binance, funding co godzinę od 11.2020, 19 kontraktów kwartalnych na monetę. W 0–15% godzin kontraktu kwartalnego
    nie było transakcji, głównie przy dalekich terminach; cena takiej świecy to ostatnia transakcja.
  - Ten przebieg jest potwierdzeniem, nie nową próbą: zapisuję go w rejestrze jako zdarzenie i nie wliczam do N.

### R6A — premia terminowa bezwarunkowo
- Zawsze short baza: long perpetual, short kontrakt frontowy. **1 wariant.**
- Uzasadnienie: jeśli kontrakty kwartalne są systematycznie droższe niż późniejszy funding (popyt na ekspozycję
  bez zmiennego fundingu, ograniczony kapitał arbitrażystów), sprzedaż bazy zarabia tę premię.

### R6B — spread bazy i fundingu
- s = b − f. Bez pozycji: s > θ → short baza, s < −θ → long baza.
- Wyjście, gdy s osiąga przeciwny znak (s ≤ 0 przy short bazie, s ≥ 0 przy long bazie), albo przy rollu. Po wyjściu
  reguła wejścia działa od razu na tej samej decyzji, także na nowym kontrakcie frontowym.
- θ ∈ {2%, 5%} rocznie. **2 warianty.**
- Uzasadnienie: baza wycenia oczekiwany funding. Gdy odbiega od niedawnego fundingu bardziej niż koszty, różnica
  powinna się zamykać przez zbieżność bazy albo przez funding.

Razem 3 próby, więc N w programie wzrośnie ze 174 do 177. Jeśli runda 6 nie da kandydata, kończę badania bazy
kalendarzowej na tych danych bez strojenia progów i okien. Właściciel polecił szukać dalej, także inspiracji w
otwartych repozytoriach na GitHubie, więc przejdę do kolejnej rundy z własną prerejestracją i z tą samą korektą na
wszystkie próby programu.

## Runda 7 — carry na wielu monetach, arbitraż statystyczny i short nowych tokenów (prerejestracja 2026-11-26, przed jakimkolwiek testem tej rundy)

Runda 6 nie dała kandydata, a program liczy 177 prób. Właściciel polecił szukać dalej, także inspiracji w otwartych
repozytoriach na GitHubie. Przejrzałem nazwy i opisy najpopularniejszych repozytoriów ze strategiami na kryptowaluty,
bez ich wyników i bez kodu. Dominują trzy typy:
- arbitraż fundingu w pozycji neutralnej rynkowo, np. aoki-h-jp/funding-rate-arbitrage, IrakliXYZ/ARBOT i
  50shadesofgwei/funding-rate-arbitrage;
- arbitraż statystyczny na resztach modelu czynnikowego, np. repozytoria oparte na pracy Avellanedy i Lee;
- strategie freqtrade na wskaźnikach technicznych, np. freqtrade/freqtrade-strategies i NostalgiaForInfinity.

Reguły w stylu freqtrade odpowiadają rodzinom testowanym w rundach 1, 3 i 4. NostalgiaForInfinity dokupuje przy
spadkach, czego zasady programu zabraniają. Dlatego testuję dwa pierwsze typy i jedną hipotezę zdarzeniową.

Przed tym zapisem sprawdziłem tylko liczbę nowych kontraktów i ich obroty w pierwszych dniach (do filtra płynności)
oraz dostępność par spot w archiwum. Kompletność pobranych danych sprawdzę przed uruchomieniem, bez oglądania zwrotów.
Zwrotów altcoinów, ich fundingu ani wyników nowych kontraktów nie oglądałem. Funding BTC i ETH znam z rund 1–6, a
wyniki H2b, H3a, R2A i R2B z rund 1–2. R7B nie potrzebuje nowych danych, więc uruchomię ją pierwszą; R7A i R7C po
pobraniu dziennych świec spot i fundingu nowych kontraktów.

### Wspólne zasady rundy 7
- Dane badawcze do 31.05.2025, holdout zablokowany. Świece dzienne z archiwum Binance (perpetual USDⓈ-M i spot).
  Decyzja zapada na zamknięciu dnia UTC, a wykonanie na otwarciu następnego dnia.
- Koszty: prowizja taker 0,05% za stronę. Poślizg na perpetualu wynosi 2 pb dla BTC i ETH oraz 10 pb dla pozostałych.
  Noga spot ma dodatkowe 5 pb za wyższą prowizję spot (0,1%): 7 pb dla BTC i ETH, 15 pb dla pozostałych. Funding
  jest rzeczywisty. Test warunków skrajnych liczy koszty ×2.
- Funding jest znany w chwili t, gdy rozliczenie + 5 min ≤ t, jak w rundzie 6.
- Brak świecy wymusza wyjście (silnik, poślizg 2%). Kontrakty wycofane zostają w danych do ostatniej transakcji.
- Miara: zwrot ponad bony 3M (FRED DTB3, opóźnienie 1 dnia) od kapitału związanego. W R7A jest to kapitał w nodze
  spot, jak w R2A. W R7B i R7C jest to depozyt równy 50% nominału brutto, najwyżej cały kapitał, jak w R6.
- Ocena jak w rundach 5–6:
  - walk-forward 24/3 od 01.2020, więc OOS to 01.2022–05.2025;
  - PBO (CSCV, 16 bloków), koszty ×2, obsunięcie ≤ 25%;
  - Sharpe ≥ 0 w hossie, bessie i konsolidacji; reżim bez żadnej pozycji (zerowa zmienność zwrotu) liczę jako
    Sharpe 0, czyli warunek spełniony;
  - Sharpe OOS ≥ 1 i wyższy niż benchmarki w tym samym oknie;
  - DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 187), co wymaga Sharpe OOS
    ok. 2,1 rocznie.
- Giełda: dane Binance są najlepszym publicznym przybliżeniem, ale Binance nie obsługuje już większości klientów z
  Polski. Kandydat musiałby przejść paper trading na giełdzie dostępnej z Polski, gdzie funding i obroty mogą się
  różnić.

### R7A — carry spot–perpetual na wielu monetach
- Uzasadnienie: najczęstszy typ otwartych strategii to zbieranie fundingu w parze long spot / short perpetual. R2A
  dało nadwyżkę nad bonami tylko na BTC i ETH i tylko epizodycznie. H3a otrzymał funding równy 134% kapitału, ale
  bez zabezpieczenia ceny. R7A łączy oba wnioski, więc jest hipotezą inspirowaną danymi.
- Rynek: monety z universe point-in-time top 50, które mają parę spot USDT na Binance.
  - Para spot ma ten sam symbol albo symbol bez przedrostka wielkości kontraktu (1000PEPEUSDT i PEPEUSDT,
    mnożnik 1000).
  - Para jest dostępna w dniu t, gdy obie świece istnieją, spot ma co najmniej 30 dni notowań, a mediana
    P_perp / (mnożnik · P_spot) z ostatnich 7 dni mieści się w ±10%. Ten warunek chroni przed błędnym
    dopasowaniem nazw.
- Sygnał: e = funding z 3 dni przed t w ujęciu rocznym (suma stawek × 365/3) minus rentowność bonów.
- Wejście, gdy e > M i moneta jest w universe. Wyjście, gdy e < M/2, para przestaje być dostępna albo kontrakt
  przestaje spełniać warunki wieku, obrotu i płynności universe (bez warunku top 50).
- K miejsc. Każda para to +1/K kapitału w spot i −1/K w perpetual, więc przy pełnych miejscach 1× long spot i
  1× short perpetual. Wolne miejsca wypełniam monetami o najwyższym e, a trzymanej pary nie wymieniam na lepszą.
  Na każdej decyzji najpierw wyjścia, potem wejścia.
- Rebalans do wag docelowych z pasmem 2% kapitału, jak w R2A.
- M ∈ {10%, 20%} rocznie, K ∈ {4, 8}. **4 warianty.**

### R7B — powrót reszt do średniej (arbitraż statystyczny, Avellaneda i Lee 2010)
- Uzasadnienie: to drugi najczęstszy typ otwartych strategii. H2b handlował surowymi zwrotami, bez usunięcia
  ekspozycji na rynek i bez warunku szybkiego powrotu do średniej. R7B handluje odchyleniem reszty od modelu z BTC
  tylko wtedy, gdy reszta szybko wraca do średniej.
- Rynek: point-in-time top 20 universe bez BTC, który służy jako zabezpieczenie.
- Model w t z 60 dziennych zwrotów logarytmicznych:
  - regresja r_i = α + β·r_BTC + ε; X to skumulowana suma reszt w oknie;
  - regresja AR(1) X_{k+1} = a + b·X_k + ζ; model jest ważny, gdy 0 < b < e^(−1/30), czyli czas powrotu jest
    krótszy niż 30 dni;
  - m = a/(1 − b), σ_eq = √(Var(ζ)/(1 − b²)) z wariancją próbkową, s = (X_60 − m)/σ_eq. Reszty MNK sumują się
    do zera, więc X_60 = 0 i s = −m/σ_eq, jak u autorów.
  - Uwaga z testów na danych syntetycznych: przy oknie 60 dni estymator b jest obciążony w dół, więc filtr
    przepuszcza także błądzenie losowe w większości okien. Zostawiam go w wersji autorów.
- Bez pozycji: s < −s_in otwiera long monety i short β·BTC, a s > s_in otwiera short monety i long β·BTC. Long
  zamykam, gdy s > −0,5, a short, gdy s < 0,75. Pozycja zamyka się też, gdy moneta wypada z universe albo model
  przestaje być ważny.
- Rozmiar: 0,1× kapitału na monetę i zabezpieczenie BTC równe β·0,1, z β liczonym na bieżąco i obciętym do [0, 3].
  Najwyżej 10 pozycji; przy nadmiarze sygnałów pierwszeństwo ma większe |s|. Rebalans z pasmem 2% kapitału.
- s_in ∈ {1,25; 2,0}. **2 warianty.**

### R7C — short nowych tokenów (podaż po debiucie), neutralnie dolarowo
- Uzasadnienie: nowe tokeny debiutują z małą podażą w obiegu i wysoką wyceną w pełni rozwodnioną, a odblokowania
  dla zespołu i inwestorów tworzą stałą podaż po debiucie. Hipoteza jest obciążona wiedzą publiczną o latach
  2024–2025 (głośne spadki nowych tokenów), więc dane badawcze ją faworyzują. Rozstrzygnąć może dopiero holdout.
- Zdarzenie: pierwszy dzień z wolumenem (D0) kontraktu USDT perpetual, którego token jest nowy na Binance: para spot
  USDT tego tokenu nie istnieje albo nie miała notowań wcześniej niż 30 dni przed D0.
- Wyłączenia:
  - kontrakty indeksowe: BTCDOMUSDT, DEFIUSDT, FOOTBALLUSDT, BLUEBIRDUSDT;
  - stablecoiny: USDCUSDT, BUSDUSDT, TUSDUSDT, FDUSDUSDT, USDPUSDT;
  - znane zmiany nazwy lub denominacji istniejących tokenów: POLUSDT (MATIC), SUSDT (FTM), RENDERUSDT (RNDR),
    KAIAUSDT (KLAY), BEAMXUSDT (MC), VICUSDT (TOMO), GUSDT (GAL), EGLDUSDT (ERD), AAVEUSDT (LEND),
    1000LUNCUSDT (LUNA), 1000XECUSDT i XECUSDT (BCHA), 1000BTTCUSDT (BTT), HIFIUSDT (MFT), STRAXUSDT (STRAT).
    Zmiana nazwy, której nie znam, zostaje w próbie jako szum.
- Wejście: decyzja na zamknięciu dnia D0 + d, gdy średni obrót z dni D0+1 … D0+d wynosi co najmniej 20 mln USDT.
  Short otwieram na otwarciu następnego dnia. Wyjście po H dniach w pozycji albo przy wycofaniu kontraktu.
- Warunek wieku universe (90 dni) tu nie obowiązuje, bo chodzi właśnie o nowe kontrakty.
- Rozmiar: −0,1× kapitału na kontrakt, najwyżej 10 kontraktów jednocześnie; zdarzenia przy pełnych miejscach pomijam,
  a przy kilku zdarzeniach tego samego dnia pierwszeństwo ma większy obrót.
  Long BTC perpetual równy sumie shortów daje neutralność dolarową. Rebalans do wag docelowych z pasmem 2% kapitału:
  short, który rośnie, zmniejszam do wagi docelowej, więc ryzyko po stracie maleje.
- d ∈ {1, 7} dni, H ∈ {30, 90} dni. **4 warianty.**

Razem 10 prób, więc N w programie wzrośnie ze 177 do 187. Jeśli runda 7 nie da kandydata, przejdę do kolejnej rundy z
nową prerejestracją, bez strojenia progów i okien tej rundy i z tą samą korektą na wszystkie próby programu.

## Runda 8 — mechanizm podaży nowych kontraktów: koszyk altcoinów, nowe kontrakty starych tokenów i wiek tokena (prerejestracja 2026-11-26, przed jakimkolwiek testem tej rundy)

Runda 7 nie dała kandydata, a program liczy 187 prób. Najsilniejszy sygnał spoza carry dał short nowych tokenów z
longiem BTC (R7C): Sharpe OOS 1,01, ale obsunięcie −60%, DSR 0,38 i zysk skupiony w I kwartale 2025. Taka para łączy
dwa źródła wyniku: słabość nowych tokenów i słabość altcoinów wobec BTC w latach 2022–2025. Runda 8 rozdziela te
źródła i sprawdza mechanizm podaży na zdarzeniach i okresach, których zwrotów nie oglądałem. Wszystkie trzy rodziny
wynikają z wyników R7C, więc są hipotezami inspirowanymi danymi, a DSR liczę z liczbą wszystkich prób programu.

Przed tym zapisem sprawdziłem tylko liczebność zdarzeń i koszyków, bez zwrotów:
- 213 nowych kontraktów USDT perpetual na tokeny, których para spot USDT na Binance miała notowania wcześniej niż 30
  dni przed debiutem kontraktu (2020: 50, 2021: 41, 2022: 15, 2023: 58, 2024: 37, 2025: 12). We wszystkich ceny
  perpetual i spot z dni D0 i D0+1 zgadzają się w granicach ±10%, a 147 spełnia filtr płynności przy d = 1.
- W płynnym universe bez limitu liczby kontraktów (wiek kontraktu ≥ 90 dni, średni obrót ≥ 20 mln USDT) tokenów w
  wieku do 365 dni jest średnio od 2 (2020) do 41 (2025), a starszych niż 730 dni od 6 do 97. Co najmniej 3 nazwy w
  obu koszykach ma 84% tygodni przy progu 365 dni i 67% przy progu 180 dni.

Wyniki R7C i ich atrybucję po teście znam z rundy 7. Hipotezy tej rundy są też obciążone wiedzą publiczną o spadkach
nowych tokenów, a moja wiedza o rynku sięga połowy 2026 roku, więc obejmuje część holdoutu. Dla tych hipotez holdout
nie jest w pełni ślepy, a w pełni niezależne będą dopiero dane z handlu papierowego.

### Wspólne zasady rundy 8
- Jak w rundzie 7: dane badawcze do 31.05.2025, holdout zablokowany, świece dzienne perpetual USDⓈ-M z archiwum
  Binance, decyzja na zamknięciu dnia UTC i wykonanie na otwarciu następnego dnia.
- Koszty jak w rundzie 7: taker 0,05% za stronę, poślizg 2 pb dla BTC i ETH i 10 pb dla pozostałych, rzeczywisty
  funding (znany 5 min po rozliczeniu), test warunków skrajnych z kosztami ×2. Brak świecy wymusza wyjście (poślizg
  2%), a kontrakty wycofane zostają w danych.
- Rebalans do wag docelowych z pasmem 20% wagi docelowej każdego kontraktu. Dla shortu −0,1 to te same 2% kapitału co
  w R7C, a mniejsze pozycje koszyka mają pasmo proporcjonalne. Wejścia i wyjścia zawsze się wykonują. Silnik dostał do
  tego nowy parametr, przetestowany przed rundą; wcześniejsze wyniki go nie używają.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał, jak w R7B i R7C.
- Ocena jak w rundach 5–7: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 197), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Koszyk altcoinów, zabezpieczenie w R8A i R8B: point-in-time top 20 universe bez BTC (jak w R7B), kontraktów
  indeksowych i stablecoinów, w równych wagach, bez kontraktów shortowanych tego dnia i bez kontraktów bez świecy.
  Nominał koszyka równa się sumie shortów, więc pozycja jest neutralna dolarowo. Gdy koszyk jest pusty, nie trzymam
  też shortów.
- Runner odmawia przebiegu rodziny, której kontrakty nie mają danych o fundingu.

### R8A — short nowych tokenów z koszykiem altcoinów zamiast BTC
- Uzasadnienie: jeśli przewaga R7C wynika z podaży nowych tokenów, przetrwa zabezpieczenie altcoinami. Jeśli wynikała
  ze słabości altcoinów wobec BTC, zniknie.
- Zdarzenia, wejście, wyjście, rozmiar i pierwszeństwo jak w R7C: te same 257 zdarzeń, filtr 20 mln USDT, −0,1
  kapitału na short, najwyżej 10 jednocześnie. Jedyna zmiana to long koszyka altcoinów zamiast longu BTC.
- d ∈ {1, 7} dni, H ∈ {30, 90} dni. **4 warianty.**

### R8B — short nowego kontraktu na token, który już był na Binance (Miller 1977)
- Uzasadnienie: gdy krótka sprzedaż jest utrudniona, cena odzwierciedla opinie optymistów (Miller 1977). Nowy kontrakt
  perpetual na Binance ułatwia shortowanie, a jego zapowiedź przyciąga kupujących, więc po debiucie kontraktu token
  powinien słabnąć względem rynku. Efekt osłabia to, że część tokenów miała już kontrakty na innych giełdach albo
  margin na Binance.
- Zdarzenie: pierwszy dzień z wolumenem (D0) kontraktu USDT perpetual, którego token miał parę spot USDT na Binance z
  notowaniami wcześniej niż 30 dni przed D0, czyli zdarzenia, które R7C wyłączyła jako stare tokeny. Ceny muszą się
  zgadzać: mediana P_perp / (mnożnik · P_spot) z dni D0 i D0+1 mieści się w ±10%. Wyłączenia jak w R7C (indeksy,
  stablecoiny, zmiany nazwy).
- Wejście, wyjście, rozmiar, pierwszeństwo i zabezpieczenie jak w R8A.
- d ∈ {1, 7} dni, H ∈ {30, 90} dni. **4 warianty.**

### R8C — wiek tokena: short młodych, long starych
- Uzasadnienie: odblokowania dla zespołu i inwestorów zaczynają się zwykle po 6–12 miesiącach i trwają 2–4 lata, więc
  podaż młodych tokenów rośnie także po pierwszych tygodniach od debiutu. Portfel przekrojowy trzyma naraz więcej
  tokenów niż R7C, a obejmuje inny okres życia tokena (od 90 dni zamiast pierwszych 30–90 dni).
- Rynek: płynne universe point-in-time bez limitu liczby kontraktów (wiek kontraktu ≥ 90 dni, średni obrót z 30 dni
  ≥ 20 mln USDT), z kontraktami wycofanymi, bez BTC, indeksów, stablecoinów i znanych zmian nazwy (ich wiek liczony od
  nowej nazwy byłby błędny).
- Wiek tokena: dni od pierwszego notowania na Binance, czyli wcześniejszej z dat: pierwszy dzień kontraktu perpetual
  albo pierwszy dzień pary spot dopasowanej po nazwie.
- Skład koszyków ustalam na zamknięciu każdej niedzieli i trzymam do następnej: młode to wiek ≤ A dni, stare to wiek
  powyżej 730 dni.
- Wagi: młode −0,1 na kontrakt, razem najwyżej −0,5 (przy ponad 5 nazwach równe wagi sumujące się do −0,5), stare w
  równych wagach o łącznym nominale równym shortom. Kontrakt bez świecy w danym dniu ma wagę 0, a reszta jego koszyka
  przejmuje nominał. Gdy którykolwiek koszyk ma mniej niż 3 nazwy ze świecą, nie mam pozycji.
- A ∈ {180, 365} dni. **2 warianty.**

Razem 10 prób, więc N w programie wzrośnie ze 187 do 197. Jeśli runda 8 nie da kandydata, przejdę do kolejnej rundy z
nową prerejestracją, bez strojenia progów i okien tej rundy i z tą samą korektą na wszystkie próby programu.

## Runda 9 — kontrola ryzyka shortów nowych kontraktów: wspólna pula zdarzeń, mniejsze pozycje i stop (prerejestracja 2026-11-26, przed jakimkolwiek testem tej rundy)

Runda 8 nie dała kandydata, a program liczy 197 prób. Short nowych kontraktów powtórzył się na zdarzeniach, których
zwrotów wcześniej nie oglądałem (R8B: Sharpe OOS 0,57, dodatni w każdym roku OOS, obsunięcie −27%), ale koszyk
altcoinów zamiast BTC nie zmniejszył obsunięcia R7C (R8A: −61%). Ryzyko leży więc w samych shortach. Runda 9
sprawdza, czy da się je ograniczyć bez utraty przewagi: jedna pula zdarzeń R7C i R8B, dwa razy mniejsze pozycje i stop
na zamknięciu dnia. To hipoteza inspirowana danymi: d = 1 i H = 30 wybrałem po wynikach R7C (walk-forward wybrał ten
wariant w 13 z 14 okien) i R8A (efekt tylko w pierwszych 30 dniach), a stop po obsunięciach R7C i R8A. DSR liczę z
liczbą wszystkich prób programu.

Przed tym zapisem sprawdziłem tylko liczebność zdarzeń i zajętość miejsc, bez zwrotów:
- Pula ma 470 zdarzeń: 257 z R7C i 213 z R8B, bez wspólnych kontraktów (2020: 75, 2021: 57, 2022: 22, 2023: 95,
  2024: 127, 2025 do maja: 94). Wszystkie kontrakty mają dane o fundingu.
- 383 zdarzenia spełniają filtr płynności przy d = 1. Bez stopu i przy limicie 20 shortów weszłoby 366, średnio 5,4
  shorta naraz (2025: 15,3), a limit byłby pełny w 2,5% dni.

Zastrzeżenia jak w rundzie 8: wyniki R7C i R8 znam, hipoteza jest obciążona wiedzą publiczną o spadkach nowych
tokenów, a moja wiedza o rynku obejmuje część holdoutu. W pełni niezależne będą dopiero dane z handlu papierowego.

### Wspólne zasady rundy 9
- Jak w rundzie 8: dane badawcze do 31.05.2025, holdout zablokowany, świece dzienne perpetual USDⓈ-M z archiwum
  Binance, decyzja na zamknięciu dnia UTC i wykonanie na otwarciu następnego dnia. Taker 0,05% za stronę, poślizg 2 pb
  dla BTC i ETH i 10 pb dla pozostałych, rzeczywisty funding, test z kosztami ×2. Brak świecy wymusza wyjście
  (poślizg 2%), a kontrakty wycofane zostają w danych.
- Rebalans z pasmem 20% wagi docelowej każdego kontraktu (dla shortu −0,05 to 1% kapitału). Wejścia i wyjścia zawsze
  się wykonują.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.
- Ocena jak w rundach 5–8: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 200), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Koszyk altcoinów jak w R8A i R8B: point-in-time top 20 bez BTC, kontraktów indeksowych i stablecoinów, w równych
  wagach, bez kontraktów shortowanych tego dnia i bez kontraktów bez świecy, o nominale równym sumie shortów. Gdy
  koszyk jest pusty, nie trzymam też shortów.
- Runner odmawia przebiegu, gdy któryś kontrakt nie ma danych o fundingu.

### R9A — wspólna pula shortów nowych kontraktów ze stopem
- Zdarzenia: suma zdarzeń R7C (nowe tokeny) i R8B (nowe kontrakty tokenów z historią na spocie Binance) z ich
  definicjami, wyłączeniami i kontrolą zgodności cen, czyli prawie każdy nowy kontrakt USDT perpetual po 01.01.2020.
- Wejście: na zamknięciu dnia D0 + 1, gdy obrót z tego dnia wynosi co najmniej 20 mln USDT, z wykonaniem na otwarciu
  dnia D0 + 2.
- Rozmiar: −0,05 kapitału na short, najwyżej 20 naraz, więc łączny short wynosi najwyżej −1,0 kapitału, jak w R7C.
  Wśród zdarzeń z tego samego dnia pierwszeństwo ma większy obrót, a zdarzenie bez wolnego miejsca przepada.
- Wyjście: po 30 dniach w pozycji, gdy kontrakt przestaje być notowany, albo na stopie. Stop: gdy zamknięcie dnia w
  pozycji wynosi co najmniej (1 + k) × cena otwarcia, po której short wszedł, short zamykam na następnym otwarciu.
  Zdarzenia nie shortuję ponownie, a jego miejsce się zwalnia i może je zająć zdarzenie z tego samego zamknięcia.
  Stop działa tylko na zamknięciu dnia, więc ruch powyżej poziomu w trakcie dnia go nie uruchamia, a wyjście może
  wypaść dużo powyżej poziomu.
- k ∈ {bez stopu, 0,5, 1,0}. **3 warianty.**
- Raportuję też liczbę stopów i stosunek ceny wyjścia do ceny wejścia przy stopie (tylko diagnostyka).

Razem 3 próby, więc N w programie wzrośnie ze 197 do 200. Jeśli R9A da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie
przejdzie DSR, nie nazwę jej kandydatem: przedstawię właścicielowi decyzję, czy potwierdzić ją na holdoucie, czy na
danych z handlu papierowego. W przeciwnym razie przejdę do kolejnej rundy z nową prerejestracją, bez strojenia progów
i okien tej rundy i z tą samą korektą na wszystkie próby programu.

## Test końcowy R9A na holdoucie (prerejestracja 2026-11-26, przed jakimkolwiek otwarciem holdoutu; tylko za zgodą właściciela)

R9A nie jest kandydatem: spełnia pięć z siedmiu kryteriów, ale ma DSR 0,59 i PBO 0,51. Zasada z rundy 3 otwiera
holdout tylko dla kandydata, więc ten test jest wyjątkiem. Odbędzie się wyłącznie po wyraźnej zgodzie właściciela,
której treść zapisuję w rejestrze razem z wynikiem. Bez tej zgody holdout pozostaje zamknięty. Kryteria ustalam teraz,
przed decyzją właściciela i przed jakimkolwiek wglądem w dane holdoutu.

- Strategia: R9A ze stopem przy k = 1,0, czyli short zamykany, gdy zamknięcie dnia wynosi co najmniej dwukrotność ceny
  wejścia. Wybrałem ten wariant na danych badawczych: walk-forward wybrał go w 8 z 14 okien, a na całym okresie
  2020 – 05.2025 ma najwyższy Sharpe (1,56) i najmniejsze obsunięcie (−22%) z trzech wariantów. Pozostałe reguły bez
  zmian: zdarzenia R7C i R8B z ich definicjami, filtr 20 mln USDT, −0,05 kapitału na short, najwyżej 20 naraz,
  30 dni, koszyk top 20 bez BTC, pasmo rebalansu 20% wagi, koszty i funding jak w rundzie 9.
- Dane: wszystkie zapisane dane do 23.11.2026, czyli świece dzienne perpetual i spot, funding i bony 3M. Zdarzenia
  obejmują też kontrakty notowane po raz pierwszy od 01.06.2025. Koszyk to point-in-time top 20 ze wszystkich
  kontraktów. Na danych badawczych daje dokładnie ten sam koszyk co w R9A (0 różnic, sprawdzone przed tym zapisem bez
  danych holdoutu).
- Przebieg: jedna ciągła symulacja od 01.2020 do 23.11.2026, więc pozycje otwarte w maju 2025 przechodzą na holdout
  jak w prawdziwym handlu. Ocena obejmuje tylko dni od 01.06.2025.
- Miara: dzienny zwrot ponad bony od depozytu 50% nominału brutto, jak w rundzie 9.
- Kryteria zaliczenia, wszystkie naraz: Sharpe na holdoucie ≥ 1,0, maksymalne obsunięcie na holdoucie nie gorsze niż
  −25% i Sharpe przy kosztach ×2 > 0.
- Raportuję też, bez wpływu na werdykt: zwrot i Sharpe w każdym półroczu, PSR wobec Sharpe 0, liczbę zdarzeń, shortów
  i stopów, udział 10 najlepszych dni, wynik shortów z obu zbiorów zdarzeń oraz BTC buy and hold i SMA200 w tym samym
  oknie. Sprawdzam też, czy część symulacji do 31.05.2025 odtwarza zarejestrowany Sharpe tego wariantu.
- Skutki: zaliczenie pozwala przejść do handlu papierowego (krok 4), nadal bez prawdziwych pieniędzy. Niezaliczenie
  kończy rodzinę shortów nowych kontraktów. W obu przypadkach holdout przestaje być ślepym testem dla tej rodziny,
  a wynik trafia do rejestru i dokumentu bez względu na to, jaki będzie. Testu nie powtarzam.
- Wiarygodność: moja wiedza o rynku sięga połowy 2026 roku i obejmuje część holdoutu, a wybór hipotezy mógł być nią
  obciążony. Dobry wynik będzie więc słabszym dowodem niż zły. W pełni niezależne będą dopiero dane z handlu
  papierowego.
- Kod: `cqs.research.final_r9a`. Uruchomienie wymaga zatwierdzonego kodu, `CQS_ALLOW_HOLDOUT=1`, cytatu zgody
  właściciela i braku wcześniejszego testu końcowego R9A w rejestrze.

## Runda 10 — short po gwałtownym wzroście płynnych tokenów (prerejestracja 2026-11-26, przed jakimkolwiek testem tej rundy)

Runda 9 dała pierwszy trop (R9A: Sharpe OOS 1,30, obsunięcie −24,5%, bez DSR i PBO), a program liczy 200 prób. Po
teście sprawdziłem, bez nowych prób, że zwrot R9A nie wynika z ekspozycji na rynek: beta do BTC wynosi 0,00, do
koszyka altcoinów 0,03, a alfa ok. 44% rocznie ma t = 2,4 (błędy Neweya-Westa). Jedno z wyjaśnień tej przewagi to
przecena aktywów o profilu loterii przy ograniczonej krótkiej sprzedaży (Miller 1977; efekt MAX w akcjach: Bali, Cakici
i Whitelaw 2011; w kryptowalutach wyniki badań są mieszane). Jeśli to wyjaśnienie jest trafne, podobny efekt powinien
wystąpić po gwałtownych wzrostach płynnych tokenów, które nie są nowe. Runda 10 sprawdza to na zdarzeniach rozłącznych
z R9A, bo wymaga wieku kontraktu co najmniej 90 dni. Po takich wzrostach longi często płacą wysoki funding, więc short
może też na nim zarabiać; tego przed testem nie sprawdzałem. Konstrukcja portfela (rozmiar, limit, stop, koszyk)
pochodzi z R9A, więc to hipoteza inspirowana danymi, a DSR liczę z liczbą wszystkich prób programu.

Przed tym zapisem sprawdziłem tylko liczebność zdarzeń i zajętość miejsc bez stopu, bez zwrotów po zdarzeniu:
- Wzrost o co najmniej 30% w jeden dzień: 647 zdarzeń na 225 kontraktach (2020: 6, 2021: 251, 2022: 82, 2023: 61,
  2024: 158, 2025 do maja: 89), z tego 390 w oknie OOS. Przy progu 50%: 154 zdarzenia na 99 kontraktach, 105 w oknie
  OOS. Wszystkie kontrakty mają dane o fundingu.
- Bez stopu przy progu 30% weszłoby 485 shortów przy H = 10 (średnio 2,5 naraz) i 406 przy H = 30 (6,1 naraz, limit
  pełny w 3% dni). Przy progu 50%: 136 i 130 shortów (0,7 i 1,9 naraz).

### Wspólne zasady rundy 10
- Jak w rundzie 9: dane badawcze do 31.05.2025, holdout zablokowany, świece dzienne perpetual USDⓈ-M z archiwum
  Binance, decyzja na zamknięciu dnia UTC i wykonanie na otwarciu następnego dnia. Taker 0,05% za stronę, poślizg 2 pb
  dla BTC i ETH i 10 pb dla pozostałych, rzeczywisty funding, test z kosztami ×2. Brak świecy wymusza wyjście
  (poślizg 2%), a kontrakty wycofane zostają w danych.
- Rebalans z pasmem 20% wagi docelowej każdego kontraktu. Wejścia i wyjścia zawsze się wykonują.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.
- Ocena jak w rundach 5–9: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 204), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Koszyk altcoinów jak w R8A–R9A: point-in-time top 20 bez BTC, kontraktów indeksowych i stablecoinów, w równych
  wagach, bez kontraktów shortowanych tego dnia i bez kontraktów bez świecy, o nominale równym sumie shortów.
- Runner odmawia przebiegu, gdy któryś kontrakt nie ma danych o fundingu.

### R10A — short po wzroście o co najmniej X w jeden dzień
- Rynek: płynne universe point-in-time bez limitu liczby kontraktów (wiek kontraktu ≥ 90 dni, średni obrót z 30 dni
  ≥ 20 mln USDT), z kontraktami wycofanymi, bez BTC, kontraktów indeksowych, stablecoinów, znanych zmian nazwy i
  kontraktów z datą wygaśnięcia.
- Zdarzenie: dzień t, w którym kontrakt należący do universe na zamknięciu dnia t − 1 zamknął się co najmniej o X
  wyżej niż w dniu t − 1.
- Wejście: na zamknięciu dnia t + 1, gdy obrót z tego dnia wynosi co najmniej 20 mln USDT, z wykonaniem na otwarciu
  dnia t + 2.
- Rozmiar i limity jak w R9A: −0,05 kapitału na short, najwyżej 20 naraz i jeden short na kontrakt. Zdarzenie na
  kontrakcie, który jest już shortowany, przepada. Wśród zdarzeń z tego samego dnia pierwszeństwo ma większy obrót.
- Wyjście: po H dniach w pozycji, gdy kontrakt przestaje być notowany, albo na stopie z R9A, gdy zamknięcie dnia
  wynosi co najmniej dwukrotność ceny wejścia (zamknięcie na następnym otwarciu). Po stopie kontrakt nie wraca do
  shortu przez H dni. Kolejny wzrost tego samego kontraktu po zamknięciu pozycji jest nowym zdarzeniem.
- X ∈ {30%, 50%}, H ∈ {10, 30} dni. **4 warianty.**
- Raportuję też liczbę stopów, łączny funding i podział wyniku na lata (tylko diagnostyka).

Razem 4 próby, więc N w programie wzrośnie z 200 do 204. Jeśli R10A da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie
przejdzie DSR, nie nazwę jej kandydatem, a decyzję o potwierdzeniu przedstawię właścicielowi, jak w rundzie 9. Jeśli
obie rodziny, R9A i R10A, okażą się trafami, wspólny portfel będzie osobną próbą z własną prerejestracją. W przeciwnym
razie przejdę do kolejnej rundy z nową prerejestracją, bez strojenia progów i okien tej rundy.

## Runda 11 — short przy skrajnie ujemnym fundingu starszych tokenów (prerejestracja 2026-11-26, przed jakimkolwiek testem tej rundy)

Runda 10 wykluczyła jedno z wyjaśnień przewagi R9A: po gwałtownym wzroście płynnych, starszych tokenów short traci
(R10A: Sharpe OOS −0,90), więc nie chodzi o ogólną przecenę aktywów o profilu loterii. Drugie wyjaśnienie dotyczy
kosztu krótkiej sprzedaży. Na nowych kontraktach shorty zwykle płacą funding (funding ujemny), a cena spada bardziej,
niż wynosi ta opłata. Teoria Millera (1977) mówi, że przy ograniczonej krótkiej sprzedaży cenę wyznaczają optymiści,
więc aktywo jest przewartościowane. W akcjach spółki drogie do shortowania wypadają gorzej o więcej niż opłata za
pożyczkę (Jones i Lamont 2002; Cohen, Diether i Malloy 2007; Boehmer, Jones i Zhang 2008; Drechsler i Drechsler
2014). W kontraktach perpetual ujemny funding jest ceną shortu: shorty płacą longom, gdy kontrakt notowany jest poniżej
indeksu, a arbitraż wymagałby pożyczenia tokena na rynku spot, co dla altcoinów bywa trudne.

Jeśli to wyjaśnienie jest trafne, efekt powinien wystąpić także na starszych tokenach (wiek kontraktu co najmniej 90
dni, więc zdarzenia są rozłączne z R9A), gdy ich funding staje się skrajnie ujemny. Hipoteza: takie kontrakty wypadają
gorzej od koszyka altcoinów o więcej, niż shorty płacą w fundingu. Scenariusz przeciwny to squeeze zatłoczonych shortów
(np. ALPACA w kwietniu 2025 w R7B i R10A); test rozstrzyga, który przeważa. Hipoteza wynika z wyniku R9A, a konstrukcja
portfela (rozmiar, limit, stop, koszyk) pochodzi z R9A, więc to hipoteza inspirowana danymi, a DSR liczę z liczbą
wszystkich prób programu.

Przed tym zapisem sprawdziłem tylko liczebność zdarzeń i zajętość miejsc bez stopu, bez zwrotów po zdarzeniu:
- Funding dnia ≤ −0,3% (ok. −0,1% na 8 godzin, rocznie ok. −110%): 2292 dni zdarzeń na 237 kontraktach (2020: 79,
  2021: 298, 2022: 519, 2023: 433, 2024: 418, 2025 do maja: 545), z tego 1915 w oknie OOS. Przy progu −0,6%: 1087 dni
  zdarzeń na 186 kontraktach (21, 112, 203, 249, 202, 300), 954 w oknie OOS. Wszystkie 366 kontraktów płynnego
  universe ma dane o fundingu.
- Bez stopu przy progu 0,3% weszłoby 736 shortów przy H = 10 (średnio 4,0 naraz) i 570 przy H = 30 (8,7 naraz, limit
  pełny w 8% dni). Przy progu 0,6%: 420 i 359 shortów (2,2 i 5,3 naraz).

### Wspólne zasady rundy 11
- Jak w rundzie 10: dane badawcze do 31.05.2025, holdout zablokowany, świece dzienne perpetual USDⓈ-M z archiwum
  Binance, decyzja na zamknięciu dnia UTC i wykonanie na otwarciu następnego dnia. Taker 0,05% za stronę, poślizg 2 pb
  dla BTC i ETH i 10 pb dla pozostałych, rzeczywisty funding, test z kosztami ×2. Brak świecy wymusza wyjście
  (poślizg 2%), a kontrakty wycofane zostają w danych.
- Rebalans z pasmem 20% wagi docelowej każdego kontraktu. Wejścia i wyjścia zawsze się wykonują.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.
- Ocena jak w rundach 5–10: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 208), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Koszyk altcoinów jak w R8A–R10A: point-in-time top 20 bez BTC, kontraktów indeksowych i stablecoinów, w równych
  wagach, bez kontraktów shortowanych tego dnia i bez kontraktów bez świecy, o nominale równym sumie shortów.
- Runner odmawia przebiegu, gdy któryś kontrakt płynnego universe nie ma danych o fundingu.

### R11A — short po dniu z fundingiem nie wyższym niż −X
- Rynek: płynne universe jak w R10A (wiek kontraktu ≥ 90 dni, średni obrót z 30 dni ≥ 20 mln USDT), z kontraktami
  wycofanymi, bez BTC, kontraktów indeksowych, stablecoinów, znanych zmian nazwy i kontraktów z datą wygaśnięcia.
- Funding dnia t: suma stawek rozliczonych od 00:00 dnia t do 00:00 dnia t + 1 UTC (bez tej godziny), czyli koszt
  shortu trzymanego przez cały dzień, niezależnie od tego, czy kontrakt rozlicza funding co 8, 4 czy 1 godzinę.
- Zdarzenie: dzień t, w którym kontrakt należący do universe na zamknięciu dnia t − 1 ma funding dnia t ≤ −X.
- Wejście: na zamknięciu dnia t + 1, gdy obrót z tego dnia wynosi co najmniej 20 mln USDT, z wykonaniem na otwarciu
  dnia t + 2.
- Rozmiar i limity jak w R9A i R10A: −0,05 kapitału na short, najwyżej 20 naraz i jeden short na kontrakt. Zdarzenie
  na kontrakcie, który jest już shortowany, przepada. Wśród zdarzeń z tego samego dnia pierwszeństwo ma większy obrót.
- Wyjście: po H dniach w pozycji, gdy kontrakt przestaje być notowany, albo na stopie z R9A, gdy zamknięcie dnia
  wynosi co najmniej dwukrotność ceny wejścia (zamknięcie na następnym otwarciu). Po stopie kontrakt nie wraca do
  shortu przez H dni. Kolejne zdarzenie po zamknięciu pozycji otwiera nowy short, więc przy trwale skrajnym fundingu
  pozycja może zostać odnowiona.
- X ∈ {0,3%, 0,6%} dziennie, H ∈ {10, 30} dni. **4 warianty.**
- Raportuję też liczbę stopów, funding zapłacony przez shorty i podział wyniku na lata (tylko diagnostyka).

Razem 4 próby, więc N w programie wzrośnie z 204 do 208. Jeśli R11A da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie
przejdzie DSR, nie nazwę jej kandydatem, a decyzję o potwierdzeniu przedstawię właścicielowi, jak w rundzie 9. Jeśli
R11A i R9A okażą się trafami, wspólny portfel będzie osobną próbą z własną prerejestracją. W przeciwnym razie przejdę
do kolejnej rundy z nową prerejestracją, bez strojenia progów i okien tej rundy.

## Runda 12 — short nowego kontraktu już na zamknięciu dnia debiutu (prerejestracja 2026-11-26, przed jakimkolwiek testem tej rundy)

Rundy 10 i 11 wykluczyły dwa ogólne wyjaśnienia przewagi R9A: przecenę gwałtownych wzrostów (R10A: Sharpe OOS −0,90)
i koszt krótkiej sprzedaży starszych tokenów (R11A: −0,83). Zostaje mechanizm samego debiutu: podaż tokenów, które
trafiają na rynek od pierwszych godzin notowań (airdropy, odblokowane przydziały, zapasy animatorów rynku,
zabezpieczanie zablokowanych tokenów). R9A decyduje dopiero na zamknięciu dnia D0 + 1, a wchodzi na otwarciu D0 + 2,
bo tę regułę przejęła z R7C, gdzie dzień debiutu jest niepełny. Jeśli podaż działa od razu, decyzja na zamknięciu
samego dnia D0 (wejście na otwarciu D0 + 1) powinna złapać dodatkowy dzień spadku. Ryzyko: pierwsze dni po debiucie
mają też najsilniejsze squeezy.

To hipoteza inspirowana danymi: R7C dała lepszy wynik przy d = 1 niż przy d = 7, a przesunięcie wejścia jeszcze
wcześniej jest ekstrapolacją tego wyniku, wspartą publiczną wiedzą o spadkach nowych tokenów w latach 2024–2025.
DSR liczę z liczbą wszystkich prób programu. R12A nie zastępuje R9A w prerejestrowanym teście końcowym na holdoucie,
który zostaje bez zmian. Jeśli R12A okaże się trafem, o jej potwierdzeniu zdecyduje właściciel osobno (handel
papierowy albo, jeśli holdout nie zostanie użyty dla R9A, osobny test końcowy z własną prerejestracją).

Przed tym zapisem sprawdziłem tylko liczebność zdarzeń i zajętość miejsc bez stopu, bez zwrotów po zdarzeniu:
- Z 470 zdarzeń R9A filtr obrotu 20 mln USDT w dniu debiutu przechodzi 361 (w R9A, w dniu D0 + 1: 383). Mediana obrotu
  w dniu debiutu to 66,9 mln USDT, w dniu D0 + 1 100,5 mln USDT.
- Bez stopu weszłoby 344 shortów, średnio 5,1 naraz (6,7 w oknie OOS), limit pełny w 2,9% dni. Reguła R9A daje 366
  shortów, średnio 5,4 naraz (7,0 w OOS) i limit pełny w 2,5% dni.

### Wspólne zasady rundy 12
- Jak w rundzie 9: zdarzenia to wspólna pula R7C i R8B z ich definicjami i wyłączeniami, dane badawcze do 31.05.2025,
  holdout zablokowany, świece dzienne perpetual USDⓈ-M z archiwum Binance, decyzja na zamknięciu dnia UTC i wykonanie
  na otwarciu następnego dnia. Taker 0,05% za stronę, poślizg 2 pb dla BTC i ETH i 10 pb dla pozostałych, rzeczywisty
  funding, test z kosztami ×2. Brak świecy wymusza wyjście (poślizg 2%), a kontrakty wycofane zostają w danych.
- Rebalans z pasmem 20% wagi docelowej każdego kontraktu. Wejścia i wyjścia zawsze się wykonują.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.
- Ocena jak w rundach 5–11: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 210), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Koszyk altcoinów jak w R8A–R11A. Runner odmawia przebiegu, gdy któryś kontrakt nie ma danych o fundingu.

### R12A — wejście na zamknięciu dnia debiutu
- Zdarzenia: 470 zdarzeń R9A bez zmian.
- Wejście: na zamknięciu dnia D0, gdy obrót z dnia debiutu (od pierwszego notowania do 24:00 UTC) wynosi co najmniej
  20 mln USDT, z wykonaniem na otwarciu dnia D0 + 1.
- Rozmiar i limity jak w R9A: −0,05 kapitału na short, najwyżej 20 naraz; wśród zdarzeń z tego samego dnia
  pierwszeństwo ma większy obrót, a zdarzenie bez wolnego miejsca przepada.
- Wyjście: po 30 dniach w pozycji, gdy kontrakt przestaje być notowany, albo na stopie z R9A, gdy zamknięcie dnia
  wynosi co najmniej (1 + k) × cenę wejścia (zamknięcie na następnym otwarciu); kontrakt nie wraca do shortu.
- k ∈ {bez stopu, 1,0}. **2 warianty.**
- Raportuję też liczbę stopów, podział wyniku na lata i porównanie z wariantami R9A o tym samym k (tylko diagnostyka).

Razem 2 próby, więc N w programie wzrośnie z 208 do 210. Jeśli R12A da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie
przejdzie DSR, nie nazwę jej kandydatem, a decyzję o potwierdzeniu przedstawię właścicielowi. W przeciwnym razie
przejdę do kolejnej rundy z nową prerejestracją, bez strojenia dnia wejścia i stopu tej rundy.

## Runda 13 — replikacja R9A na Hyperliquid: ta sama reguła na nowych kontraktach innej giełdy (prerejestracja 2026-11-27, przed pobraniem jakichkolwiek danych Hyperliquid)

R9A to jedyny trop programu (Sharpe OOS 1,30, obsunięcie −24,5%), ale nie przechodzi DSR ani PBO, a runda 12
pokazała, że inny dzień wejścia daje tę samą strategię (korelacja 0,93). Kolejne warianty na tych samych zdarzeniach
Binance niczego nie rozstrzygną. Rozstrzygnąć może reguła ustalona w rundzie 9, sprawdzona bez zmian na zdarzeniach
z innej giełdy. Hyperliquid notuje nowe kontrakty perpetual, często wcześniej niż Binance albo takie, których Binance
nie notuje, ma publiczne API z historią świec i fundingu i jest dostępny z Polski, w przeciwieństwie do Binance.
To runda potwierdzająca, nie szukanie kandydata: jedna próba, reguła R9A przeniesiona bez strojenia, z dwiema
zmianami wymuszonymi przez rynek (próg obrotu i koszty), ustalonymi przed obejrzeniem danych.

Przed tym zapisem nie pobrałem żadnych danych Hyperliquid, bo proxy środowiska blokowało api.hyperliquid.xyz. Z danych
badawczych Binance zapisałem tylko pierwszy dzień notowań każdego kontraktu USDT (research/data/
binance_perp_first_day.csv, 492 kontrakty, ostatni 30.05.2025), bez cen po zdarzeniach.

### Wspólne zasady rundy 13
- Dane: publiczne API Hyperliquid (api.hyperliquid.xyz/info): lista kontraktów perpetual z `meta` (z wycofanymi),
  świece dzienne UTC (`candleSnapshot`, 1d) i godzinowy funding (`fundingHistory`). Pobieram wyłącznie dane sprzed
  01.06.2025: zapytania kończą się 31.05.2025 23:59:59,999 UTC, a późniejsze wiersze odrzucam, więc holdout zostaje
  zamknięty także dla Hyperliquid. Każda odpowiedź API ma w manifeście sumę SHA-256, jak dane Deribit w rundzie 6.
  Klient: `cqs.data.hyperliquid`.
- Hyperliquid podaje wolumen w jednostkach tokena, więc obrót w USD przybliżam jako wolumen × (O + H + L + C) / 4
  świecy dziennej. Funding rozliczany co godzinę przypisuję do pełnej godziny (znaczniki czasu API odbiegają o kilka
  milisekund), a silnik nalicza go pozycjom trzymanym w chwili rozliczenia, jak na Binance.
- Wycofane kontrakty: `meta` zachowuje je z flagą isDelisted, a numer kontraktu rośnie z kolejnością dodania.
  Kontrakt bez świec sprzed 01.06.2025, którego numer jest niższy niż najwyższy numer kontraktu ze świecami z tego
  okresu, liczę jako brak danych. Jeśli braki przekroczą 10% takich kontraktów, wynik oznaczam jako narażony na błąd
  przeżywalności i nie wyciągam z niego wniosków. Płaskie świece bez obrotu przed pierwszym i po ostatnim handlu
  pomijam.
- Decyzja na zamknięciu dnia UTC, wykonanie na otwarciu następnego dnia, silnik jak w rundach 7–12 (pasmo rebalansu
  20% wagi docelowej, wejścia i wyjścia zawsze się wykonują). Brak świecy wymusza wyjście z poślizgiem 2%.
- Koszty: taker 0,045% za stronę (podstawowy próg Hyperliquid w 2025 r.; w latach 2023–2024 opłata była niższa, więc
  założenie jest ostrożne), poślizg 20 pb na każdym kontrakcie Hyperliquid (dwa razy więcej niż dla altcoinów na
  Binance, bo arkusze zleceń są płytsze), rzeczywisty godzinowy funding Hyperliquid i test z kosztami ×2. Runner
  odmawia przebiegu, gdy któryś handlowany kontrakt nie ma danych o fundingu.
- Miara jak w rundach 7–12: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.

### R13A — reguła R9A na nowych kontraktach Hyperliquid
- Zdarzenie: pierwszy dzień D0 ze świecą dzienną o niezerowym wolumenie dla kontraktu z `meta`, D0 najpóźniej
  29.05.2025.
- Wyłączenia: BTC oraz stare tokeny, czyli kontrakty, których kontrakt USDⓈ-M USDT na Binance był notowany wcześniej
  niż 30 dni przed D0 na Hyperliquid. Wtedy rynek perpetual na ten token już istniał, a mechanizm R9A (nowa podaż
  i zniesienie ograniczeń krótkiej sprzedaży przy debiucie rynku) nie działa. Mapowanie nazw: nazwa + USDT; przedrostek
  k oznacza 1000 jednostek (kPEPE → 1000PEPEUSDT, a jeśli takiego kontraktu nie ma, PEPEUSDT). Kontrakty Binance
  będące nową nazwą starego tokena (lista RENAMES z rundy 7, np. RENDERUSDT, POLUSDT) oznaczają stary token. Nazwy bez
  dokładnego odpowiednika, dla których Binance ma kontrakt o innym mnożniku (np. 1000000MOGUSDT), wypisuję w raporcie,
  ale reguły nie zmieniam.
- Wejście: na zamknięciu D0 + 1, gdy obrót z dnia D0 + 1 wynosi co najmniej 2 mln USD, z wykonaniem na otwarciu
  D0 + 2. To próg R9A (20 mln USDT) podzielony przez 10, bo obrót perpetual na Hyperliquid był w latach 2023–2025 rzędu
  kilku do kilkunastu procent obrotu Binance; zlecenie 5% kapitału 100 tys. USD to przy nim najwyżej 0,25% obrotu dnia.
- Rozmiar, limity i wyjście jak w wariancie R9A z testu końcowego: −0,05 kapitału na short, najwyżej 20 naraz
  (pierwszeństwo ma większy obrót, zdarzenie bez wolnego miejsca przepada), 30 dni w pozycji, stop przy zamknięciu dnia
  co najmniej 2 × cena wejścia (k = 1,0) z zamknięciem na następnym otwarciu, bez ponownego shortu tego kontraktu.
- Zabezpieczenie jak w R8A–R12A, ale z kontraktów Hyperliquid: koszyk równoważony o tym samym nominale co shorty,
  z 20 największych kontraktów według średniego obrotu z 30 dni (co najmniej 2 mln USD, co najmniej 90 dni notowań),
  z których usuwam BTC; członek koszyka shortowany danego dnia z niego wypada, a bez członków koszyka nie ma shortów.
- **1 wariant**, bez walk-forward: reguła została ustalona w rundzie 9 na danych Binance, więc cały okres Hyperliquid
  jest dla niej poza próbą. Kod: `cqs.strategies.hl_listings`, `cqs.research.run_round13`.

### Ocena rundy 13
- Najpierw podaję liczbę kontraktów, zdarzeń, wyłączeń, przejść filtra obrotu i braków danych.
- Potem: Sharpe zwrotu ponad bony od pierwszego dnia z pozycją, CAGR, maksymalne obsunięcie, wynik przy kosztach ×2,
  wyniki roczne, reżimy z dziennego zamknięcia BTC na Hyperliquid (definicje jak w poprzednich rundach), PSR względem
  zera, DSR z wariancją 1/T i N = wszystkie próby programu (dla porządku), korelację dziennych zwrotów z R9A
  (research/results/R9A_oos.csv) we wspólnym okresie, liczbę stopów oraz podział transakcji na zdarzenia, przy których
  kontrakt Binance był już notowany w chwili decyzji, i pozostałe (diagnostyka tego samego przebiegu).
- Reguła rozstrzygnięcia, w tej kolejności: przy brakach danych powyżej 10% wynik jest narażony na błąd przeżywalności;
  przy mniej niż 30 shortach jest za mały na wniosek; Sharpe ponad bony ≤ 0 oznacza brak replikacji; Sharpe > 0
  z PSR(0) ≥ 0,90 i dodatnim Sharpe przy kosztach ×2 oznacza replikację; pozostałe przypadki są nierozstrzygnięte.
- R13A nie jest kandydatem, niezależnie od wyniku. Replikacja wzmocni argument za testem końcowym R9A i za handlem
  papierowym tej reguły na Hyperliquid, a jej brak osłabi trop R9A; w obu przypadkach decyzję o R9A podejmuje
  właściciel. Wspólna strategia Binance + Hyperliquid wymagałaby osobnej prerejestracji.

Razem 1 próba, więc N w programie wzrośnie z 210 do 211.

## Runda 14 — rozwodnienie podaży: short tokenów z najszybciej rosnącą podażą w obiegu, long tokenów o stałej podaży (prerejestracja 2026-11-29, przed jakimkolwiek testem tej rundy)

Runda 13 nadal czeka na dostęp do api.hyperliquid.xyz, a właściciel polecił szukać dalej. Rundy 8–12 wskazują, że
jedyny trop programu (R9A) wynika z podaży nowych tokenów: tokeny trafiające na rynek po debiucie kontraktu obniżają
cenę przez kolejne tygodnie, a ani przecena gwałtownych wzrostów (R10A), ani koszt krótkiej sprzedaży starszych
tokenów (R11A) tej przewagi nie tłumaczą. Podaż rośnie jednak także przez lata po debiucie: odblokowania dla zespołu
i inwestorów, emisja nagród za staking, zachęty dla użytkowników. W akcjach spółki zwiększające liczbę akcji mają
niższe późniejsze stopy zwrotu niż spółki, które ją zmniejszają (Pontiff i Woodgate 2008). Jeśli w krypto działa to
samo, tokeny z najszybciej rosnącą podażą w obiegu powinny słabnąć względem tokenów o stałej podaży, także długo po
90. dniu od debiutu kontraktu, gdzie R8C (wiek tokena jako pośrednia miara podaży) nie znalazła przewagi. R14A mierzy
podaż bezpośrednio. Dotąd tego nie testowałem, bo proxy blokuje dane o odblokowaniach (DefiLlama); szacowaną podaż
w obiegu podaje dostępny Coin Metrics Community.

To hipoteza inspirowana wynikami R9A i publiczną wiedzą o słabości tokenów z małym udziałem podaży w obiegu w latach
2024–2025, a moja wiedza o rynku sięga połowy 2026 roku, więc obejmuje część holdoutu. DSR liczę z liczbą wszystkich
prób programu.

Przed tym zapisem sprawdziłem tylko dane o podaży i skład koszyków, bez zwrotów i bez cen po decyzjach:
- Coin Metrics mapuje na swoje aktywa wszystkie 903 kontrakty USDT perpetual z magazynu (własna lista rynków futures
  Binance, z kontraktami wycofanymi). Szacowaną podaż w okresie do 31.05.2025 ma 405 aktywów.
- Podaż to CapMrktEstUSD / PriceUSD, czyli szacunek podaży w obiegu, który Coin Metrics pobiera z CoinGecko (samej
  serii SplyEstNtv wersja community nie udostępnia). Na dwóch znanych odblokowaniach dane się spóźniają: APT
  z 12.03.2024 pojawia się 14.03, ARB z 16.03.2024 dopiero 19.03. Dane nie zaglądają więc w przyszłość, ale mogą
  być korygowane wstecz, czego nie potrafię sprawdzić; wynik zależny od nich traktuję z dodatkową podejrzliwością.
- W płynnym universe z R8C (366 kontraktów w latach 2020–2025, średnio 93 naraz) sygnał ma 91,4% dni członkowskich
  przy L = 90 (w oknie OOS 90,9%) i 87,0% przy L = 180 (OOS 86,8%), a kontrakty wycofane 87,1% i 85,5%. Nigdy nie ma
  sygnału 54 (L = 90) i 78 (L = 180) kontraktów: tokeny, których Coin Metrics nie śledzi, albo za młode na okno L.
- Pozycje są od 29.11.2020 (L = 90) i 06.12.2020 (L = 180), a w oknie OOS każdego dnia. W OOS noga short ma średnio
  21,6 i 20,7 nazwy, long 17,8 i 19,7. Mediana wzrostu podaży w nodze short to 20% (L = 90) i 48% (L = 180), w nodze
  long około 0%. Mediana wieku tokena: short 548 i 584 dni, long 921 i 1009 dni, więc sygnał częściowo pokrywa się
  z wiekiem z R8C.

### Wspólne zasady rundy 14
- Jak w rundach 8–12: dane badawcze do 31.05.2025, holdout zablokowany (także dla Coin Metrics: zapytania kończą się
  na dniu 31.05.2025), świece dzienne perpetual USDⓈ-M z archiwum Binance, decyzja na zamknięciu dnia UTC
  i wykonanie na otwarciu następnego dnia. Taker 0,05% za stronę, poślizg 2 pb dla BTC i ETH i 10 pb dla pozostałych,
  rzeczywisty funding, test z kosztami ×2. Brak świecy wymusza wyjście (poślizg 2%), a kontrakty wycofane zostają
  w danych.
- Dane spoza giełdy z opóźnieniem 1 dnia: wartość Coin Metrics z dnia d (przedział [d, d + 1)) jest używalna dopiero
  na zamknięciu dnia d + 1. Każda odpowiedź API ma w manifeście sumę SHA-256, a mapa symboli wchodzi do odcisku
  danych. Klient: `cqs.data.coinmetrics`.
- Rebalans z pasmem 20% wagi docelowej każdego kontraktu. Wejścia i wyjścia zawsze się wykonują.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.
- Ocena jak w rundach 5–12: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 212), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Runner odmawia przebiegu, gdy któryś kontrakt nie ma danych o fundingu.

### R14A — rozwodnienie podaży w płynnym universe
- Rynek: płynne universe point-in-time jak w R8C: wiek kontraktu ≥ 90 dni, średni obrót z 30 dni ≥ 20 mln USDT,
  z kontraktami wycofanymi, bez BTC, indeksów, stablecoinów i znanych zmian nazwy.
- Sygnał: g = S(t) / S(t − L) − 1, gdzie S(t) to szacowana podaż w obiegu używalna na zamknięciu dnia t, a S(t − L)
  ta sama wielkość L dni kalendarzowych wcześniej. Brak wartości albo wartość niedodatnia na którymkolwiek końcu
  oznacza brak sygnału; niczego nie przenoszę z wcześniejszych dni. Kontrakt z mnożnikiem (np. 1000PEPEUSDT) ma
  sygnał swojego tokena, bo wzrost podaży nie zależy od jednostki.
- Portfel: na zamknięciu każdej niedzieli rangi percentylowe g wśród członków universe z sygnałem (przy remisach
  ranga średnia). Short: ranga powyżej 0,8 (górny kwintyl, najszybsze rozwodnienie), long: ranga do 0,2 (dolny
  kwintyl). Skład trzymam do następnej niedzieli. Wagi równe w nodze: short łącznie −0,5 kapitału, long +0,5.
  Kontrakt bez świecy w danym dniu ma wagę 0, a reszta jego nogi przejmuje nominał. Gdy którakolwiek noga ma mniej
  niż 5 nazw ze świecą, nie mam pozycji.
- L ∈ {90, 180} dni. **2 warianty.** Kod: `cqs.strategies.dilution`, `cqs.research.run_round14`.
- Diagnostyka tych samych przebiegów (nie próby): pokrycie sygnałem w latach, liczba nazw, mediana sygnału i wieku
  tokena w nogach, przybliżony zysk brutto każdej nogi w OOS (bez kosztów i fundingu), wyniki roczne oraz korelacja
  dziennych zwrotów OOS z R8C i R9A.

Razem 2 próby, więc N w programie wzrośnie z 210 do 212; runda 13, jeśli przebiegnie później, policzy N z rejestru
w chwili przebiegu (213). Jeśli R14A da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie przejdzie DSR, nie nazwę jej
kandydatem, a decyzję o potwierdzeniu przedstawię właścicielowi. W przeciwnym razie przejdę do kolejnej rundy z nową
prerejestracją, bez strojenia okna, kwintyli ani dnia rebalansu tej rundy.

## Runda 15 — różnica fundingu między giełdami: short perpetuala z wyższym fundingiem i long tego samego aktywa na drugiej giełdzie (prerejestracja 2026-11-29, przed jakimkolwiek testem tej rundy)

Runda 13 nadal czeka na dostęp do api.hyperliquid.xyz, runda 14 nie dała drugiego tropu, a właściciel polecił szukać
dalej. Jedyny stabilny dochód po kosztach w rundach 1–2 dało carry (H4, R2A), ale odpadło w bessie, bo zależało od
poziomu fundingu jednej giełdy. Runda 15 sprawdza inne źródło: różnicę fundingu dwóch giełd na tym samym aktywie,
przy cenach związanych arbitrażem. Giełdy liczą funding według różnych, publicznych wzorów:
- Binance USDⓈ-M: F = P + clamp(0,01% − P, −0,05%, +0,05%) na 8 godzin, gdzie P to indeks premii. Gdy P mieści się
  w przedziale od −0,04% do +0,06%, F wynosi dokładnie 0,01% na 8 godzin, czyli 10,95% rocznie.
- Deribit (według dokumentacji giełdy): F = max(0,05%, P) + min(−0,05%, P), naliczany w sposób ciągły i zapisywany
  co godzinę. Przy małej premii F wynosi 0.

W spokojnym rynku funding Binance jest więc o około 11% rocznie wyższy niż na Deribit, choć oba kontrakty śledzą tę
samą cenę. Jeśli tej różnicy nie domykają koszty arbitrażu (depozyt na dwóch giełdach, kontrakt odwrotny wobec
liniowego, ryzyko USDT), para short Binance / long Deribit zarabia ją jako zapłatę za kapitał, którego wymaga. Przy
silnych ruchach premia na obu giełdach jest różna i różnica może mieć przeciwny znak, więc reguła działa w obie
strony. Dotąd tego nie testowałem: R2A zbierała funding w parze spot / perpetual na jednej giełdzie, a runda 6
porównywała bazę kontraktów kwartalnych z fundingiem.

To hipoteza wynikająca z publicznych zasad obu giełd. Poziom fundingu BTC i ETH na Binance znam z rund 1–2 (H4,
R2A), a funding Deribit widziałem tylko pośrednio, jako składnik potwierdzenia R6B na Deribit (wynik ujemny).
Różnicy fundingu między giełdami nie liczyłem. Moja wiedza o rynku sięga połowy 2026 roku, więc obejmuje część
holdoutu. DSR liczę z liczbą wszystkich prób programu.

Przed tym zapisem sprawdziłem tylko kompletność danych, bez stawek fundingu, sygnałów i zwrotów:
- Binance: świece dzienne BTCUSDT i ETHUSDT od 01.01.2020 do 31.05.2025 (1978 dni), w każdym dniu 3 rozliczenia
  fundingu (po 5934).
- Deribit: historię BTC-PERPETUAL i ETH-PERPETUAL pobrałem od 01.12.2019. Świece 1h są kompletne (48 216 na
  kontrakt), a zbudowane z nich świece dzienne UTC mają każdy z 1978 dni. Funding godzinowy ma 48 213 rekordów od
  01.12.2019 01:00 do 31.05.2025 23:00. Na obu kontraktach brakuje godzin 2020-08-27 06:00 i 07:00: tego dnia suma
  Deribit obejmuje 22 godziny, a silnik nie nalicza dwóch brakujących. Niczego nie uzupełniam.
- Sygnał ma pełne okno od 03.01.2020 na obu parach, bez przerw.

### Wspólne zasady rundy 15
- Dane badawcze do 31.05.2025, holdout zablokowany (także dla Deribit: pobieranie kończy się przed 01.06.2025).
  Decyzja na zamknięciu dnia UTC i wykonanie na otwarciu następnego dnia na obu giełdach. Świece Binance pochodzą
  z archiwum, świece dzienne Deribit z godzinowych (otwarcie pierwszej godziny dnia, zamknięcie ostatniej).
- Stawka rozliczona w chwili t jest znana na pierwszym zamknięciu dnia nie wcześniej niż t + 5 min (opóźnienie
  metryk giełdowych). Rozliczenia Binance z 00:00, 08:00 i 16:00 dnia d oraz godziny Deribit kończące się od 00:00
  do 23:00 dnia d są więc znane na zamknięciu dnia d, a rozliczenie z 00:00 dnia d + 1 dopiero dzień później.
  Sumuję stawki, a nie uśredniam, więc miara działa tak samo przy rozliczeniu co 8 godzin i co godzinę.
- Koszty: taker 0,05% od każdej transakcji na obu giełdach i poślizg 2 pb, rzeczywisty funding obu nóg (Binance co 8
  godzin, Deribit co godzinę), test z kosztami ×2.
- Rebalans z pasmem 20% nominału docelowego każdej nogi. Wejścia, wyjścia i zmiany kierunku zawsze się wykonują.
- Miara: zwrot ponad bony 3M (FRED DTB3, opóźnienie 1 dnia) od depozytu równego 50% nominału brutto, najwyżej cały
  kapitał; przy obu parach w pozycji jest to cały kapitał.
- Ocena jak w rundach 5–14: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 215), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Runner odmawia przebiegu, gdy któraś noga nie ma danych o fundingu.

### R15A — różnica fundingu Binance i Deribit na BTC i ETH
- Pary: BTCUSDT (Binance USDⓈ-M) z BTC-PERPETUAL (Deribit) oraz ETHUSDT z ETH-PERPETUAL.
- Sygnał: s = średnia z 3 ostatnich dni różnicy (suma stawek Binance znanych na zamknięciu dnia − suma stawek Deribit
  znanych na zamknięciu dnia), pomnożona przez 365. Dzień bez stawki którejkolwiek giełdy oznacza niepełne okno
  i brak sygnału.
- Stan pary: +1 = short Binance i long Deribit, gdy s − r > M; −1 = long Binance i short Deribit, gdy −s − r > M;
  r to rentowność bonów 3M używalna tego dnia. Pozycję zamykam, gdy nadwyżka trzymanej strony spadnie poniżej M/2.
  Sygnał przeciwnej strony od razu zmienia kierunek, a brak sygnału oznacza brak pozycji.
- Wielkość: każda noga 0,5 kapitału (Binance −0,5 × stan, Deribit +0,5 × stan), czyli przy obu parach 1× long i 1×
  short (dźwignia 2:1, jak w R6). Para jest bez pozycji w dniu bez świecy którejkolwiek nogi.
- M ∈ {2,5%; 5%; 10%} rocznie, jak w R2A. **3 warianty.** Kod: `cqs.strategies.funding_spread`,
  `cqs.research.run_round15`, testy `tests/test_round15.py`.
- Diagnostyka tych samych przebiegów (nie próby): udział dni w każdym stanie (całość i OOS), liczba wejść, średni
  nominał brutto w pozycji, przybliżony zysk brutto w OOS rozbity na cenę i funding każdej giełdy w latach (bez
  kosztów), wyniki roczne oraz korelacja dziennych zwrotów OOS z R6B i R9A.

### Przybliżenia i ryzyka poza backtestem
- Kontrakty Deribit są odwrotne (nominał w USD, rozliczenie w monecie). Jak w rundzie 6 traktuję ich P&L liniowo
  w USD, czyli zakładam depozyt zabezpieczony do USD; koszt tego zabezpieczenia pomijam.
- Noga Binance jest w USDT, noga Deribit w USD. Traktuję je jako równe; odchyleń USDT od USD nie modeluję.
- Depozyt musi leżeć na dwóch giełdach. Backtest zakłada jedną pulę kapitału i nie modeluje przesunięć środków między
  giełdami, niewypłacalności giełdy ani przerw w jej działaniu.
- Binance zawiesił większość usług w Polsce od 01.07.2026, a dostępność Deribit dla właściciela jest niepotwierdzona.
  Dodatni wynik potwierdzi mechanizm, ale nie da strategii wykonalnej dla właściciela. Wersja na dostępnych giełdach
  wymagałaby osobnej prerejestracji i własnych danych.

Razem 3 próby, więc N w programie wzrośnie z 212 do 215; runda 13, jeśli przebiegnie później, policzy N z rejestru
w chwili przebiegu (216). Jeśli R15A przejdzie wszystkie kryteria, będzie kandydatem, a holdout otworzę tylko za zgodą
właściciela. Jeśli da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie przejdzie DSR, nie nazwę jej kandydatem, a decyzję
o potwierdzeniu przedstawię właścicielowi. W przeciwnym razie przejdę do kolejnej rundy z nową prerejestracją, bez
strojenia M, okna, wielkości nogi ani pasma rebalansu tej rundy.

## Runda 16 — przechwycenie skrajnego fundingu: strona otrzymująca od h minut przed rozliczeniem do minuty po nim (prerejestracja 2026-11-29, przed jakimkolwiek testem tej rundy)

Runda 13 nadal czeka na dostęp do api.hyperliquid.xyz, runda 15 nie dała tropu, a właściciel polecił szukać dalej.
Runda 11 pokazała, że przy skrajnie ujemnym fundingu starszych tokenów short płacący ten funding tracił (R11A: Sharpe
−0,83), czyli funding przepłacał longów. Runda 16 sprawdza najkrótszy sposób zebrania tej płatności. Binance płaci
funding tylko pozycjom otwartym w chwili rozliczenia, a stawkę w dużej części widać wcześniej, bo wynika z indeksu
premii od poprzedniego rozliczenia:
- F = P + clamp(I − P, −0,05%, +0,05%), gdzie P to średnia indeksu premii z okresu z wagami 1, 2, …, n (rosnącymi
  w czasie), a I = 0,01% na 8 godzin, proporcjonalnie mniej przy krótszych okresach.
- Pozycja otwarta h minut przed rozliczeniem i zamknięta minutę po nim otrzymuje całą stawkę, a ryzyko ceny ponosi
  tylko przez h + 1 minut, a nie przez cały okres, jak w R11A.

Ryzyko jest takie, jak przy kupnie akcji tuż przed dniem dywidendy: w tych minutach cena może przesunąć się przeciw
pozycji o wartość płatności, gdy pozycje płacące zamykają się przed rozliczeniem albo gdy inni robią to samo, co ta
reguła. Hipoteza: przy stawkach od 0,5% za okres to przesunięcie i koszty nie zjadają całej płatności. Strona
otrzymująca wymaga kapitału i ryzyka ceny w mało płynnych minutach rozliczenia, a skrajne stawki występują na małych
kontraktach, na których duży kapitał arbitrażowy nie działa.

To hipoteza wynikająca z zasad giełdy i z wyniku R11A na tej samej populacji kontraktów. Wiem więc, że skrajny ujemny
funding przepłacał longów w horyzoncie dni, ale ruchu ceny w minutach wokół rozliczenia nie liczyłem. Znam publiczną
opinię, że przy wysokim fundingu cena przed rozliczeniem często idzie przeciw stronie otrzymującej, ale nie znam
wyników testu na tych danych. Moja wiedza o rynku sięga połowy 2026 roku, więc obejmuje część holdoutu. DSR liczę
z liczbą wszystkich prób programu.

Przed tym zapisem sprawdziłem tylko dane, bez cen w oknach transakcji i bez zwrotów:
- Kontrakty: 492 perpetuale USDⓈ-M z historią fundingu w magazynie, wszystkie notowane przed holdoutem, w tym
  wycofane. Jest 8772 rozliczeń przed 31.05.2025 23:00, przy których poprzednie rozliczenie było 1, 2, 4 lub
  8 godzin wcześniej i miało |F| ≥ 0,25% (połowa najmniejszego X). Warunek płynności (obrót co najmniej 20 mln USDT
  w ostatnim pełnym dniu UTC przed T − 30 min) spełnia 7211 z nich na 343 kontraktach: 393 w 2020, 2631 w 2021, 688
  w 2022, 992 w 2023, 739 w 2024 i 1768 do 31.05.2025. Poprzedni okres trwał 8 h w 4789 przypadkach, 4 h w 1933,
  2 h w 296 i 1 h w 193 (okresy 1 h są tylko w 2025).
- Świece 1m pobrałem wyłącznie dla dni potrzebnych tym rozliczeniom: transakcje od T − 30 min do T + 61 min, indeks
  premii od poprzedniego rozliczenia do T − 7 min. Transakcje: 4721 dni kontraktów, brakuje 1 (DOTECOUSDT
  20.02.2021, nie ma go też w pliku miesięcznym). Indeks premii: 3934 dni, z których 609 nie ma w plikach dziennych
  archiwum (588 z lutego 2021). Pliki miesięczne archiwum mają te dni w całości (sprawdzone na SXPUSDT i DOTECOUSDT,
  po 1440 minut na dzień), więc magazyn bierze je stamtąd i zapisuje to w manifeście. Po uzupełnieniu indeksowi
  premii nie brakuje żadnego dnia.
- Kompletność okien: okno indeksu premii jest pełne przy 7207 (h = 1) i 7208 (h = 30) z 7211 rozliczeń. Pozostałe
  (GASUSDT dwa razy, GLMUSDT, TUSDT) mają 95,6–99,6% minut, a żadne okno nie ma mniej niż 10 świec. Świeca wejścia, świeca
  w chwili rozliczenia i świeca wyjścia istnieją przy 7209 rozliczeniach. Dwa rozliczenia DOTECOUSDT (19.02.2021
  16:00 i 20.02.2021 00:00) nie mają świec od T do T + 61 min, więc transakcja w tych chwilach zakończy się wyjściem
  wymuszonym.
- Liczby transakcji wariantów (bez zwrotów): przy X 0,5% 1835 (h 1) i 2005 (h 30) na 213–225 kontraktach, przy X 1%
  809 i 881, przy X 2% 238 i 275. W OOS (01.2022–05.2025) jest ich odpowiednio 1549, 1670, 694, 761, 228 i 265.
  Longi stanowią 90–99% transakcji.
- Wzór przewidywanej stawki sprawdziłem na BTCUSDT i ETHUSDT w okresie 26.02–15.03.2024: po 53 rozliczenia, stawki
  0,019–0,102%, w tym okresie żaden nie jest kandydatem (w całym okresie są nimi 13 razy). Korelacja przewidywania
  ze stawką rozliczoną wynosi 0,9985 przy h = 1 min (mediana błędu 3–4 × 10⁻⁶) i 0,96 przy h = 30 min (mediana
  błędu ok. 1,9 × 10⁻⁵).

### Wspólne zasady rundy 16
- Dane badawcze do 31.05.2025: rozliczenia przed 31.05.2025 23:00, więc okno wyjścia kończy się przed holdoutem.
  Holdout jest zablokowany, a magazyn minutowy odrzuca dni od 01.06.2025 przed zapytaniem.
- Uniwersum punktowe w czasie: kontrakty z historią fundingu notowane przed holdoutem, w tym wycofane. Rozliczenie T
  jest kandydatem, gdy poprzednie rozliczenie t_prev było 1, 2, 4 lub 8 godzin wcześniej, a obrót kontraktu
  w ostatnim pełnym dniu UTC przed T − 30 min wyniósł co najmniej 20 mln USDT.
- Decyzja zapada w chwili T − h. Stawka z t_prev jest wtedy znana, bo rozliczono ją co najmniej godzinę wcześniej.
  Przewidywana stawka F̂ korzysta tylko ze świec indeksu premii 1m otwartych od t_prev, których zamknięcie + 5 min
  ≤ T − h (opóźnienie metryk giełdowych). P to średnia ich zamknięć z wagą równą pozycji minuty w okresie (1, 2, …;
  luka nie przesuwa wag późniejszych świec), a F̂ = P + clamp(I − P, −0,05%, +0,05%), I = 0,01% × okres/8 h. Przy
  mniej niż 10 świecach decyzji nie ma.
- Wejście następuje po otwarciu świecy 1m z T − h, czyli pierwszej otwartej w [T − h, T − 1 min]; bez niej
  transakcji nie ma. Wyjście następuje po otwarciu świecy z T + 1 min, czyli pierwszej w [T + 1 min, T + 61 min].
  Bez takiej świecy wyjście jest wymuszone po otwarciu następnej zapisanej świecy albo po ostatnim zapisanym
  zamknięciu, z poślizgiem 2%, jak przy wycofaniu kontraktu w silniku.
- Wynik transakcji jako ułamek nominału wejścia: zmiana ceny + stawka rozliczona w T od nominału w chwili rozliczenia
  − koszty obu nóg. Koszty: taker 0,05% i poślizg 10 pb (BTCUSDT i ETHUSDT: 2 pb) od każdej nogi, test z kosztami ×2.
- Wielkość: 0,1 kapitału na transakcję, najwyżej 1,0 łącznie w jednej chwili rozliczenia; przy więcej niż
  10 transakcjach wszystkie zmniejszam równo. Zwrot dnia to suma wyników transakcji z rozliczeniem w tym dniu UTC,
  bez kapitalizacji w ciągu dnia.
- Miara: zwrot ponad bony 3M (FRED DTB3, opóźnienie 1 dnia) od depozytu równego 50% nominału przez minuty trzymania
  pozycji.
- Ocena jak w rundach 5–15: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 221), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Runner odmawia przebiegu, gdy któryś kontrakt kandydujący nie ma pliku świec 1m.

### R16A — skrajny funding zbierany wokół rozliczenia
- Transakcja przy rozliczeniu T następuje, gdy |stawka z t_prev| ≥ X/2 oraz |F̂| ≥ X z tym samym znakiem co stawka
  z t_prev. Strona otrzymująca to long przy ujemnej F̂ i short przy dodatniej.
- X ∈ {0,5%; 1%; 2%} za okres rozliczenia, h ∈ {1; 30} minut. **6 wariantów.** Kod: `cqs.strategies.funding_capture`,
  `cqs.data.minute_windows`, `cqs.research.run_round16`, testy `tests/test_round16.py`.
- Diagnostyka tych samych przebiegów (nie próby): liczba transakcji i rozliczeń bez indeksu premii, średnie składniki
  wyniku transakcji (funding, cena do rozliczenia, cena po rozliczeniu, koszty) w całości i w OOS, w latach i według
  okresu rozliczenia, mediana stosunku stawki rozliczonej do przewidywanej i zgodność znaku, kontrakty o największym
  udziale, wyjścia wymuszone, wyniki roczne OOS oraz korelacja dziennych zwrotów OOS z R9A i R11A.

### Przybliżenia i ryzyka poza backtestem
- Wypełnienie: backtest wchodzi i wychodzi po otwarciu świecy 1m z poślizgiem 10 pb. W minucie przed rozliczeniem
  na małym kontrakcie spread i wpływ zlecenia mogą być większe, a test kosztów ×2 obejmuje tylko część tego ryzyka.
  Pojemność jest mała: 0,1 kapitału na transakcję na kontraktach z obrotem od 20 mln USDT dziennie.
- Chwila rozliczenia: giełda może zapisać pozycje z kilkusekundowym przesunięciem. Zapas wynosi minutę z każdej
  strony.
- Stawka rozliczona może być ograniczona limitem giełdy, a okres rozliczeń może się zmienić. Wynik liczę ze stawki
  rzeczywiście rozliczonej, a decyzję z przewidywanej.
- Indeks premii z archiwum to zamknięcie minuty, a giełda uśrednia go co kilka sekund. Przybliżenie sprawdziłem
  wyżej na BTC i ETH.
- Binance zawiesił większość usług w Polsce od 01.07.2026. OKX liczy funding według podobnego wzoru, ale z własnym
  indeksem premii i okresami, a jego API daje historię fundingu tylko za ok. 3 miesiące. Dodatni wynik potwierdzi
  mechanizm na Binance, ale nie da strategii wykonalnej dla właściciela. Wersja na OKX wymagałaby osobnej
  prerejestracji i potwierdzenia na paper tradingu.

Razem 6 prób, więc N w programie wzrośnie z 215 do 221; runda 13, jeśli przebiegnie później, policzy N z rejestru
w chwili przebiegu (222). Jeśli R16A przejdzie wszystkie kryteria, będzie kandydatem, a holdout otworzę tylko za zgodą
właściciela. Jeśli da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie przejdzie DSR, nie nazwę jej kandydatem, a decyzję
o potwierdzeniu przedstawię właścicielowi. W przeciwnym razie przejdę do kolejnej rundy z nową prerejestracją, bez
strojenia X, h, filtra X/2, progu płynności ani wielkości transakcji tej rundy.

## Runda 17 — ruch ceny w sekundach po rozliczeniu skrajnego fundingu: strona płacąca od d sekund do minuty po rozliczeniu (prerejestracja 2026-11-29, przed jakimkolwiek testem tej rundy)

Runda 16 nie dała kandydata, ale jej diagnostyka pokazała silny i regularny ruch ceny. W minucie po rozliczeniu cena
strony otrzymującej skrajny funding spadała średnio o 101–103% wypłaconej stawki: przy X = 0,5%, 1% i 2% w OOS
o 1,16%, 1,63% i 2,15%, od pierwszej transakcji minuty rozliczenia do pierwszej transakcji minuty następnej. Funding
Binance nalicza się według pozycji z chwili rozliczenia. W surowych plikach archiwum czas naliczenia (calc_time)
odbiega od pełnej godziny najwyżej o 47 ms (99,9% przypadków do 27 ms; próbka 49 298 rozliczeń). Pozycja otwarta
sekundę po rozliczeniu nie płaci więc stawki. Jeśli spadek nie następuje w całości w pierwszych milisekundach,
strona płacąca (short przy ujemnym fundingu, long przy dodatnim) otwarta d sekund po rozliczeniu i zamknięta minutę
po nim zarabia jego resztę bez płacenia fundingu.

Uzasadnienie: przed rozliczeniem cena zawiera płatność, jak akcja przed dniem dywidendy, a po rozliczeniu płatności
już nie ma. Strona płacąca często zamyka pozycje przed rozliczeniem, żeby nie płacić, i odtwarza je po nim. To
odtwarzanie może przesuwać cenę przez kilka lub kilkadziesiąt sekund, a nie w jednej chwili.

Hipoteza wynika wprost z diagnostyki rundy 16 na tych samych danych i w tym samym okresie OOS. Wiem więc, że
w minucie po rozliczeniu cena spada średnio o ok. wartość stawki, ale nie wiem, w której części tej minuty. Wyjście
po 60 sekundach wybrałem dlatego, że tyle mierzyła runda 16. Test nie jest więc ślepy wobec głównego efektu, a jego
niewiadomą jest to, ile ruchu zostaje po d sekundach przy wypełnieniu po cenie bid lub ask. Dlatego nawet wynik
spełniający wszystkie kryteria uznam tylko za kandydata do potwierdzenia na danych spoza tego okresu (holdout za
zgodą właściciela albo handel papierowy). Moja wiedza o rynku sięga połowy 2026 roku. DSR liczę z liczbą wszystkich
prób programu.

Przed tym zapisem sprawdziłem tylko dane, bez cen transakcji i bez zwrotów:
- Zdarzenia: przy X = 0,5% jest ich 1835 na 213 kontraktach (90 w 2020, 196 w 2021, 218 w 2022, 397 w 2023, 223
  w 2024 i 711 do 31.05.2025), przy X = 1% 809, a przy X = 2% 238; w OOS odpowiednio 1549, 694 i 228. Shorty
  stanowią 92%. To te same rozliczenia, które R16A brała przy h = 1 min.
- Transakcje: pobrałem dzienne pliki aggTrades dla 967 dni kontraktów i zapisałem transakcje z okien [T − 2 min,
  T + 10 min], razem 38,9 mln. Archiwum nie ma 4 dni (DGBUSDT 02.04.2024, HNTUSDT 21.03.2023, LINAUSDT
  28.03.2025, LUNAUSDT 13.05.2022), a w 7 innych oknach nie było żadnej transakcji (AMBUSDT 21.02.2025 dwa razy,
  FTTUSDT 14.11.2022, LUNAUSDT 12.05.2022 16:00, RAYUSDT 15.11.2022, VIDTUSDT 14.04.2025 dwa razy), czyli
  w okresach zawieszeń i wycofań kontraktów. Tych 11 zdarzeń nie dało się zagrać, więc są pomijane.
- Przy pozostałych 1824 zdarzeniach pierwsza transakcja po rozliczeniu przychodzi w medianie 9 ms po pełnej
  godzinie (90% do 0,6 s, wszystkie do 10 s). Wypełnienie wejścia po właściwej stronie w ciągu 30 s istnieje przy
  wszystkich 1824 zdarzeniach, dla d = 1 s i d = 10 s, a wypełnienie wyjścia w [T + 60 s, T + 120 s] także przy
  wszystkich.

### Wspólne zasady rundy 17
- Dane badawcze do 31.05.2025: zdarzenia przed 31.05.2025 23:00, a okno transakcji kończy się 10 minut po
  rozliczeniu. Holdout jest zablokowany, a magazyn transakcji odrzuca okna sięgające 01.06.2025.
- Zdarzenia to dokładnie transakcje R16A przy h = 1 min (to samo uniwersum, płynność, filtr X/2 i stawka
  przewidywana z indeksu premii znanego w chwili T − 1 min, z opóźnieniem 5 minut), ze stroną odwróconą: short,
  gdy F̂ < 0, i long, gdy F̂ > 0.
- Wejście: zlecenie rynkowe w chwili T + d. Sprzedaż wypełnia się po cenie pierwszej transakcji od T + d, w której
  agresorem był sprzedający (cena bid), a kupno po cenie pierwszej transakcji z agresorem kupującym (cena ask). Bez
  takiej transakcji w ciągu 30 sekund pozycji nie ma.
- Wyjście: zlecenie rynkowe w chwili T + 60 s, wypełnione tak samo pierwszą transakcją po właściwej stronie w ciągu
  60 sekund. Bez niej wyjście jest wymuszone po ostatniej zapisanej transakcji okna (do T + 10 min), z poślizgiem 2%.
- Wynik transakcji: zmiana ceny między wypełnieniami − koszty obu nóg (taker 0,05% i poślizg 10 pb, dla BTCUSDT
  i ETHUSDT 2 pb), test z kosztami ×2. Funding nie występuje, bo pozycja otwiera się po naliczeniu i zamyka na długo
  przed następnym rozliczeniem.
- Wielkość, zwrot dnia i miara jak w rundzie 16: 0,1 kapitału na transakcję, najwyżej 1,0 w jednej chwili
  rozliczenia, zwrot ponad bony 3M od depozytu 50% nominału przez czas trzymania pozycji.
- Ocena jak w rundach 5–16: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 227), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Runner odmawia przebiegu, gdy kontrakt ze zdarzeniem nie ma pliku okien transakcji.

### R17A — strona płacąca w sekundach po rozliczeniu
- X ∈ {0,5%; 1%; 2%} za okres rozliczenia, d ∈ {1; 10} sekund. **6 wariantów.** Kod: `cqs.data.agg_windows`,
  `cqs.strategies.ex_funding`, `cqs.research.run_round17`, testy `tests/test_round17.py`.
- Diagnostyka tych samych przebiegów (nie próby): podział ruchu ceny na odcinki od ostatniej transakcji przed T do
  pierwszej po T, od niej do wejścia i od wejścia do wyjścia (średnio i względem stawki), opóźnienie pierwszej
  transakcji po T i wejścia, pominięte zdarzenia, wyjścia wymuszone, wyniki w latach i według okresu rozliczenia,
  kontrakty o największym udziale oraz korelacja dziennych zwrotów OOS z R9A i R16A.

### Przybliżenia i ryzyka poza backtestem
- Opóźnienie i konkurencja: d = 1 s wymaga serwera blisko giełdy, a w tych sekundach handlują też szybsze firmy.
  Wypełnienie po cenie najbliższej transakcji po właściwej stronie zakłada, że zlecenie trafi na tę cenę. Poślizg
  10 pb ma pokryć głębokość, ale w sekundach po rozliczeniu księga może być płytka.
- Archiwum aggTrades zawiera transakcje, nie księgę zleceń: cena bid lub ask to cena najbliższej transakcji po danej
  stronie, a nie kwotowanie w chwili zlecenia.
- Zakładam, że funding nalicza się według pozycji z chwili calc_time (najwyżej 47 ms po pełnej godzinie). Gdyby
  giełda zapisywała pozycje później, pozycja przy d = 1 s mogłaby zapłacić stawkę; d = 10 s daje zapas.
- Binance zawiesił większość usług w Polsce od 01.07.2026, a OKX nalicza funding według własnych zasad. Dodatni wynik
  potwierdzi mechanizm na Binance, a wersja na OKX wymagałaby osobnej prerejestracji, własnych danych i potwierdzenia
  na paper tradingu.

Razem 6 prób, więc N w programie wzrośnie z 221 do 227; runda 13, jeśli przebiegnie później, policzy N z rejestru
w chwili przebiegu (228). Jeśli R17A przejdzie wszystkie kryteria, będzie kandydatem do potwierdzenia, a holdout
otworzę tylko za zgodą właściciela. Jeśli da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie przejdzie DSR, nie nazwę
jej kandydatem, a decyzję o potwierdzeniu przedstawię właścicielowi. W przeciwnym razie przejdę do kolejnej rundy
z nową prerejestracją, bez strojenia X, d, czasu wyjścia, okien wypełnień ani wielkości transakcji tej rundy.

## Runda 18 — short nowego kontraktu w godzinach po debiucie: od e minut po starcie notowań do doby po nim (prerejestracja 2026-11-29, przed jakimkolwiek testem tej rundy)

R9A wchodzi w short na otwarciu dnia D0 + 2, a R12A na otwarciu D0 + 1. Obie łapią spadek nowych kontraktów
w kolejnych 30 dniach, ale żadna nie obejmuje samego pierwszego dnia od startu notowań. Hipoteza: spadek zaczyna się już
w godzinach po debiucie, bo wtedy na rynek trafia podaż, która wcześniej nie była płynna (airdropy, Launchpool,
odblokowane przydziały, zapasy animatorów rynku), na Binance pierwszy raz można zająć krótką pozycję (Miller 1977, jak
w R8B), a emocje startu notowań wygasają. Ryzyko: pierwsze godziny mają też najsilniejsze squeezy i najpłytsze księgi
zleceń.

To hipoteza inspirowana danymi: przenosi linię R7C–R12A (short nowych kontraktów) na pierwszą dobę, a wspiera ją
publiczna wiedza o spadkach nowych tokenów w latach 2024–2025. Moja wiedza o rynku sięga połowy 2026 roku. DSR liczę
z liczbą wszystkich prób programu. Nawet wynik spełniający wszystkie kryteria uznam tylko za kandydata do potwierdzenia
(holdout za zgodą właściciela albo handel papierowy). R18A nie zastępuje R9A w jej prerejestrowanym teście końcowym.

Przed tym zapisem sprawdziłem tylko dane, bez cen po starcie notowań i bez zwrotów:
- Wszystkie 470 debiutów R9A (257 z puli R7C i 213 z R8B) mają świece 1m z dnia debiutu i dnia następnego, bez
  brakującego dnia. Start notowań wypada o pełnej godzinie w 42% przypadków, o wpół do w 35%, w pozostałych 23%
  o innej minucie, zwykle między 7:00 a 15:00 UTC.
- Obrót przed wejściem: mediana 4,0 mln USDT w pierwszych 30 minutach (próg 2 mln USDT przechodzi 322 debiuty,
  292 w okresie OOS, w latach 2020–2021 tylko 30) i 24,6 mln USDT w pierwszych 240 minutach (438 debiutów, 334 w OOS).
- Funding od startu: co 4 godziny w 251 kontraktach, co 8 godzin w 219. Wejście w ciągu 60 sekund po rozliczeniu
  wypada w 25 debiutach przy e = 30 i w 42 przy e = 240, wyjście w 5.
- W żadnej dobie nie startuje więcej niż 5 kontraktów, więc limit 1,0 kapitału nie powinien wiązać.

### Wspólne zasady rundy 18
- Dane badawcze do 31.05.2025, holdout zablokowany; debiut, którego wyjście sięgałoby 01.06.2025, jest pomijany.
- Zdarzenia: 470 debiutów R9A (wspólna pula R7C i R8B z ich definicjami i wyłączeniami). Start notowań T0 to otwarcie
  pierwszej świecy 1m z transakcjami w dniu debiutu (świece 1m perpetual USDⓈ-M z archiwum Binance, dni D0 i D0 + 1,
  dzień bez pliku dziennego z pliku miesięcznego).
- Decyzja w chwili T0 + e: obrót ze świec otwartych w [T0, T0 + e), wszystkich zamkniętych przed decyzją, wynosi co
  najmniej 2 mln USDT.
- Wejście: sprzedaż zleceniem rynkowym po otwarciu świecy T0 + e (pierwszej świecy od tej chwili w ciągu 30 minut;
  bez niej pozycji nie ma).
- Wyjście: kupno po otwarciu świecy T0 + 1435 minut (5 minut przed pełną dobą, żeby start o godzinie rozliczenia nie
  stawiał wyjścia na następnym rozliczeniu), albo stop: po zamknięciu świecy 1m na poziomie co najmniej (1 + k) × cena
  wejścia kupno po otwarciu następnej świecy z dodatkowym poślizgiem 1%. Bez świecy do wyjścia pozycja zamyka się po
  ostatnim zamknięciu przed nim z kosztem wyjścia wymuszonego (2%).
- Wielkość: 0,1 kapitału na short, najwyżej 1,0 naraz (short ponad limit przepada), bez zabezpieczenia.
- Koszty: taker 0,05% i poślizg 20 pb na każdej nodze (dwa razy więcej niż 10 pb rund dziennych, bo w dniu debiutu
  księgi są płytsze), test z kosztami ×2 (poślizg 40 pb, dodatek stopu 2%).
- Funding: short otrzymuje rozliczoną stawkę (płaci ujemną) przy każdym rozliczeniu, w którym trzyma pozycję, według
  ceny z chwili rozliczenia. Rozliczenie w chwili wejścia albo wyjścia lub do 60 sekund przed nim liczę tylko wtedy,
  gdy obciąża short, bo Binance nalicza funding z odchyleniem do 15 sekund, a OKX do minuty (wniosek z rundy 17).
- Zwrot dzienny: każdy short wyceniany o północy UTC, koszty w dniu wejścia i wyjścia, funding w dniu rozliczenia.
  Miara: zwrot ponad bony 3M od depozytu 50% nominału przez czas trzymania pozycji.
- Ocena jak w rundach 5–17: walk-forward 24/3 od 01.2020 (OOS 01.2022–05.2025), PBO (CSCV, 16 bloków), koszty ×2,
  obsunięcie ≤ 25%, Sharpe ≥ 0 w hossie, bessie i konsolidacji (reżim bez pozycji liczę jako Sharpe 0), Sharpe OOS
  ≥ 1 i wyższy niż benchmarki, DSR ≥ 0,95 z wariancją 1/T i N = wszystkie próby programu (po tej rundzie 231), co
  wymaga Sharpe OOS ok. 2,1 rocznie.
- Runner odmawia przebiegu, gdy któryś debiut nie ma świec 1m albo historii fundingu.

### R18A — short w godzinach po debiucie
- e ∈ {30; 240} minut, k ∈ {bez stopu; 0,5}. **4 warianty.** Kod: `cqs.data.minute_windows` (osobny magazyn
  `1m_listing`), `cqs.strategies.listing_day`, `cqs.research.run_round18`, testy `tests/test_round18.py`.
- Diagnostyka tych samych przebiegów (nie próby): ruch ceny dla shortu od startu notowań do wejścia i od wejścia do
  wyjścia, udział fundingu i kosztów, wyniki w latach i według puli (R7C, R8B), stopy i wyjścia wymuszone, kontrakty
  o największym udziale oraz korelacja dziennych zwrotów OOS z R9A i R12A.

### Przybliżenia i ryzyka poza backtestem
- Wypełnienie po otwarciu świecy 1m: archiwum nie zawiera księgi zleceń. Poślizg 20 pb ma pokryć spread i głębokość
  w dniu debiutu, ale w pierwszej godzinie bywają szersze; sprawdza to test z kosztami ×2.
- Ograniczenia na starcie: Binance bywa, że ogranicza dźwignię i wielkość pozycji na nowych kontraktach. Przy 0,1
  kapitału małego rachunku nie powinno to wiązać, ale archiwum tego nie pokazuje.
- Wykonalność: Binance zawiesił większość usług w Polsce od 01.07.2026. Publiczne dane historyczne OKX (świece 1m
  i funding kontraktów swap od ok. 10.2021, także wycofanych) są osiągalne z tego środowiska, więc dodatni wynik da się
  powtórzyć na debiutach OKX w osobnej prerejestracji, a potem na handlu papierowym.
- Zwroty R18A i R9A dotyczą innych dni życia kontraktu, ale wspólnego mechanizmu i tej samej koncentracji debiutów
  w latach 2024–2025.

Razem 4 próby, więc N w programie wzrośnie z 227 do 231; runda 13, jeśli przebiegnie później, policzy N z rejestru
w chwili przebiegu (232). Jeśli R18A przejdzie wszystkie kryteria, będzie kandydatem do potwierdzenia, a holdout otworzę
tylko za zgodą właściciela. Jeśli da Sharpe OOS ≥ 1 i obsunięcie do 25%, ale nie przejdzie DSR, nie nazwę jej
kandydatem, a decyzję o potwierdzeniu przedstawię właścicielowi. W przeciwnym razie przejdę do kolejnej rundy z nową
prerejestracją, bez strojenia e, czasu wyjścia, stopu, progu obrotu, poślizgu ani wielkości pozycji tej rundy.

## Runda 19 — replikacja R9A na OKX: ta sama reguła na nowych kontraktach USDT drugiej giełdy (prerejestracja 2026-11-29, przed jakimkolwiek przebiegiem reguły na danych OKX)

R9A pozostaje jedynym tropem programu (Sharpe OOS 1,30, obsunięcie −24,5%, bez przejścia DSR i PBO). Runda 13
(replikacja na Hyperliquid) nadal czeka, bo proxy środowiska blokuje api.hyperliquid.xyz. OKX publikuje za to
archiwum dzienne wszystkich kontraktów swap, także wycofanych, osiągalne z tego środowiska. To runda potwierdzająca,
nie szukanie kandydata: jedna próba, reguła R9A przeniesiona bez strojenia, z dwiema zmianami wymuszonymi przez rynek
(próg obrotu i koszty), ustalonymi z faktów o danych, bez żadnych zwrotów.

Co zrobiłem przed tym zapisem: pobrałem archiwum (niżej) i policzyłem wyłącznie liczności, pokrycie, nazwy i wartości
kontraktów, wolumeny (stosunek wolumenu OKX do Binance, wolumen dnia D0 + 1 zdarzeń, już po ustaleniu progu), zgodność
dnia D0 z datą notowania z API OKX, liczbę członków koszyka oraz poziom ceny w dniu debiutu (do sprawdzenia wartości
kontraktu). Nie liczyłem żadnej zmiany ceny po zdarzeniach ani wyniku żadnej reguły na danych OKX.

### Dane i ich kontrola
- Źródło: pliki dzienne OKX z www.okx.com/cdn/okex/traderecords (świece 1m `allswap-candlesticks` i rozliczenia
  `allswap-fundingrates`). API historii (api/v5/public/market-data-history) wskazuje adresy static.okx.com, które proxy
  blokuje, a te same ścieżki pod www.okx.com/cdn działają. OKX nie publikuje sum kontrolnych, więc SHA-256 każdego pliku
  zapisuję w manifeście. Klient: `cqs.data.okx`.
- Plik z datą D obejmuje doby UTC+8, czyli [D − 8 h, D + 16 h) UTC, więc dzień UTC składam z dwóch plików. Ostatni plik
  bez godzin holdoutu to 31.05.2025, a plik z 01.06.2025 zawiera już holdout i nie został pobrany. Pełne dni UTC:
  01.09.2021–30.05.2025. Pobrane: 1369 plików świec (żadnego braku) i 1261 plików fundingu; brakuje 108 plików fundingu
  z okresu 01.10.2021–16.01.2022, więc zdarzenia zaczynają się 17.01.2022.
- Nazwy: pliki do 20.08.2023 włącznie mają inny format niż późniejsze. Podają wolumen tylko w kontraktach, a swapy
  później wycofane oznaczają przyrostkiem „#OLD#<ms>” (stara LUNA: „-OLD”). Pliki od 21.08.2023 podają też wolumen
  w walucie bazowej i kwotowanej, a nazwy bez przyrostka. Kontrakt to więc okres notowań rodziny (nazwa bez
  przyrostka): 41 swapów zmienia nazwę na granicy formatu i łączę je w jeden kontrakt. Przerwa dłuższa niż 7 dni bez
  świec zaczyna nowy okres notowań, który nigdy nie jest zdarzeniem. Są trzy takie przypadki: ENJ (ponowne notowanie),
  LUNA (nowa LUNA po starej) i ZK (kontrakt przedrynkowy, potem zwykły swap).
- Obrót w USDT = ctVal × Σ wolumen × (O + H + L + C) / 4 świec 1m, jednym wzorem dla całego okresu. Wartość kontraktu
  ctVal biorę z ilorazu wolumenu w walucie bazowej przez wolumen w kontraktach po zmianie formatu. Mam ją dla 300
  kontraktów USDT, każda jest potęgą dziesięciu, a największe dzienne odchylenie wynosi 1,1%. Wzór różni się od obrotu
  podanego w plikach o 0,008% (mediana) i o 0,11% (99. percentyl).
- Kontrakty zakończone przed zmianą formatu nie mają ctVal w plikach, a API OKX podaje tylko kontrakty notowane dziś.
  Ich ctVal szacuję jako potęgę dziesięciu najbliższą ilorazowi ρ / mediana(wolumen kontraktowy × cena / obrót tokena
  na Binance). Tu ρ = 0,206 to mediana stosunku obrotu OKX do Binance przed zmianą formatu, wyznaczona dla kontraktów ze
  znanym ctVal. Na 107 takich kontraktach oszacowanie trafia w 92,5%. Szacuję tak 5 kontraktów: starą LUNA (0,1), ANC
  (1), SRM (1), SC (100) i XEM (10). Żaden z nich nie jest zdarzeniem, ale stara LUNA wchodzi do koszyka. Pozostałe 27
  kontraktów bez ctVal nie ma odpowiednika w danych Binance. Ich obrót jest nieznany, więc nie wchodzą do koszyka i nie
  są handlowane.
- Funding: rozliczenie rodziny przypisuję kontraktowi notowanemu w tej chwili. Znaczniki czasu wypadają 0–8 s po
  pełnej godzinie, więc zaokrąglam je do godziny i dodaję sekundę, jak w rundzie 13. Dodatnia stawka oznacza, że long
  płaci shortowi. 201 rozliczeń bez notowanego kontraktu pomijam. Wszystkie 160 kontraktów zdarzeń ma funding.
- Zgodność dat: dla 104 ze 108 rodzin notowanych dziś i debiutujących w oknie D0 jest dniem listTime z API. Różnice to
  FET, OL i PIPPIN (kontrakt założony na nowo po oknie, dane ciągłe) oraz ZK (okres przedrynkowy).

### Wspólne zasady rundy 19
- Decyzja na zamknięciu dnia UTC i wykonanie na otwarciu następnego dnia. Silnik jak w rundach 7–13: pasmo rebalansu 20%
  wagi docelowej, wejścia i wyjścia zawsze się wykonują, a brak świecy wymusza wyjście z poślizgiem 2%.
- Koszty: taker 0,05% za stronę (podstawowy próg OKX dla swapów USDT) i poślizg 20 pb na każdym kontrakcie, czyli dwa
  razy więcej niż dla altcoinów na Binance, jak w rundzie 13. Do tego rzeczywisty funding OKX i test z kosztami ×2.
  Runner odmawia przebiegu, gdy któryś handlowany kontrakt nie ma fundingu.
- Miara jak w rundach 7–13: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.

### R19A — reguła R9A na nowych kontraktach USDT OKX
- Zdarzenie: pierwszy dzień UTC D0 z transakcją w pierwszym okresie notowań rodziny swapów USDT, gdy
  17.01.2022 ≤ D0 ≤ 28.05.2025. Decyzja zapada na zamknięciu D0 + 1, a wejście na otwarciu D0 + 2, jeszcze w danych.
- Wyłączenia: rodzina ze świecą w pierwszym pełnym dniu plików (mogła być notowana wcześniej), BTC, stablecoiny oraz
  stare tokeny. Stary token to taki, dla którego swap OKX z depozytem USD lub USDC albo kontrakt USDⓈ-M USDT na Binance
  był notowany wcześniej niż 30 dni przed D0, albo którego kontrakt Binance jest nową nazwą starego tokena (RENAMES).
  Mapowanie nazw: token + USDT, a także z przedrostkiem 1000, 1000000 lub 1M; liczy się najwcześniejsze dopasowanie.
  Liczby: 331 rodzin. Wyłączam 105 notowanych od pierwszego dnia (w tym BTC), 16 sprzed okna, 2 po oknie, 2 stablecoiny,
  1 z wcześniejszym swapem USD, 4 nowe nazwy starych tokenów i 37 starych tokenów. Zostaje 160 zdarzeń: 18 w 2022 r.,
  34 w 2023 r., 69 w 2024 r. i 39 w 2025 r. Nazwy bez dokładnego odpowiednika, dla których Binance ma kontrakt
  o podobnej nazwie, wypisuję w raporcie, ale reguły nie zmieniam.
- Wejście: na zamknięciu D0 + 1, gdy obrót dnia D0 + 1 wynosi co najmniej 6 mln USDT, z wykonaniem na otwarciu D0 + 2.
  To próg R9A (20 mln USDT) pomnożony przez 0,318 i zaokrąglony do miliona. 0,318 to mediana stosunku dziennego obrotu
  OKX do obrotu tego samego tokena na Binance w latach 2022–2025 dla 234 kontraktów ze znanym ctVal i odpowiednikiem na
  Binance (rozstęp międzykwartylowy 0,23–0,44). Liczbę zdarzeń z progiem policzyłem dopiero po jego ustaleniu: obrót
  znam dla 152 zdarzeń, jego mediana to 83 mln USDT, a próg przechodzi 128 (8 w 2022 r., 22 w 2023 r., 59 w 2024 r.
  i 39 w 2025 r.). Jednego dnia zapadają najwyżej 3 decyzje.
- Rozmiar, limity i wyjście jak w wariancie R9A z testu końcowego. Short ma −0,05 kapitału, najwyżej 20 naraz.
  Pierwszeństwo ma większy obrót, a zdarzenie bez wolnego miejsca przepada. Pozycja trwa 30 dni. Stop działa przy
  zamknięciu dnia co najmniej 2 × cena wejścia (k = 1,0), z zamknięciem na następnym otwarciu, bez ponownego shortu
  tego kontraktu.
- Zabezpieczenie: koszyk równoważony o tym samym nominale co shorty, z 20 największych kontraktów USDT OKX według
  średniego obrotu z 30 dni (co najmniej 6 mln USDT, co najmniej 90 dni notowań). BTC i stablecoiny usuwam po
  rankingu, jak w koszyku rundy 8 użytym przez R9A. Członek koszyka shortowany danego dnia z niego wypada, a bez
  członków koszyka nie ma shortów. Od 17.01.2022 koszyk ma medianowo 19 członków, najmniej 18.
- **1 wariant**, bez walk-forward: reguła została ustalona w rundzie 9 na danych Binance, więc cały okres OKX jest dla
  niej poza próbą. Kod: `cqs.data.okx`, `cqs.strategies.okx_listings`, `cqs.research.run_round19`, testy
  `tests/test_round19.py`.

### Ocena rundy 19
- Najpierw podaję liczby kontraktów, zdarzeń, wyłączeń, przejść filtra obrotu i braków danych.
- Potem podaję:
  - Sharpe zwrotu ponad bony od pierwszego dnia z pozycją, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne oraz reżimy z dziennego zamknięcia BTC-USDT-SWAP (definicje jak w poprzednich rundach);
  - PSR względem zera oraz DSR z wariancją 1/T i N = wszystkie próby programu (dla porządku);
  - korelację dziennych zwrotów z R9A (research/results/R9A_oos.csv) we wspólnym okresie;
  - liczbę stopów;
  - podział transakcji na zdarzenia, przy których kontrakt Binance był już notowany w chwili decyzji, i pozostałe
    (diagnostyka tego samego przebiegu).
- Przebieg kontrolny (diagnostyka, nie próba): ten sam przebieg, w którym 27 kontraktów bez ctVal dostaje górne
  oszacowanie. Jest to największa potęga dziesięciu, przy której wartość kontraktu w dniu debiutu nie przekracza
  największej takiej wartości wśród kontraktów ze znanym ctVal (10^1,216 ≈ 16 USD). Wtedy 8 zdarzeń bez ctVal może
  wejść w grę, próg przechodzi 131 zdarzeń, a SWRV (48 dni) i TORN (78 dni) wchodzą do koszyka w 2022 r.
- Reguła rozstrzygnięcia, w tej kolejności:
  1. Brak plików w oknie zdarzeń albo więcej niż 10% zdarzeń bez ctVal (teraz 8 ze 160, czyli 5%) oznacza ryzyko
     danych. Zdarzenia bez ctVal to swapy wycofane od 2 tygodni do 12 miesięcy po debiucie. Ich pominięcie
     prawdopodobnie działa przeciw shortom.
  2. Mniej niż 30 shortów to wynik za mały na wniosek.
  3. Sharpe ponad bony ≤ 0 oznacza brak replikacji.
  4. Sharpe > 0 z PSR(0) ≥ 0,90 i dodatnim Sharpe przy kosztach ×2 oznacza replikację.
  5. Pozostałe przypadki są nierozstrzygnięte.

  Jeśli przebieg kontrolny daje inny werdykt, ostateczny werdykt to ryzyko danych.
- Zdarzenia OKX w dużej części dotyczą tych samych tokenów co zdarzenia R9A na Binance, w tych samych dniach. Replikacja
  sprawdza więc przede wszystkim inną giełdę (ceny, koszty i funding OKX), a nie całkiem inne tokeny. Podział transakcji
  pokaże część bez kontraktu Binance w chwili decyzji.
- R19A nie jest kandydatem, niezależnie od wyniku. Replikacja wzmocni argument za testem końcowym R9A i za handlem
  papierowym tej reguły na OKX, a jej brak osłabi trop R9A. W obu przypadkach decyzję o R9A podejmuje właściciel.
  Wspólna strategia Binance + OKX wymagałaby osobnej prerejestracji. Czy i na jakich warunkach OKX oferuje swapy
  klientom z Polski, sprawdzę przed jakimkolwiek handlem papierowym na tej giełdzie.

Razem 1 próba, więc N w programie wzrośnie z 231 do 232. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(233).

## Runda 20 — arbitraż fundingu między Binance a OKX na altcoinach: short kontraktu z wyższym fundingiem i long tego samego tokena na drugiej giełdzie (prerejestracja 2026-11-29, przed jakimkolwiek testem tej rundy)

Runda 15 pokazała, że różnica fundingu BTC i ETH między Binance a Deribit płaciła tylko w latach 2020–21. Hipoteza
rundy 20: na altcoinach różnica fundingu między dwiema dużymi giełdami trwa dłużej, bo arbitraż ograniczają osobny
depozyt na każdej giełdzie, ryzyko likwidacji każdej nogi i mniejsza płynność. Pozycja jest neutralna rynkowo: ten sam
token, ten sam nominał, przeciwne strony.

Źródło pomysłu i progu wejścia: otwarty skrypt Hummingbota `scripts/v2_funding_rate_arb.py` (GitHub
hummingbot/hummingbot). Otwiera on parę, gdy różnica stawek przeliczona na dobę wynosi co najmniej 0,001 (domyślne
`min_funding_rate_profitability`), realizuje zysk przy 1% nominału nogi (`profitability_to_take_profit`) i zamyka parę,
gdy różnica w trzymanym kierunku spadnie poniżej −0,1% na dobę (`funding_rate_diff_stop_loss`). Biorę z niego tylko próg
wejścia M = 0,1% na dobę. Skrypt działa na bieżącej, przewidywanej stawce, której archiwa nie zawierają. Realizacja
zysku z natychmiastowym ponownym wejściem przy trwającej różnicy oznacza po prostu dalsze trzymanie. Bez limitu czasu
para bez różnicy blokuje kapitał. Dlatego wyjście, okno 3 dni i odjęcie bonów biorę z rundy 15, a progi płynności
z rund 9 i 19. Żadnego parametru nie ustalałem na zwrotach.

Co zrobiłem przed tym zapisem: policzyłem wyłącznie liczności par, pokrycie notowań i fundingu, obroty, zgodność cen
obu giełd, odstępy i znaczniki czasu rozliczeń oraz częstość, z jaką różnica fundingu przekracza M (bez odjęcia bonów).
Nie liczyłem żadnej zmiany ceny, wyniku pary ani wyniku reguły.
- Pary: 330 kontraktów USDT OKX (okresy notowań), 261 z odpowiednikiem na Binance, 248 ze wspólnymi notowaniami w oknie.
  Po wyłączeniu BTC, ETH i stablecoinów 231 par spełnia warunki wejścia (płynność i zgodność cen) choć jednego dnia,
  razem około 95,5 tys. par-dni, średnio około 78 par dziennie. Żaden taki dzień nie zależy od kontraktu OKX bez ctVal.
- Zgodność cen: mediana |ln(cena OKX × czynnik / cena Binance)| wynosi 0,058% (99. percentyl 0,17%). Trzy pary (CVX,
  SLP, CVC) mają przez część okresu rozbieżność powyżej 8% (inny token pod tą samą nazwą albo inna jednostka), a ICP
  przez 9 dni ma medianę 30-dniową powyżej 2%. Filtr zgodności wyklucza te dni.
- Funding: na Binance 65% rozliczeń wypada co 8 h, 34% co 4 h, reszta co 1–2 h, a znaczniki są dokładnie o pełnej
  godzinie. Na OKX 88% wypada co 8 h, 10% co 4 h, 1,2% co 2 h, a znaczniki 0–16 s po godzinie (99%). Duplikatów nie ma.
  Na 149 116 par-dni z notowaniami obu nóg w oknie 228 nie ma rozliczenia Binance, a 29 nie ma rozliczenia OKX.
- Częstość sygnału: |D| ≥ 0,1% na dobę wypada w 3,4% dopuszczonych par-dni (3234), w 2097 seriach o średniej długości
  1,5 dnia. Serii co najmniej 3 dni z tym samym znakiem jest 162 (2022: 54, 2023: 17, 2024: 36, 2025 do maja: 55).
  Dlatego wejście wymaga trzech dni z rzędu: koszty czterech transakcji (około 0,6% nominału nogi) zwracają się przy
  0,1% na dobę dopiero po około 6 dniach, a pojedynczy skok stawki takiej różnicy nie daje. Ta decyzja korzysta
  z policzonej częstości sygnału i to zaznaczam.

### Dane rundy 20
- Binance: dzienne świece USDⓈ-M z archiwum (klines 1d) i rozliczenia fundingu (fundingRate), z kontraktami
  wycofanymi; końcowy ogon „zombie” usuwam jak dotąd. Wszystkie 492 kontrakty USDT z tabeli pierwszych dni notowań
  (runda 13) mają funding.
- OKX: dni UTC złożone z plików dziennych jak w rundzie 19 (te same nazwy, okresy notowań, ctVal, oszacowanie ctVal
  i obrót). Rozliczenie rodziny przypisuję kontraktowi notowanemu w tej chwili, ale zostawiam jego oryginalny czas.
- Okno: dzień D jest ważny od 17.01.2022 (pierwszy pełny dzień fundingu OKX po luce w plikach), więc pierwsze decyzje
  zapadają na zamknięciu 19.01.2022, a pozycje trwają od 20.01.2022. Ostatni dzień to 30.05.2025, ostatni pełny dzień
  UTC OKX przed holdoutem. Wynik liczę za wszystkie dni okna, także bez pozycji.

### R20A — reguła
- Para: kontrakt USDT OKX (okres notowań) i kontrakt USDT Binance tego tokena (token + USDT albo z przedrostkiem 1000,
  1000000 lub 1M, pierwsze dopasowanie w tej kolejności). Cena Binance = czynnik × cena OKX, gdzie czynnik to 1, 10³
  albo 10⁶. Wyłączam BTC i ETH (runda 15 badała je względem Deribit) oraz stablecoiny.
- Sygnał: D_t = suma stawek Binance poznanych na zamknięciu dnia t minus suma stawek OKX poznanych na tym zamknięciu.
  Stawka jest znana 5 minut po rozliczeniu, jak w rundzie 15, więc D to różnica fundingu na dobę. Nadwyżka nad bonami
  wynosi D_t − r_t/365 dla shortu Binance i longu OKX oraz −D_t − r_t/365 dla odwrotnej strony, gdzie r to rentowność
  bonów 3M (jak w rundzie 15).
- Wejście na zamknięciu t, wykonanie na otwarciu t + 1. Nadwyżka jednej strony musi przekraczać M = 0,1% na dobę
  w każdym z dni t − 2, t − 1 i t, a para musi być dopuszczona:
  - obie nogi mają świecę w każdym z ostatnich 30 dni;
  - średni obrót z 30 dni wynosi co najmniej 20 mln USDT na Binance i 6 mln USDT na OKX (progi R9A i R19);
  - mediana |ln(cena OKX × czynnik / cena Binance)| z 30 dni wynosi najwyżej 2% (ta sama cena tego samego aktywa).
- Wyjście na zamknięciu, wykonanie na następnym otwarciu, gdy:
  - średnia nadwyżka trzymanej strony z ostatnich 3 dni spadnie poniżej M/2 = 0,05% (wyjście z rundy 15);
  - ta średnia jest nieokreślona (dzień bez poznanej stawki);
  - albo jedna z nóg nie ma świecy. Brak świecy wymusza w silniku zamknięcie tej nogi z poślizgiem 2%, a druga noga
    wychodzi na następnym otwarciu.

  Para po wyjściu może tego samego zamknięcia wejść w drugą stronę, jeśli spełnia warunki wejścia. Trzymana para nie
  musi pozostawać dopuszczona.
- Rozmiar: 0,1 kapitału na nogę (short na giełdzie z wyższym fundingiem, long na drugiej, ten sam nominał), najwyżej
  10 par naraz. Daje to nominał brutto do 2,0 i depozyt (50%) do całego kapitału. Nowe wejścia idą według większej
  średniej nadwyżki z 3 dni, potem według nazwy. Trzymanej pary nic nie wypiera, a wejście bez wolnego miejsca przepada
  (para może wejść później).
- Funding przy otwarciu dnia: giełdy naliczają funding w oknie od kilku sekund do minuty (runda 17). Rozliczenie
  w pierwszej minucie dnia UTC przypisuję więc pozycji sprzed albo po rebalansie na tym otwarciu, zależnie od tego,
  która płaci więcej (wariant gorszy dla strategii). Pozostałe rozliczenia obciążają pozycję trzymaną w tej chwili.
  Dodatnia stawka oznacza, że long płaci shortowi (obie giełdy).
- Koszty: taker 0,05% za stronę na obu giełdach (podstawowe progi) i poślizg 10 pb na każdej transakcji, jak dla
  altcoinów na Binance we wcześniejszych rundach, np. w R9A (pary mają co najmniej 20 i 6 mln USDT obrotu dziennie). Do tego rzeczywisty
  funding obu giełd i test z kosztami ×2. Silnik jak w rundach 7–19: pasmo rebalansu 20% wagi docelowej, a wejścia
  i wyjścia zawsze się wykonują. Runner odmawia przebiegu, gdy handlowany kontrakt nie ma fundingu.
- Miara jak w rundach 7–19: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.
- **1 wariant**, bez walk-forward i bez PBO: żaden parametr nie jest wybierany, więc cały okres jest dla reguły poza
  próbą. Kod: `cqs.strategies.funding_arb`, `cqs.research.run_round20`, testy `tests/test_round20.py`.

### Ocena rundy 20
- Raport podaje:
  - liczby par, dopuszczonych par-dni i wejść (po latach i stronach) oraz wyjść, w tym zmian strony i braków świecy;
  - średni czas trzymania i średnią liczbę par;
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni okresu rozwojowego (jak w rundach 5–18)
    oraz z surowszą wariancją 1/T dla T = liczba dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku brutto na ceny i funding obu giełd po latach (diagnostyka);
  - górną granicę dziennej straty nóg jednej giełdy (shorty wyceniane na szczycie dnia, longi na dołku) względem połowy
    kapitału, czyli depozytu tej giełdy;
  - korelację dziennych zwrotów z R9A i R15A.
- R20A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 30 wejść;
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 233; przy rozkładzie normalnym wymaga to
     Sharpe około 2,1);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO, którego dla jednej reguły nie da się policzyć;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie;
  9. górna granica dziennej straty nóg jednej giełdy ≤ 50% depozytu tej giełdy. Większa strata oznacza ryzyko
     likwidacji, którego test na dziennych świecach nie pokazuje.
- Kandydat trafia do właściciela z wnioskiem o test końcowy. Holdoutu nie otwieram bez jego zgody. Każdy wynik trafia
  do dokumentu, razem z okresami strat. Czy i na jakich warunkach Binance i OKX obsługują klientów z Polski, sprawdzę
  przed jakimkolwiek handlem papierowym.

Razem 1 próba, więc N w programie wzrośnie z 232 do 233. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(234).

## Runda 21 — short przed dużym odblokowaniem tokenów zespołu i inwestorów: 14 dni przed zaplanowanym odblokowaniem (prerejestracja 2026-11-29, przed jakimkolwiek testem tej rundy)

Rundy 7–9 i 14 badały podaż: nowe tokeny i rozwodnienie. Jedynym tropem programu jest R9A (short nowych kontraktów).
Hipoteza rundy 21: zaplanowane odblokowanie tokenów zespołu, doradców i inwestorów jest znane z góry. Odbiorcy i ich
kontrahenci zabezpieczają się przed tym dniem, więc cena tokena spada względem rynku w tygodniach przed odblokowaniem.

Źródło hipotezy i parametrów: Keyrock, „From Locked to Liquidity: What 16,000+ Token Unlocks Teach Us”
(keyrock.com, 5.12.2024). Badanie objęło ponad 16 tys. odblokowań 40 tokenów, z cenami znormalizowanymi do ETH, 30 dni
przed odblokowaniem i 30 dni po nim. Według niego:
- w 30 dniach przed odblokowaniem zwykle widać spadki, które przyspieszają w ostatnim tygodniu;
- po odblokowaniu cena wraca do neutralnej w około 14 dni;
- najgorsze są odblokowania zespołu, inwestorów umiarkowane, a ekosystemu dodatnie;
- przedziały wielkości to 1–5% podaży („medium”), 5–10% i ponad 10%;
- „większość firm, w tym nasza, zaczyna zabezpieczać się 1–2 tygodnie, a nawet miesiąc wcześniej”.

Keyrock jest animatorem rynku i sprzedaje te usługi. Badanie nie podaje testów statystycznych. Opublikowano je po
większej części naszego okna, ale sama idea krążyła wcześniej.

Z badania biorę cztery elementy:
- kategorie odbiorców: zespół i inwestorzy;
- próg 1% podaży, czyli dolną granicę przedziału „medium”;
- okno 14 dni przed odblokowaniem, czyli 1–2 tygodnie zabezpieczania z przyspieszeniem w ostatnim tygodniu;
- wyjście przed odblokowaniem, bo po nim cena się stabilizuje.

Rozmiar, limit, koszyk zabezpieczający, stop i próg obrotu biorę z R9A. Żadnego parametru nie ustalałem na zwrotach.

Co zrobiłem przed tym zapisem: odczytałem harmonogramy, przypisałem tokeny do kontraktów Binance i policzyłem
liczności zdarzeń, ich wielkość względem podaży, płynność kontraktów w dniu decyzji i nakładanie się okien. Nie
liczyłem żadnej zmiany ceny, wyniku zdarzenia ani wyniku reguły.
- Harmonogramy: 311 plików adapterów, 305 odczytanych. Mapa tokenów obejmuje 136 protokołów, z czego 94 mają
  odblokowania zespołu lub inwestorów typu cliff albo step (2884 dni).
- W oknie (decyzja od 1.01.2022, odblokowanie najpóźniej 31.05.2025) jest 951 dni odblokowań 56 kontraktów:
  - 54 bez podaży Coin Metrics w dniu decyzji;
  - 379 o wielkości co najmniej 1% podaży;
  - 262 dopuszczone, czyli płynne w dniu decyzji, dla 29 tokenów (2022: 35, 2023: 61, 2024: 118, 2025 do maja: 48).
- Wielkość dopuszczonych zdarzeń: mediana 2,5% podaży, 10. percentyl 1,2%, 90. percentyl 6,0%.
- Koncentracja: ENS 32, APE 27, GMT 26, OP 25, APT 19, CELO 18, IMX 17, ARB 15, STRK 14, SUI 13, AVAX 12. Pozostałe
  18 tokenów ma razem 44 zdarzenia. Większość to miesięczne raty po pierwszym cliffie.
- Okna się nakładają: średnio 2,9 okna naraz, najwyżej 8. Limit 20 shortów nie zadziała.
- Kontrola danych: daty i wielkości kilku dużych odblokowań zgadzają się z powszechnie podawanymi. Przykłady:
  - ARB 16.03.2024, 1,11 mld;
  - OP 31.05.2023;
  - TIA 30.10.2024;
  - JTO 6/7.12.2024.

### Dane rundy 21
- Harmonogramy: adaptery DefiLlama (pliki TypeScript, jeden na protokół). API i repozytorium DefiLlama są z kontenera
  niedostępne (proxy 403, repozytorium nie jest publiczne). Biorę więc publiczne lustro
  Omni-Chain-Protocols/emissions-adapters, gałąź master, commit dab77cb (1.04.2026).
- Odczyt adapterów:
  - `tools/ts_ast_dump.js` tylko parsuje pliki parserem TypeScript, niczego z repozytorium nie uruchamia;
  - `cqs.data.unlocks` liczy wartości ograniczonym ewaluatorem: arytmetyka, literały, tablice, obiekty i
    udokumentowane funkcje harmonogramu z semantyką `adapters/manual.ts` i `utils/time.ts`. Krok i wypada w chwili
    start + (i + 1) × okres;
  - liczę tylko wpisy cliff i step. Strumienie liniowe nie są zdarzeniem, a sekcje oparte na danych z łańcucha
    pomijam.
- Odbiorcy: sekcje z kategorii „insiders” i „privateSale” (zespół, doradcy, współtwórcy, inwestorzy). Kwoty z tego
  samego dnia UTC sumuję.
- Mapa tokenów `research/data/unlock_token_map.csv`: protokół → ticker Binance, zapisana z samych nazw przed
  jakimkolwiek zwrotem. Kontrakt to ticker + USDT albo z przedrostkiem 1000, 1000000 lub 1M (pierwsze dopasowanie).
  Wynik budowy: `research/data/unlock_insider_days.csv` i `unlock_source.json`.
- Podaż w obrocie: szacunek Coin Metrics jak w rundzie 14 (CapMrktEstUSD / PriceUSD), użyteczny dzień po znaczniku.
  Biorę ostatnią wartość użyteczną na zamknięciu dnia decyzji, najwyżej 3 dni starszą.
- Binance: dzienne świece i funding USDⓈ-M z archiwum, z kontraktami wycofanymi.
- Koszyk: równoważony koszyk top 20 altów z rundy 8, jak w R9A.
- Okno: decyzje od 1.01.2022, odblokowanie (dzień wyjścia) najpóźniej 31.05.2025, ostatni dzień danych rozwojowych.
  Wynik liczę za wszystkie dni od 1.01.2022 do 31.05.2025, także bez pozycji.

### R21A — reguła
- Zdarzenie: dzień E, w którym harmonogram zespołu i inwestorów tokena uwalnia co najmniej 1% podaży S, znanej na
  zamknięciu dnia decyzji d = E − 15 dni.
- Decyzja na zamknięciu d, short na otwarciu E − 14. Pokrycie decyduję na zamknięciu E − 1 i wykonuję na otwarciu E
  (00:00 UTC, przed godziną odblokowania). Pozycja trwa 14 świec dziennych.
- Dopuszczenie w dniu d:
  - kontrakt ma świecę w każdym z ostatnich 30 dni;
  - średni obrót z 30 dni wynosi co najmniej 20 mln USDT (próg R9A).
  - Wyłączam BTC, ETH, stablecoiny i kontrakty indeksowe.
- Rozmiar: −0,05 kapitału na token, najwyżej 20 naraz.
  - Nowe pozycje idą według większej wielkości zdarzenia, potem według nazwy. Zdarzenie bez wolnego miejsca przepada.
  - Nakładające się okna tego samego tokena łączą się w jedną pozycję do późniejszego końca.
- Zabezpieczenie: równoważony koszyk top 20 altów z rundy 8 na ten sam nominał. Token shortowany danego dnia wypada
  z koszyka. Bez członków koszyka nie ma też shortów.
- Stop R9A (k = 1):
  - od świecy po wejściu pierwsze zamknięcie dnia na poziomie co najmniej 2 × otwarcie wejścia kończy pozycję
    (pokrycie na następnym otwarciu);
  - zdarzenia tego tokena z decyzją do tego zamknięcia włącznie przepadają, a późniejsze mogą wejść.
- Brak świecy kończy pozycję. Przy wycofaniu kontraktu silnik zamyka ją z poślizgiem 2%.
- Koszty: taker 0,05% i poślizg 10 pb (2 pb dla BTC i ETH) na każdej transakcji, rzeczywisty funding i test z kosztami
  ×2. Silnik jak w rundach 7–20: pasmo rebalansu 20% wagi docelowej, a wejścia i wyjścia zawsze się wykonują. Runner
  odmawia przebiegu, gdy handlowany kontrakt nie ma fundingu.
- Miara jak w rundach 7–20: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.
- **1 wariant**, bez walk-forward i bez PBO: żaden parametr nie jest wybierany, więc cały okres jest dla reguły poza
  próbą. Kod: `cqs.data.unlocks`, `tools/ts_ast_dump.js`, `cqs.strategies.unlocks`, `cqs.research.run_round21`,
  testy `tests/test_round21.py`.

### Ocena rundy 21
- Raport podaje:
  - liczby zdarzeń, dopuszczeń, wejść, połączeń okien, zdarzeń bez miejsca i stopów oraz średnią liczbę shortów;
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku brutto na nogę shortów i nogę koszyka po latach, z fundingiem każdej nogi (diagnostyka);
  - zwrot nadzwyczajny zdarzeń, czyli token minus koszyk od otwarcia E − 14 do otwarcia E (diagnostyka): średnia,
    mediana i t, po latach, w przedziałach wielkości 1–5%, 5–10% i ponad 10% oraz dla pierwszego zdarzenia tokena
    i dla późniejszych;
  - korelację dziennych zwrotów z R9A i R14A.
- R21A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 30 wejść;
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 234; wymaga to Sharpe około 2,1);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie.

### Zastrzeżenia rundy 21
- Dane nie są w pełni z chwili zdarzenia. Harmonogram zmieniony po fakcie (np. wydłużone vestingi albo przesunięty
  cliff) ma w danych postać końcową z kwietnia 2026.
- Adapter może też odbiegać od faktycznego odblokowania. Takich rozbieżności nie poprawiam ręcznie, bo poprawki
  wybierane po fakcie byłyby dopasowaniem.
- Źródło to lustro, nie oryginał DefiLlama. Pokrycie wybrało DefiLlama, więc martwe projekty są pewnie słabiej
  reprezentowane. Dla shortów działa to raczej przeciw regule.
- Wynik zależy od kilkunastu tokenów, a 11 z nich ma 83% zdarzeń.
- Znam narracje o odblokowaniach z lat 2024–25, a badanie Keyrock opisuje ten sam okres. Część okna nie jest więc dla
  mnie nieznana. Dlatego regułę ustalają badanie i parametry programu, a nie dane.
- Ekspozycja jest mała (średnio około 3 shorty po 5%), więc zwroty kwotowo będą małe. Miarą jest Sharpe.

Razem 1 próba, więc N w programie wzrośnie z 233 do 234. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(235).

## Runda 22 — podążanie za pozycjami największych traderów Binance: long kontraktów, na których top traderzy są najmocniej długo względem własnej historii, short tych, na których są najmocniej krótko (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 7–21 badały podaż tokenów, funding i debiuty kontraktów. Runda 22 używa informacji, której program jeszcze nie
sprawdzał: pozycji dużych rachunków. Binance publikuje co 5 minut stosunek pozycji długich do krótkich wśród „top
traderów”, czyli 20% rachunków o największym saldzie depozytu. Biorę wariant według wielkości pozycji
(sum_toptrader_long_short_ratio), nie według liczby rachunków.

Hipoteza rundy 22: jak w raportach COT z rynków terminowych, nastroje dużych spekulantów zapowiadają kontynuację
ceny. Źródło: Changyun Wang, „Investor Sentiment and Return Predictability in Agricultural Futures Markets”, Journal
of Futures Markets 21(10), 2001, s. 929–952. Według streszczenia:
- nastroje dużych spekulantów zapowiadają kontynuację ceny, a nastroje dużych hedgerów jej odwrócenie;
- nastroje małych traderów prawie nie prognozują rynku („Small trader sentiment hardly forecasts future market
  movements”);
- wyniki są zgodne z teorią presji hedgingowej (hedgerzy płacą premię za przeniesienie ryzyka), a duzi spekulanci
  nie wydają się mieć lepszej zdolności prognozowania.

Pełnego tekstu nie odczytałem (serwer MPRA blokuje automatyczny odczyt). Z pracy biorę więc tylko kierunek
(podążanie za dużymi) i ideę indeksu: pozycję grupy względem jej własnej niedawnej historii. Formę indeksu, okna
i progi ustaliłem sam, przed jakimkolwiek zwrotem.

Przeniesienie na Binance ma trzy słabe punkty:
- top traderzy Binance to nie kategoria COT. Mieszają spekulantów, animatorów rynku i rachunki zabezpieczające spot,
  a podziału giełda nie publikuje;
- wskaźnik jest stosunkiem pozycji jednej giełdy, nie pozycją netto całego rynku;
- skład grupy (20% sald) zmienia się w czasie i nie potrafię go sprawdzić.

Kierunek ustala hipoteza. Wynik ujemny nie uzasadnia odwrócenia reguły w tym oknie, bo reguła odwrócona po wyniku
byłaby wybrana na danych. Odwrotną regułę mógłbym sprawdzić tylko na danych, których jeszcze nie widziałem.

Co zrobiłem przed tym zapisem: pobrałem dane pozycjonowania, sprawdziłem ich pokrycie i policzyłem skład nóg. Nie
liczyłem żadnej zmiany ceny po decyzji ani wyniku reguły. Świece i obroty posłużyły tylko do universe i do
sprawdzenia, czy kontrakt ma świecę. Kod i testy rundy napisałem z oknem od 1.01.2022 i progiem 150 niedziel z
pozycjami. Po odkryciu luki w danych (niżej), wciąż przed jakimkolwiek zwrotem, zmieniłem okno i próg.
- Universe w oknie: 349 kontraktów z wycofanymi, średnio 128,5 członka w niedzielę. Wszystkie mają dane
  pozycjonowania i funding.
- Pokrycie SI w 14 772 niedzielach członkowskich: 99,9% (2023: 99,8%, 2024: 100%, 2025: 99,8%).
- Pierwsza niedziela z pozycjami w całych danych to 12.03.2023. Pozycje są we wszystkich 115 niedzielach okna.
- Nogi mają średnio 26,1 nazwy long i 25,3 short. Różnica wynika z definicji kwintyli z R14A (ranga powyżej 0,8
  i do 0,2).
- Rotacja: z nogi long poprzedniej niedzieli zostaje średnio 54%, więc co tydzień wymieniam około 12 nazw w nodze.
  Szacuję z tego koszty transakcji na około 7% kapitału rocznie (przy kosztach ×2 około 14%).
- ln stosunku pozycji top traderów (dni ważne w oknie): mediana 0,31 (stosunek 1,37), 10. percentyl −0,02 (0,98),
  90. percentyl 0,91 (2,47). Top traderzy są więc zwykle per saldo długo, dlatego porównuję każdy kontrakt z jego
  własną historią.

### Dane rundy 22
- Archiwum Binance, zbiór „metrics” (futures/um/daily/metrics): dzienne pliki z migawkami co 5 minut. Kod:
  `cqs.data.positioning`.
  - Pobieram tylko pliki z dniami do 31.05.2025. Koniec okna w holdoucie jest odrzucany przed listowaniem plików,
    a wiersze od 1.06.2025 są usuwane.
  - Każdy plik jest sprawdzany z sumą SHA-256 archiwum, a jego suma trafia do manifestu i odcisku danych.
  - Okno pobierania kontraktu: od 100 dni przed pierwszym członkostwem w universe (nie wcześniej niż 1.12.2021,
    pierwszym dniem archiwum dla altów) do 8 dni po ostatnim.
- Opóźnienie: migawka z chwili t jest używalna od t + 5 minut, więc migawka 23:55 dnia d jest znana na zamknięciu d.
- Luka w archiwum. Pola obu wskaźników top traderów są puste („”) od 31.12.2021 do 14.12.2022, choć pliki
  istnieją.
  - Dni ważnych (co najmniej 144 migawki z wartością) jest w tym czasie tylko 29: 30.01 i od 28.05 do 24.06.2022.
    Pełne dane wracają 15.12.2022.
  - Inne pola mają krótsze luki: wskaźnik taker do 8.05.2022, a stosunek wszystkich rachunków od 31.12.2021
    do 19.01.2022.
  - Sprawdziłem surowe pliki ADA i ETH (ten sam wzór) oraz pokrycie miesięczne wszystkich 366 pobranych
    kontraktów (w 2022 dane ma 130–140 z nich). W miesiącach luki ważnych dni jest 0–4%, poza majem (14%)
    i czerwcem 2022 (80%).
- Konsekwencja luki: indeks z 90 dni ma pierwsze wartości w marcu 2023. Okno wyniku zaczyna się więc 13.03.2023,
  w poniedziałek po pierwszej niedzieli z pozycjami (12.03.2023). Przed odkryciem luki planowałem okno od 1.01.2022.
  Nowe okno ustala dostępność danych, a nie zwroty.
- Binance: dzienne świece i funding USDⓈ-M z archiwum, z kontraktami wycofanymi.

### R22A — reguła
- Sygnał dzienny: x = ln średniej sum_toptrader_long_short_ratio z migawek dnia UTC, które mają wartość.
  - Dzień liczy się, gdy co najmniej 144 z 288 migawek ma wartość, a średnia jest dodatnia.
  - Liczę migawki z wartością, nie wiersze, bo w luce wiersze są, a wartości nie.
- Pozycja tygodniowa: w = średnia x z ostatnich 7 dni (co najmniej 5 z danymi).
- Indeks: SI = (w − średnia w z ostatnich 90 dni) / odchylenie standardowe w z tych 90 dni.
  - Okno wymaga co najmniej 80 wartości, z bieżącą włącznie. Przy zerowym odchyleniu indeksu nie ma.
  - Z-score zamiast skalowania min-max, bo min-max z okna daje dokładnie 0 albo 1 dla wielu kontraktów naraz
    i kwintyle byłyby nieokreślone. To wybór techniczny, zrobiony przed zwrotami.
- Rynek: płynne universe point-in-time z R14A. Wiek kontraktu ≥ 90 dni, średni obrót z 30 dni ≥ 20 mln USDT,
  z kontraktami wycofanymi, bez BTC, indeksów, stablecoinów i znanych zmian nazwy.
- Portfel: na zamknięciu każdej niedzieli rangi percentylowe SI wśród członków universe z SI (przy remisach ranga
  średnia).
  - Long: ranga powyżej 0,8, czyli górny kwintyl (top traderzy najmocniej długo względem własnej historii).
  - Short: ranga do 0,2, czyli dolny kwintyl.
  - Wagi równe w nodze, +0,5 i −0,5 kapitału. Skład trzymam do następnej niedzieli.
  - Kontrakt bez świecy ma wagę 0, a reszta jego nogi przejmuje nominał. Gdy którakolwiek noga ma mniej niż 5 nazw
    ze świecą, nie mam pozycji.
- Wykonanie i koszty jak w rundach 7–21:
  - decyzja na zamknięciu niedzieli, wykonanie na otwarciu poniedziałku;
  - taker 0,05% i poślizg 10 pb (2 pb dla ETH) na każdej transakcji, rzeczywisty funding i test z kosztami ×2;
  - pasmo rebalansu 20% wagi docelowej, a wejścia i wyjścia zawsze się wykonują;
  - brak świecy kończy pozycję, a przy wycofaniu kontraktu silnik zamyka ją z poślizgiem 2%.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał, od 13.03.2023 do
  31.05.2025 (811 dni, 115 niedziel).
- **1 wariant**, bez walk-forward i bez PBO: żaden parametr nie jest wybierany, więc cały okres jest dla reguły poza
  próbą. Kod: `cqs.data.positioning`, `cqs.strategies.top_traders`, `cqs.research.run_round22`, testy
  `tests/test_round22.py`.
- Runner odmawia przebiegu, gdy handlowany kontrakt nie ma fundingu albo gdy SI ma mniej niż 70% niedziel
  członkowskich w oknie.

### Ocena rundy 22
- Raport podaje:
  - pokrycie sygnałem (razem i po latach), liczbę członków, niedziele z pozycjami i średnie liczby nazw w nogach;
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku brutto na nogę long i nogę short po latach, z fundingiem każdej nogi (diagnostyka);
  - tygodniową korelację rang SI ze zwrotem następnego tygodnia (od otwarcia poniedziałku do otwarcia kolejnego
    poniedziałku): średnią, t, udział dodatnich i lata (diagnostyka);
  - tygodniową korelację rang SI ze zwrotem tygodnia przed decyzją (od otwarcia poniedziałku do zamknięcia
    niedzieli), czyli czy top traderzy grają z ceną, czy przeciw niej (diagnostyka);
  - korelację dziennych zwrotów z R9A, R14A i R21A.
- R22A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 100 niedziel z pozycjami (ze 115 w oknie);
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 235; przy 811 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,3);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie.

### Zastrzeżenia rundy 22
- Okno ma 2,2 roku i przypada głównie na hossę 2023–2024. Błąd standardowy rocznego Sharpe wynosi około 0,7.
- Moja wiedza o rynku obejmuje to okno. Wyników tej reguły nie znam, ale znam narracje o wskaźnikach long/short
  (np. że stosunek wszystkich rachunków bywa czytany przeciwnie). Dlatego regułę ustalają praca Wanga i parametry
  zapisane przed zwrotami.
- Archiwum może być korygowane wstecz, czego nie potrafię sprawdzić. Luka 2022 pokazuje, że dane mają braki, których
  dokumentacja nie opisuje.
- Koszty: co tydzień wymieniam około 12 nazw w każdej nodze, co szacuję na około 7% kapitału rocznie. Test z kosztami
  ×2 jest tu więc istotny.

Razem 1 próba, więc N w programie wzrośnie z 234 do 235. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(236).

## Runda 23 — trend z 28 wskaźników technicznych (CTREND, Fieberg i in. 2025) na perpach Binance: co tydzień long górnego kwintyla prognozy, short dolnego (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 1–4 sprawdzały reguły techniczne w czasie, na pojedynczych rynkach (trend, SMC/ICT, wybicie z otwarcia
w Nowym Jorku, RSI(2), VWAP). Żadna nie pokryła kosztów. Rundy 7–22 badały podaż tokenów, funding, debiuty
kontraktów i pozycje top traderów. Runda 23 wraca do analizy technicznej w innej formie: łączy wiele wskaźników
naraz i porównuje kontrakty między sobą. Sposób łączenia jest opublikowany i ustalony przed testem, więc nie dobieram
wskaźników na naszych danych.

Hipoteza rundy 23: prognoza tygodniowego zwrotu złożona z 28 wskaźników technicznych porządkuje przekrój kontraktów
także po próbie autorów. Wskaźniki to oscylatory, średnie ruchome ceny i obrotu, MACD, przepływ pieniądza Chaikina
i wstęgi Bollingera. Źródło: Julian Fieberg, Gerrit Liedtke, Thorsten Poddig, Thomas Walker, Adam Zaremba, „A Trend
Factor for the Cross Section of Cryptocurrency Returns”, Journal of Financial and Quantitative Analysis 60(7), 2025,
s. 3116–3153. Tekst pracy odczytałem tylko częściowo: około 40% dosłownie, resztę w streszczeniu. Według niej:
- próba obejmuje okres od kwietnia 2015 do maja 2022 (dane CoinMarketCap, tydzień jako okres);
- portfel long górnego i short dolnego kwintyla prognozy, ważony kapitalizacją, zarabia 3,87% tygodniowo (wstęp,
  dosłownie);
- według streszczenia (tabela 3, nie potwierdziłem w tekście) roczny Sharpe wynosi 1,94, a alfa względem modelu
  trzech czynników 2,62% tygodniowo;
- wynik ma się utrzymywać wśród dużych monet i po kosztach transakcji (wstęp, bez podanego modelu kosztów).

Ponowna analiza: Zhenling Pang i Yifei Wang, arXiv 2611.01951 (30.10.2026). Autorzy odtworzyli dane CMC i przejrzeli
oryginalny kod. Potem poprawili czas informacji, konstrukcję wskaźników, pokrycie prognoz i rozliczanie zwrotów
portfela. Na 337 wspólnych tygodniach (2015–2022) otrzymali:
- z oryginalnym kodem: 4,07% tygodniowo, Sharpe 2,08;
- po poprawce czasu i rozliczenia: Sharpe 1,48;
- po wszystkich poprawkach: 0,05% tygodniowo, Sharpe 0,01, a alfa przestaje być istotna. Spadek przypisują głównie
  stratom krótkiej pozycji w jednej monecie (INNBCL);
- bez INNBCL: 2,66% tygodniowo, Sharpe 1,21. Bez INNBCL i 27 monet z wydarzeniami: Sharpe 1,10;
- według streszczenia (nie potwierdziłem w tekście): wśród 100 największych monet 2,50% tygodniowo brutto, a przy
  kosztach 30/40 pb pełny zbiór traci 0,87% tygodniowo.

Dane obu prac kończą się w maju lub czerwcu 2022. Nie znam testu CTREND po próbie autorów. Wniosek dla rundy 23:
efekt jest kruchy i zależy od skrajnych monet. Test na płynnych kontraktach, z kosztami i fundingiem, w oknie po
próbie autorów, sprawdza więc, czy efekt istnieje tam, gdzie da się handlować.

Co zrobiłem przed tym zapisem: napisałem kod i testy, a potem policzyłem fakty o danych bez zwrotów i bez modelu.
Fakty to liczba członków universe, pokrycie wskaźników i pierwszy tydzień, w którym model da się oszacować. Ze zwrotów
użyłem tylko informacji, czy zwrot istnieje. Nie liczyłem prognoz, wyboru wskaźników ani żadnego zwrotu po decyzji.
Wybór wskaźników w oknie testu zależy od zwrotów tego okna, więc też byłby podglądem.
- Universe w oknie: 356 kontraktów z wycofanymi (366 wczytanych od 2020 r., wszystkie z fundingiem).
  - Średnio 120,1 członka w niedzielę (2022: 95,4; 2023: 103,1; 2024: 144,5; 2025: 137,6), najmniej 65
    (8.01.2023), najwięcej 218 (22.12.2024). W pierwszej niedzieli decyzji (5.06.2022) jest 118 członków.
  - Kwintyl ma więc od 13 do 43 nazw w nodze.
- Pierwsza niedziela z co najmniej 25 zwrotami członków to 6.12.2020. Pierwsza niedziela kończąca 52 kolejne
  tygodnie z co najmniej 25 zwrotami to 28.11.2021. Pierwsza decyzja (5.06.2022) ma więc pełne okno, a w oknie testu
  każdy tydzień ma co najmniej 25 zwrotów.
- Pokrycie wskaźników w 18 728 niedzielach członkowskich okna:
  - 100% dla 21 wskaźników, stochastyczny RSI 99,99%;
  - średnie z 50 dni 99,95%, ze 100 dni 97,2%, z 200 dni (ceny i obrotu) 84,0%;
  - wszystkie 28 wartości ma 84,0% niedziel członkowskich.
- Panel świec zaczyna się 1.01.2020, więc wskaźniki z 200 dni mają pierwsze wartości w lipcu 2020.

### Dane rundy 23
- Binance: dzienne świece (otwarcie, maksimum, minimum, zamknięcie, obrót w USDT) i funding USDⓈ-M z archiwum,
  z kontraktami wycofanymi, od 1.01.2020 do 31.05.2025. Holdout pozostaje zamknięty. Innych danych runda nie używa.
- Opóźnienie: wskaźnik dnia d używa świec do zamknięcia d. Decyzja na zamknięciu niedzieli, wykonanie na otwarciu
  poniedziałku.

### R23A — reguła
- Wskaźniki liczone dziennie dla każdego kontraktu. Każdy wymaga pełnego okna historii, inaczej nie ma wartości.
  - Oscylatory: RSI z 14 dni (proste średnie wzrostów i spadków), stochastyczne %K z 14 dni i %D (średnia %K
    z 3 dni), stochastyczny RSI z 14 dni i CCI z 20 dni.
  - Cena: średnie ruchome z 3, 5, 10, 20, 50, 100 i 200 dni podzielone przez zamknięcie dnia. MACD: różnica EMA
    z 12 i 26 dni jako ułamek szybszej, oraz MACD minus jego sygnał (EMA z 9 dni).
  - Obrót: te same 7 średnich podzielone przez obrót dnia, MACD obrotu i jego różnica z sygnałem. Do tego przepływ
    pieniądza Chaikina z 20 dni.
  - Wstęgi Bollingera z 20 dni i 2 odchyleń: dolna, środkowa i górna podzielone przez zamknięcie oraz szerokość
    (górna minus dolna przez środkową). Środkowa wstęga jest tym samym co średnia z 20 dni. Zostawiam obie, bo
    praca liczy 28 wskaźników.
  - Znak wskaźnika nie ma znaczenia: odwrócenie znaku odwraca nachylenie i zostawia prognozę bez zmian.
- Rangi: na zamknięciu każdej niedzieli każdy wskaźnik jest rangowany wśród członków universe (przy remisach ranga
  średnia) i przeskalowany liniowo do przedziału [−0,5; 0,5]. Członek bez wartości dostaje 0, czyli rangę środkową.
- Regresje tygodniowe, osobno dla każdego wskaźnika j i tygodnia s:
  - zmienna objaśniana to zwrot tygodnia s (od zamknięcia niedzieli do zamknięcia następnej niedzieli) członków
    z poprzedniej niedzieli. Na potrzeby estymacji obcinam go na 0,5 i 99,5 percentylu tygodnia i odejmuję średnią
    tygodnia;
  - zmienna objaśniająca to ranga członka z poprzedniej niedzieli;
  - MNK bez wag. Regresja wymaga co najmniej 25 członków ze zwrotem i rang, które nie są wszystkie równe.
- Prognoza wskaźnika na niedzielę t: średni wyraz wolny ā_j i średnie nachylenie b̄_j z 52 tygodni od t−51 do t.
  Regresje wszystkich 28 wskaźników muszą istnieć we wszystkich 52 tygodniach, inaczej w tym tygodniu nie ma
  prognozy. Prognoza dla członka i to ā_j + b̄_j × ranga_ij(t). Ostatni zwrot okna kończy się na zamknięciu t, więc
  wszystko jest znane w chwili decyzji.
- Kombinacja (elastic net z ograniczeniem nieujemności):
  - regresja zwrotów 52 tygodni okna na dopasowane prognozy 28 wskaźników z tych samych tygodni. Prognozy i zwroty są
    wycentrowane i przeskalowane do wariancji 1 (jak robi glmnet), a współczynniki muszą być nieujemne;
  - mieszanka kar L1 i L2 wynosi 0,5;
  - kara λ pochodzi ze ścieżki 100 wartości: od najmniejszej, która zeruje wszystkie współczynniki, do 1/10 000 tej
    wartości. Wybieram ją według poprawionego AIC (AICc, k = liczba dodatnich współczynników). Model pusty też jest
    kandydatem;
  - wybrane są wskaźniki z dodatnim współczynnikiem. Zadanie rozwiązuję dokładnie, metodą NNLS
    (Lawson–Hanson).
- CTREND członka to średnia prognoz wybranych wskaźników. Gdy wybór jest pusty, w tym tygodniu nie mam pozycji.
- Rynek: płynne universe point-in-time z R14A. Wiek kontraktu ≥ 90 dni, średni obrót z 30 dni ≥ 20 mln USDT,
  z kontraktami wycofanymi, bez BTC, indeksów, stablecoinów i znanych zmian nazwy. Universe w każdym tygodniu okna
  służy do rang, regresji i portfela.
- Portfel: na zamknięciu każdej niedzieli od 5.06.2022 rangi percentylowe CTREND wśród członków (przy remisach ranga
  średnia).
  - Long: ranga powyżej 0,8 (górny kwintyl). Short: ranga do 0,2 (dolny kwintyl).
  - Wagi równe w nodze, +0,5 i −0,5 kapitału. Skład trzymam do następnej niedzieli.
  - Kontrakt bez świecy ma wagę 0, a reszta jego nogi przejmuje nominał. Gdy którakolwiek noga ma mniej niż 5 nazw
    ze świecą, nie mam pozycji.
- Wykonanie i koszty jak w rundach 7–22:
  - decyzja na zamknięciu niedzieli, wykonanie na otwarciu poniedziałku;
  - taker 0,05% i poślizg 10 pb (2 pb dla ETH) na każdej transakcji, rzeczywisty funding i test z kosztami ×2;
  - pasmo rebalansu 20% wagi docelowej, a wejścia i wyjścia zawsze się wykonują;
  - brak świecy kończy pozycję, a przy wycofaniu kontraktu silnik zamyka ją z poślizgiem 2%.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał, od 6.06.2022 do
  31.05.2025 (1091 dni, 156 niedziel decyzji od 5.06.2022 do 25.05.2025).
- **1 wariant**, bez walk-forward i bez PBO. Żaden parametr nie jest wybierany na danych, a model jest szacowany
  oknem kroczącym, więc każda prognoza jest poza próbą. Kod: `cqs.strategies.ctrend`, `cqs.research.run_round23`,
  testy `tests/test_round23.py`. Testy obejmują warunek, że prognoza z tygodnia t się nie zmienia, gdy zmienić dane
  po t.
- Runner odmawia przebiegu, gdy handlowany kontrakt nie ma fundingu.

### Odstępstwa od pracy (o ile znam jej metodę)
1. Rynek: płynne perpy Binance (średnio 120 nazw) zamiast wszystkich monet CMC z kapitalizacją ≥ 1 mln USD. Praca
   podaje, że efekt utrzymuje się wśród dużych monet.
2. Wagi portfela równe zamiast ważonych kapitalizacją, jak w całym programie. Kapitalizacji point-in-time dla perpów
   nie mam. Regresje bez wag; streszczenie wspomina regresje ważone wartością, czego nie potwierdziłem w tekście.
3. Obrót: obrót kontraktu w USDT zamiast obrotu dolarowego CMC ze wszystkich giełd spot.
4. Okno 52 tygodni i etap elastic net na prognozach dopasowanych w tym samym oknie. Tak rozumiem opis pracy, ale
   dokładnych równań CTREND (od około równania 7) nie odczytałem. Okno i parametry elastic net (mieszanka 0,5, AICc,
   współczynniki dodatnie) znam ze streszczenia. Ustalam je tu, przed wynikiem.
5. Obcięcie zwrotów do estymacji na 0,5 i 99,5 percentylu to mój wybór, z powodu wyniku Panga i Wanga (jedna skrajna
   moneta). Dotyczy tylko estymacji, nie wyniku portfela.
6. Ranga środkowa przy braku wartości i brak pozycji przy pustym wyborze to moje rozstrzygnięcia.
7. Wykonanie na otwarciu poniedziałku po decyzji na zamknięciu niedzieli, z kosztami i fundingiem. Praca liczy zwroty
   od zamknięcia do zamknięcia, bez fundingu.

### Ocena rundy 23
- Raport podaje:
  - fakty o danych (jak wyżej), niedziele z pozycjami i średnie liczby nazw w nogach;
  - wybór wskaźników: liczbę tygodni z pustym wyborem, średnią liczbę wybranych wskaźników i udział tygodni,
    w których wybrano każdy wskaźnik (diagnostyka);
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku brutto na nogę long i nogę short po latach, z fundingiem każdej nogi (diagnostyka);
  - tygodniową korelację rang CTREND ze zwrotem następnego tygodnia (od otwarcia poniedziałku do otwarcia kolejnego
    poniedziałku): średnią, t, udział dodatnich i lata (diagnostyka);
  - korelację dziennych zwrotów z R9A, R14A, R21A i R22A.
- R23A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 130 niedziel z pozycjami (ze 156 w oknie);
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 236; przy 1091 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,2);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie.

### Zastrzeżenia rundy 23
- Ponowna analiza pokazuje, że wynik CTREND w próbie autorów zależał od kilku monet i od szczegółów rozliczenia.
  Wynik ujemny nie będzie więc zaskoczeniem. Dodatni musiałby przejść wszystkie warunki wyżej.
- Okno ma 3 lata: koniec bessy 2022, hossę 2023–2024 i początek 2025. Błąd standardowy rocznego Sharpe wynosi około
  0,6.
- Moja wiedza o rynku obejmuje to okno. Wyników tej reguły nie znam, a regułę ustalają praca i parametry zapisane
  przed zwrotami.
- Rotacji nie znam przed przebiegiem. Oscylatory krótkie (RSI, stochastyczne) mogą szybko zmieniać rangi, więc test
  z kosztami ×2 jest tu istotny.
- Pełnych równań pracy nie odczytałem. Wynik ujemny obala tę implementację na tym rynku, a nie każdą wersję CTREND.
- Archiwum może być korygowane wstecz, czego nie potrafię sprawdzić.

Razem 1 próba, więc N w programie wzrośnie z 235 do 236. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(237).

## Runda 24 — cash-and-carry na najbliższym kontrakcie kwartalnym: long spot BTC i ETH, short kontraktu kwartalnego na tę samą liczbę monet, gdy zablokowana baza bije bony 3M (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 1–23 (236 prób) nie dały kandydata. Jedyny wynik z Sharpe powyżej progu DSR dało carry spot/perpetual z progiem
bonów (R2A: Sharpe ponad bony 3,04 w OOS, CAGR 1,75%, przy kosztach ×2 0,78). Odpadło w bessie (Sharpe −3,05,
−0,6%), bo funding zmienia się po wejściu. Kontrakt kwartalny ustala cenę dźwigni do dnia dostawy. Para long spot /
short kwartalny blokuje więc bazę, która w dniu dostawy zbiega do zera. To klasyczny cash-and-carry, czyli „basis
trade”, jak handel bazą CME w latach 2024–2025. Runda 6 badała różnicę między kontraktem kwartalnym a perpetualem
(premii terminowej nie było). Pary spot / kontrakt kwartalny wobec bonów program jeszcze nie testował.

Hipoteza rundy 24: baza kontraktów kwartalnych wynagradza popyt na dźwignię i ograniczony kapitał arbitrażystów.
Kupujący spot i sprzedający kontrakt na tę samą liczbę monet zarabia bazę bez ekspozycji na kierunek. Gdy baza po
kosztach przekracza bony 3M, para powinna dawać dodatni zwrot ponad bony, także w bessie.

Źródła:
- Schmeling, Schrimpf, Todorov, „Crypto carry” (BIS Working Paper 1087, 2023; Management Science):
  - baza futures wobec spot (stałe zapadalności 1 i 3 miesiące, Binance, OKEx, FTX, Huobi, BitMEX, Deribit, CME)
    wynosiła w latach 2019–2022 średnio około 10% rocznie, chwilami 40–60%;
  - wyjaśnienie: popyt drobnych inwestorów na dźwignię i rzadki kapitał arbitrażowy;
  - wysoka baza zapowiada spadki cen i likwidacje;
  - cash-and-carry na miesięcznych kontraktach CME miał Sharpe około 0,6 przed kosztami (finansowanie LIBOR).
- Christin, Routledge, Soska, Zetlin-Jones, „The Crypto Carry Trade” (2022): carry na perpetualach Binance
  2020-08..2022-06, Sharpe 7–10 w próbie przed kosztami. Zwrot to „gotowość strony długiej do płacenia za dźwignię”.
- Borri, Liu, Tsyvinski, Wu, przegląd w Annual Review of Financial Economics (2026): carry spot/perpetual miał Sharpe
  6,45 w całej próbie, 4,06 od 2024 i ujemny w 2025 (odczyt ze streszczenia).
- CME OpenMarkets (11.2025): handel bazą ETF spot / najbliższy kontrakt CME. Baza CME na krótko spadła poniżej zera
  w lutym 2025.
- Odczyty prac są częściowe: około 40% tekstu dosłownie, reszta ze streszczeń.

Co wiem przed testem (runda jest częściowo zainspirowana danymi):
- Z diagnostyki rundy 6: średnia roczna baza kontraktu frontowego Binance w latach 2022-01..2025-05 wynosiła 7,5%
  (BTC) i 6,4% (ETH). Średnia bonów 3M w tym oknie to 4,04%, a w 2021 baza wynosiła 18–19%. Wiem więc, że stała
  para zarabiała przed kosztami średnio kilka punktów ponad bony. Nie znam rozkładu bazy w czasie wobec bonów ani
  dziennego szumu wyceny tej pary.
- Z rundy 2 znam wynik R2A (wyżej). Z wiedzy ogólnej wiem, że baza była wysoka na początku 2024 (ETF spot).
- Reguła nie ma wolnych parametrów: progi wynikają z modelu kosztów i z bonów, a kontrakt frontowy i roll z rundy 6.
  Wybór rodziny jest jednak oparty na rundach 2 i 6, więc ostatecznym testem pozostaje holdout.

Co zrobiłem przed tym zapisem:
- Odrzuciłem replikację R21A na latach 2020–2021 (przed oknem rundy 21). Policzyłem tylko liczności, bez zwrotów:
  139 dni odblokowań 26 kontraktów, 22 dopuszczone zdarzenia w 9 tokenach (2020: 1, 2021: 21). To poniżej progu 30
  wejść.
- Przeczytałem prace z lat 2025–2026, m.in. Kim i Hansen (2026, „The Quarter-Hour Effect”). Przewidywalny ruch na
  początku kwadransa wynosi tam około 0,5 pb na zdarzenie, czyli mniej niż jedna opłata takera. Tego nie testuję.
- Napisałem kod i testy na danych syntetycznych. Policzyłem pokrycie danych (fakty niżej). Nie liczyłem bazy, nie
  porównywałem cen kontraktów ze spotem i nie liczyłem żadnego zwrotu tej reguły.
- Fakty:
  - Binance: 1248 dni decyzji (zamknięcia od 31.12.2021 do 31.05.2025). Na monetę 14 kontraktów pełni rolę
    frontowego (od BTCUSDT_220325 do BTCUSDT_250627; dla ETH tak samo). Przez 1230 dni jest wyceniony kontrakt
    frontowy, a przez 18 dni na monetę żaden kontrakt nie spełnia warunku. Do 08.2023 Binance wystawiał następny
    kontrakt 3–9 dni przed dostawą bieżącego.
  - Brak luk: każdy dzień życia użytych kontraktów (poza dniem notowania i dniem dostawy) ma świecę 00:00 i 23:00,
    a spot ma wszystkie dni. Bony mają wartość na każdy dzień decyzji.
  - Deribit: 1248 dni z wycenionym kontraktem frontowym, po 14 kontraktów na monetę (od 25MAR22 do 27JUN25), bez luk.

### Dane rundy 24
- Binance spot BTCUSDT i ETHUSDT, świece dzienne z archiwum.
- Binance USDⓈ-M: kontrakty kwartalne BTCUSDT_RRMMDD i ETHUSDT_RRMMDD, świece godzinowe z archiwum (magazyn rundy 6),
  ucięte w chwili dostawy (08:00 UTC w dniu z symbolu).
  - Świecę dzienną buduję z godzinowych: otwarcie to otwarcie świecy 00:00, zamknięcie to zamknięcie świecy 23:00.
    F i S są więc cenami z tej samej chwili.
  - Dzień bez świecy 00:00 (23:00) nie ma otwarcia (zamknięcia).
- Bony 3M: FRED DTB3 z opóźnieniem 1 dnia, jak w całym programie.
- Deribit: kontrakty kwartalne BTC i ETH (dostawa 08:00 UTC w ostatni piątek kwartału), świece godzinowe z magazynu
  rundy 6.
- Okno: decyzje od zamknięcia 31.12.2021, wynik za wszystkie dni od 1.01.2022 do 31.05.2025, także bez pozycji.

### R24A — reguła (każda moneta osobno)
- Decyzja na zamknięciu dnia (00:00 UTC), wykonanie na otwarciu następnego dnia (silnik).
- Kontrakt frontowy: reguła rundy 6. Spośród kontraktów notowanych co najmniej dobę przed chwilą decyzji, z co
  najmniej 7 dniami do dostawy i z zamknięciem w dniu decyzji, wybieram ten z najbliższą dostawą.
- Baza roczna b = (F/S − 1) · 365/D. F to zamknięcie kontraktu, S zamknięcie spotu, a D liczba dni od chwili decyzji
  do dostawy. rf to rentowność bonów 3M znana w chwili decyzji.
- Wejście (moneta bez pozycji): gdy (b − rf) · (D − 7)/365 > 0,40%. Baza zarobiona do rollu ma więc przewyższać bony
  o więcej niż pełny obrót obu nóg: 2 × 12 pb na spocie i 2 × 8 pb na kontrakcie.
- Roll: na pierwszej decyzji z mniej niż 7 dniami do dostawy trzymanego kontraktu.
  - Shortuję nowy kontrakt frontowy, gdy (b′ − rf) · (D′ − 7)/365 > 0,16%, czyli obrót samej nogi kontraktu.
  - W przeciwnym razie, także bez wycenionego nowego kontraktu, zamykam obie nogi.
- Wyjście poza rollem: gdy b trzymanego kontraktu spadnie poniżej rf, zamykam obie nogi, bo dalsze trzymanie zarabia
  mniej niż bony. Ponowne wejście wymaga warunku wejścia.
- Brak zamknięcia spotu albo trzymanego kontraktu oznacza, że tego dnia nic się nie zmienia. Wyjątek to roll: bez
  ceny spotu albo nowego kontraktu zamykam pozycję.
- Rozmiar:
  - spot +0,5 kapitału, kontrakt −0,5 · F/S, czyli ta sama liczba monet;
  - przy rollu obie nogi ustawiam od nowa, a między zmianami silnik trzyma ilości;
  - przy obu monetach w pozycji: spot 1× kapitału, kontrakty około −1×, dźwignia brutto 2:1.
- Wymaga konta z łącznym depozytem (portfolio margin), w którym spot zabezpiecza kontrakt. Likwidacji nogi kontraktu
  nie modeluję.
- Koszty: taker 0,05% od każdej transakcji. Poślizg 7 pb na spocie (razem 12 pb, opłata spot Binance to 0,10%) i 3 pb
  na kontrakcie (jak w rundzie 6). Test z kosztami ×2. Żadna noga nie płaci fundingu.
- Miara jak w rundach 7–23: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał. Tu
  depozyt to kapitał w nodze spot.
- **1 wariant**, bez walk-forward i bez PBO: progi wynikają z kosztów, a kontrakt frontowy i roll z rundy 6. Kod:
  `cqs.strategies.cash_carry`, `cqs.research.run_round24`, testy `tests/test_round24.py`. Testy obejmują warunek,
  że decyzja z dnia t się nie zmienia, gdy zmienić dane po t.

### Potwierdzenie na Deribit (zdarzenie w rejestrze, nie próba, nie wlicza się do N)
- Ta sama reguła na kontraktach kwartalnych Deribit wobec spotu Binance, z tymi samymi kosztami (taker 0,05% i 3 pb na
  kontrakcie).
- Kontrakty Deribit są odwrotne: P&L traktuję liniowo w USD, jak w rundzie 6. USDT traktuję jak USD.
- Warunek kandydata: dodatni łączny zwrot ponad bony przy kosztach bazowych.

### Ocena rundy 24
- Raport podaje:
  - fakty o danych (jak wyżej);
  - liczbę wejść, rolli i wyjść (z powodem), udział dni w pozycji i liczbę epizodów;
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku na nogi spot i kontraktów oraz koszty (diagnostyka);
  - średnią bazę i bony przy wejściach oraz epizody (diagnostyka po przebiegu);
  - korelację dziennych zwrotów z R9A, R14A, R21A, R22A i R23A;
  - wynik potwierdzenia na Deribit i jego korelację z Binance.
- R24A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 10 wejść (obie monety razem);
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 237; przy 1247 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,1, a przy grubych ogonach więcej);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie;
  9. dodatni łączny zwrot ponad bony w potwierdzeniu na Deribit.

### Zastrzeżenia rundy 24
- Runda jest częściowo zainspirowana danymi (rundy 2 i 6, opis wyżej).
- Wycena pary zmienia się codziennie razem z bazą. Gdy baza rośnie w hossie, short kontraktu traci na wycenie, choć
  zysk do dostawy jest zablokowany. Schmeling i in. podają dla CME Sharpe około 0,6 przed kosztami. Próg DSR (około
  2,1) jest więc a priori mało prawdopodobny.
- Zwroty kwotowo będą małe (kilka procent rocznie przy dźwigni 2:1). Miarą jest Sharpe, a dźwignia konta skaluje zwrot,
  nie Sharpe.
- Nie modeluję ryzyka kontrahenta (upadek giełdy, jak FTX), kursu USDT/USD ani likwidacji nogi kontraktu.
- Binance zawiesił większość usług w Polsce od 1.07.2026. Wykonanie wymagałoby innej giełdy z kontraktami
  terminowymi i spotem (np. OKX albo Deribit), co sprawdzę dopiero przy kandydacie.
- Moja wiedza o rynku obejmuje to okno (np. wysoka baza w 2024), choć wyniku tej reguły nie znam.

Razem 1 próba, więc N w programie wzrośnie z 236 do 237. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(238).

## Runda 25 — sprzedaż jednodniowych opcji na Deribit: codziennie o 08:00 UTC short call i put przy cenie bieżącej na BTC i ETH z wygaśnięciem następnego dnia (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 1–24 (237 prób) nie dały kandydata. Program nie handlował jeszcze opcjami. R2C używała tylko indeksu DVOL
z Deribit jako sygnału kierunku dla perpetuali (Sharpe 0,56). Opcje to nowa klasa instrumentów z dobrze opisaną premią
za ryzyko zmienności: kupujący opcje płacą za ochronę przed dużymi ruchami, a wystawca przejmuje to ryzyko.

Hipoteza rundy 25: zmienność implikowana jednodniowych opcji BTC i ETH na Deribit przewyższa średnio zmienność, która
potem się realizuje. Sprzedający straddle przy cenie bieżącej (call i put z tym samym strike) zarabia premię minus
|ruch ceny do wygaśnięcia|. Oczekiwana wypłata straddle'a rośnie liniowo ze zrealizowaną zmiennością, więc wystawca
zarabia średnio różnicę między zmiennością implikowaną a zrealizowaną, pomniejszoną o koszty. Opcje dzienne dają
365 niezależnych zakładów rocznie zamiast 52 w tygodniowych. Przy tej samej względnej premii Sharpe rośnie z
pierwiastkiem liczby zakładów, ale koszty (tick i opłata) rosną proporcjonalnie: około 5–10% premii każdego dnia.
Test rozstrzyga, czy jednodniowa premia pokrywa koszty.

Źródła:
- Almeida, Grith, Miftachov, Wang, „Risk Premia in the Bitcoin Market” (arXiv 2410.15195, wersja 2 z 08.2025):
  transakcje opcji Deribit 07.2017–12.2022. Premia za wariancję BTC (wariancja neutralna względem ryzyka minus
  fizyczna, horyzont miesiąca) wynosi średnio 14% rocznie i jest wyższa niż dla S&P 500. Jest wyższa w reżimie niskiej
  zmienności. Odczyt: około 40% tekstu dosłownie, reszta ze streszczenia (niepewna).
- Alexander i Imeraj, „The Bitcoin VIX and its variance risk premium” (Journal of Alternative Investments, 2020/2021):
  indeks zmienności BTC z ponad 7 mln cen opcji Deribit (03.2019–03.2020). Odczytałem tylko streszczenie.
- Literatura akcyjna: Carr i Wu (2009, „Variance risk premiums”) i Bakshi i Kapadia (2003): premia za wariancję jest
  ujemna dla kupującego opcje, a zabezpieczone deltą opcje tracą średnio na wartości.
- Żadna z tych prac nie bada opcji jednodniowych ani wyników po 2022 roku.

Co wiem przed testem:
- Z wiedzy ogólnej: zrealizowana zmienność BTC była w 2023 roku rekordowo niska, a załamania z 2022 roku (Terra/Luna,
  FTX), 5.08.2024 i 04.2025 przyniosły dni z ruchem wielokrotnie większym niż implikowany. Nie znam premii
  jednodniowych opcji w tym oknie ani wyniku tej reguły.
- R2C liczyła DVOL (30 dni) minus zmienność zrealizowaną jako sygnał. Raporty R2C nie podają poziomu tej różnicy i go
  nie oglądałem.
- 2026-11-30, przy sprawdzaniu API, dwa wywołania zwracające najnowsze rekordy pokazały ceny rozliczenia BTC z dni
  25–29.11.2026 (około 58,8–61,6 tys. USD) i liczbę opcji wygasających 29.11.2026. To dane z okresu holdoutu. Pliki
  usunąłem od razu, a zdarzenie zapisałem w rejestrze (notatka, commit dd2e7ff). Żadnego zwrotu z holdoutu nie
  liczyłem. Wiem więc, że BTC pod koniec holdoutu był znacznie niżej niż na jego początku. Ma to znaczenie przy
  wyborze strategii do testu na holdoucie, nie dla tej rundy.

Co zrobiłem przed tym zapisem:
- Sprawdziłem dostęp: history.deribit.com (stare transakcje) jest zablokowany przez proxy, a www.deribit.com podaje
  świece minutowe wygasłych opcji. Opłaty sprawdziłem na stronie Deribit: 0,03% wartości bazowej za opcję, najwyżej
  12,5% ceny opcji; opcje dzienne nie płacą opłaty za rozliczenie; straddle nie dostaje rabatu za kombinację.
- Na 36 losowych dniach z lat 2022–2025 sprawdziłem, czy opcje z terminem następnego dnia istnieją i mają transakcje
  o 08:00. Widziałem ich ceny otwarcia, ale nie ceny rozliczenia.
- Pobrałem dane i policzyłem fakty bez porównywania cen rozliczenia ze strike'ami i bez żadnego zwrotu (niżej).
- Napisałem kod i testy na danych syntetycznych.
- Fakty:
  - 1247 dni wejścia na monetę (od 31.12.2021 do 30.05.2025). Opcja z terminem następnego dnia była notowana
    każdego dnia, także w weekendy.
  - Obie nogi miały transakcję w godzinie 08:00 w 1134 dniach BTC (90,9%) i 1156 dniach ETH (92,7%), razem 2290
    straddle'i. Bez transakcji był call BTC w 55 dniach i put BTC w 59, call ETH w 49 i put ETH w 52.
  - Najbliższy punkt siatki był notowany w 1162 dniach BTC i 1080 dniach ETH, w pozostałych wybrany został sąsiedni
    strike. Mediana odległości strike'u od ceny to 0,29% (BTC) i 0,31% (ETH), a 90. percentyl 0,92% i 0,79%.
  - Pierwsza transakcja przychodzi w medianie 1 minutę po 08:00 (90. percentyl: 10 minut dla BTC, 12 dla ETH), a w
    80–81% dni w ciągu 5 minut.
  - Cena straddle'a jako ułamek ceny monety (mediana): BTC 2,5% (2022), 1,64% (2023), 1,90% (2024), 1,75% (2025);
    ETH 3,05%, 1,65%, 2,2% i 2,65%. Tick 0,0005 na nogę to więc 3–6% premii straddle'a, a opłaty 2–4%. Koszty
    wynoszą razem około 5–10% premii, przy kosztach ×2 dwa razy tyle.
  - Obroty w godzinie 08:00 (mediana na nogę): BTC około 11 kontraktów (1 BTC każdy), ETH około 93 kontrakty (1 ETH).
  - Ceny rozliczenia i bony mają wartość na każdy dzień okna.

### Dane rundy 25
- Deribit, opcje dzienne BTC i ETH (odwrotne, ceny w monecie, kontrakt na 1 monetę): świece 1-minutowe od 08:00 do
  08:59 UTC w dniu wejścia dla wybranego call i put (`get_tradingview_chart_data`).
- Deribit, perpetuale BTC i ETH: zamknięcie świecy godzinowej 07:00 (cena w chwili decyzji, magazyn rundy 6) i świece
  1-minutowe od 08:00 do 08:59 (kurs przeliczenia premii).
- Ceny rozliczenia Deribit (`get_delivery_prices`, indeksy btc_usd i eth_usd, średnia indeksu z 30 minut przed 08:00).
  Rekordy od 1.06.2025 są odrzucane w kodzie przed zapisem; testy to sprawdzają.
- Bony 3M: FRED DTB3 z opóźnieniem 1 dnia. Reżimy: dzienne zamknięcie BTCUSDT z Binance, jak dotąd.
- Okno: wejścia od 31.12.2021 do 30.05.2025, wynik za dni wygaśnięcia od 1.01.2022 do 31.05.2025 (1247 dni), także dni
  bez pozycji.

### R25A — reguła (każda moneta osobno, codziennie)
- Decyzja o 08:00 UTC dnia d: cena S = zamknięcie świecy godzinowej 07:00 perpetuala. Strike K to notowany strike
  najbliższy S dla opcji wygasającej d + 1 o 08:00. Szukam na siatce 500 (BTC) i 25 (ETH), do 4 kroków od najbliższego
  punktu siatki. Przy równej odległości wybieram niższy strike.
- Sprzedaję 1 call i 1 put K na n = 0,25 · E / S monet każdy. E to kapitał po rozliczeniu z 08:00 dnia d. Nominał
  bazowy straddle'a to więc 0,25 kapitału na monetę.
- Wykonanie: każda noga sprzedaje się po cenie otwarcia pierwszej minuty z transakcjami od 08:00 do 08:59,
  pomniejszonej o 1 tick (0,0005 przy cenie od 0,005, 0,0001 poniżej). Premię przeliczam na USD po otwarciu perpetuala
  w tej minucie. Gdy któraś noga nie ma w tej godzinie transakcji (albo brak opcji z tym terminem), tego dnia na tej
  monecie nie sprzedaję nic.
- Opłata: min(0,03% · S, 12,5% · cena opcji · S) za każdą nogę. Opłaty za rozliczenie brak (opcje dzienne).
- Trzymam do wygaśnięcia, bez zabezpieczenia delty i bez stopów. Rozliczenie w USD: n · |D − K| po cenie rozliczenia
  D z dnia d + 1. Wynik księguję na dzień d + 1.
- Rozmiar 0,25 kapitału na monetę ustaliłem a priori z najgorszego dnia przed oknem. 12.03.2020 BTC spadł o 40%, a ETH
  o 45% (zamknięcie do zamknięcia na Binance); w oknach 08:00–08:00 perpetuali Deribit najgorsze były −29% i −26%.
  Dzień jak 12.03.2020 kosztowałby przy tym rozmiarze około 9–11% kapitału na monetę, łącznie około 20%, czyli
  mieściłby się w kryterium obsunięcia.
- Miara jak w rundach 7–24: zwrot ponad bony 3M od depozytu równego 50% nominału bazowego obu nóg (0,25 kapitału na
  monetę), najwyżej cały kapitał. Standardowy depozyt Deribit dla krótkich opcji to około 15% nominału plus premia na
  nogę, czyli mniej.
- Koszty ×2: 2 ticki i podwójne opłaty.
- **1 wariant**, bez walk-forward i bez PBO: termin, strike, rozmiar i koszty są ustalone z góry. Kod:
  `cqs.data.deribit_options`, `cqs.strategies.short_straddle`, `cqs.research.run_round25`, testy
  `tests/test_round25.py`. Testy obejmują warunek, że wynik dnia nie zmienia się, gdy zmienić dane po nim.

### Ocena rundy 25
- Raport podaje:
  - fakty o danych (jak wyżej);
  - liczbę sprzedanych straddle'i na monetę i dni pominięte (z powodem);
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne, połowy okna i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz 1/T dla T = liczba dni okna;
  - benchmarki w tym samym oknie;
  - wyniki osobno dla BTC i dla ETH;
  - diagnostykę po przebiegu: wypłatę wobec premii (zrealizowana premia), opłaty i tick wobec premii, przybliżoną
    zmienność implikowaną, wynik według dnia tygodnia, najgorsze dni, skośność i kurtozę;
  - korelację dziennych zwrotów z R9A, R14A, R21A, R22A, R23A i R24A.
- R25A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 1000 sprzedanych straddle'i (obie monety razem);
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 238; przy 1247 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,1, przy ujemnej skośności i grubych ogonach więcej);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie;
  9. dodatni łączny wkład każdej monety (BTC i ETH osobno) do zwrotu ponad bony, w miejsce potwierdzenia na drugiej
     giełdzie.

### Zastrzeżenia rundy 25
- Krótkie opcje bez zabezpieczenia mają gruby lewy ogon: pojedynczy dzień załamania może zabrać zysk wielu tygodni.
  DSR uwzględnia skośność i kurtozę, więc próg będzie wyższy niż 2,1.
- Model wykonania jest przybliżony: świece minutowe pokazują ceny transakcji, nie kwotowania kupna i sprzedaży. Nie
  wiem, czy pierwsza transakcja była kupnem, czy sprzedażą. 1 tick to założenie o połowie spreadu; koszty ×2 zakładają
  2 ticki.
- Pojemność jest mała: mediana obrotu w godzinie wejścia to około 11 BTC i 93 ETH na nogę (fakty wyżej). Wynik
  dotyczy małego kapitału.
- Opcje Deribit są odwrotne (rozliczane w monecie). Liczę w USD: premię przeliczam w chwili sprzedaży, wypłatę po
  cenie rozliczenia. Nie modeluję zabezpieczenia w monecie, ryzyka kontrahenta ani kursu USDC/USD.
- Pominięcie dnia bez transakcji w godzinie wejścia to reguła danych, nie decyzja handlowa. Udział takich dni podaję.
- Dostępność Deribit dla rezydenta Polski i warunki depozytu sprawdzę dopiero przy kandydacie.
- Moja wiedza o rynku obejmuje to okno (wyżej), choć wyniku tej reguły nie znam.

Razem 1 próba, więc N w programie wzrośnie z 237 do 238. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(239).

## Runda 26 — weekendowy kalendarz opcji dziennych na Deribit: w sobotę o 08:00 UTC sprzedaż, w niedzielę o 08:00 kupno straddle'a z wygaśnięciem następnego dnia, test na danych opcji z lat 2020–2021, których żadna runda nie wczytała (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 1–25 (238 prób) nie dały kandydata. R25A (codzienna sprzedaż jednodniowego straddle'a) straciła: Sharpe ponad
bony −1,85. Prerejestrowana diagnostyka R25A pokazała jednak wyraźny wzór dni tygodnia. W latach 2022–2025, po
cenach transakcji i przed kosztami, opcje wygasające w niedzielę (wystawiane w sobotę) wypłaciły 72% premii na BTC
i 86% na ETH, a opcje wygasające w poniedziałek (wystawiane w niedzielę) 128% na obu monetach. Tick i opłaty
kosztowały około 8% premii. Tego wzoru nie wolno sprawdzać na tych samych danych. Runda 26 sprawdza go więc na
wcześniejszym okresie: opcje dzienne Deribit istnieją od 02–03.2020, a dane opcji sprzed 2022 roku nie były dotąd
wczytane.

Hipoteza rundy 26: rynek opcji dziennych stosuje podobną zniżkę weekendową do opcji sobotniej i niedzielnej. Tylko
opcja sobotnia (od soboty 08:00 do niedzieli 08:00) leży w całości w czasie, gdy rynki tradycyjne są zamknięte i
napływ informacji jest najmniejszy, więc jest za droga. Opcja niedzielna (od niedzieli 08:00 do poniedziałku
08:00) obejmuje otwarcie kontraktów CME w niedzielę wieczorem i sesji azjatyckiej w poniedziałek rano, gdy rynek
wycenia wiadomości z weekendu, więc jest za tania. Reguła sprzedaje pierwszą i kupuje drugą.

Źródła:
- Jones i Shemesh, „Option Mispricing Around Nontrading Periods” (Journal of Finance 2018): opcje na akcje tracą
  na wartości wyraźnie szybciej w okresach bez handlu, głównie w weekendy, bo rynek nie uwzględnia w pełni mniejszej
  wariancji w czasie zamknięcia. Długa pozycja w opcjach przez weekend przynosi średnio duże straty. Cytuję z pamięci
  streszczenia, nie z tekstu.
- French i Roll (1986): wariancja akcji z weekendu jest niewiele większa niż z jednego dnia handlu, a nie trzy razy
  większa, bo zmienność wytwarza głównie napływ informacji w godzinach handlu.
- Nie znam pracy o dniach tygodnia w cenach opcji kryptowalut. Rynek krypto działa przez cały tydzień, więc
  mechanizm z akcji przenosi się tylko częściowo, przez zamknięcie rynków tradycyjnych.

Co wiem przed testem:
- Z rundy 25: liczby z diagnostyki podane wyżej, dla lat 2022–2025. Zwrotu reguły z samymi sobotami i niedzielami na
  tych latach nie liczyłem.
- Z wiedzy ogólnej znam przebieg lat 2020–2021: hossę od około 5 do 69 tys. USD za BTC i kilka dużych ruchów w
  weekendy i poniedziałki, na przykład spadki 11.01.2021 (poniedziałek), 22.02.2021 (poniedziałek), 23.05.2021
  (niedziela) i nocny krach 4.12.2021 (sobota przed 08:00). Nie znam cen opcji z tych dni ani wyniku reguły. Taka
  wiedza może sprzyjać kupnu w niedzielę.
- Holdout: przy pobieraniu cen rozliczenia dla tej rundy funkcja przeszła przez strony z okresu holdoutu tak samo jak
  w rundzie 25. Rekordy od 1.06.2025 zostały odrzucone w kodzie przed zapisem i nic z nich nie wyświetliłem.

Co zrobiłem przed tym zapisem:
- Sprawdziłem, od kiedy istnieją opcje dzienne. W próbkach z 13.12.2019 nie było żadnej, a od 13.03.2020 były
  notowane dla BTC i ETH. Podałem tylko liczby notowanych strike'ów, bez cen.
- Pobrałem świece 1-minutowe z godziny 08:00–08:59 dla wejść w soboty i niedziele od 4.01.2020 do 26.12.2021 oraz
  ceny rozliczenia od 2020 roku, do osobnych zbiorów: dane rundy 25 są nietknięte. Policzyłem fakty bez porównywania
  cen rozliczenia ze strike'ami i bez żadnego zwrotu (niżej).
- Moduł danych rundy 25 dostał opcjonalne parametry (siatka strike'ów, dni tygodnia, nazwa zbioru). Wartości
  domyślne odtwarzają rundę 25, a jej testy przechodzą. Napisałem kod rundy i testy na danych syntetycznych.
- Fakty (wejścia w soboty i niedziele od 1.03.2020 do 26.12.2021, po 191 na monetę):
  - Para z wygaśnięciem następnego dnia była notowana we wszystkie soboty i niedziele obu monet od 03.2020. W 02.2020
    brakowało jej w 2 z 9 dni na BTC i w 6 z 9 na ETH, a w 01.2020 nie było jej wcale. Dlatego okno zaczyna się od
    wejść z 03.2020.
  - Obie nogi miały transakcję w godzinie wejścia w 171 dniach na BTC (90%; 83 soboty, 88 niedziel) i w 133 na ETH
    (70%; 61 sobót, 72 niedziele). Na ETH handel o 08:00 był rzadki do 07.2020 (0–4 dni w miesiącu).
  - Strike najbliższy ceny znalazłem w pierwszej próbie w 113 dniach na BTC i 91 na ETH, najdalej w 4. (BTC) i 10.
    (ETH). Odległość strike'u od ceny: mediana 0,59% (BTC) i 0,36% (ETH), 90. percentyl 1,07% i 0,95%.
  - Pierwsza transakcja: mediana 2 minuty (BTC) i 3 minuty (ETH) po 08:00, w ciągu 5 minut w 71% i 62% nóg.
  - Mediana obrotu w godzinie wejścia: 6,5 (call) i 5,5 (put) kontraktu na BTC, 22 i 19 na ETH.
  - Mediana ceny straddle'a: 2,0% (2020) i 3,1% (2021) ceny BTC, 2,6% i 3,4% ceny ETH.
  - Brak cen rozliczenia w dniach wygaśnięcia: 0. Brak bonów: 0 dni.

### Dane rundy 26
- Deribit, opcje dzienne BTC i ETH (odwrotne, ceny w monecie, kontrakt na 1 monetę): świece 1-minutowe od 08:00 do
  08:59 UTC w dniu wejścia dla wybranego call i put (`get_tradingview_chart_data`), zbiór `options_atm_weekend`.
- Deribit, perpetuale BTC i ETH: zamknięcie świecy godzinowej 07:00 (cena w chwili decyzji) i świece 1-minutowe od
  08:00 do 08:59 (kurs przeliczenia premii).
- Ceny rozliczenia Deribit (`get_delivery_prices`, btc_usd i eth_usd), zbiór `delivery_prices_from_2020`.
- Bony 3M: FRED DTB3 z opóźnieniem 1 dnia (w latach 2020–2021 około 0,05–0,1% rocznie). Reżimy: dzienne zamknięcie
  BTCUSDT z Binance, jak dotąd.
- Okno: wejścia od 1.03.2020 do 26.12.2021 (191 sobót i niedziel), wynik za dni wygaśnięcia od 2.03.2020 do
  27.12.2021 (666 dni), także dni bez pozycji. Okno kończy się przed pierwszym wejściem rundy 25 (31.12.2021).

### R26A — reguła (każda moneta osobno)
- Sobota, 08:00 UTC: sprzedaję straddle (1 call i 1 put z tym samym strike'iem) opcji wygasającej w niedzielę o
  08:00. Niedziela, 08:00 UTC: kupuję straddle opcji wygasającej w poniedziałek o 08:00. W inne dni nie mam pozycji.
- Cena S = zamknięcie świecy godzinowej 07:00 perpetuala. Strike K to notowany strike najbliższy S. Szukam na siatce
  250 (BTC) i 5 (ETH), do 8 kroków od najbliższego punktu siatki, a przy równej odległości wybieram niższy strike.
  Siatka jest drobniejsza niż w rundzie 25 (500 i 25), bo w 2020 roku ceny były kilka razy niższe.
- Wielkość: n = 0,25 · E / S monet na nogę, jak w rundzie 25. E to kapitał po poprzednim rozliczeniu.
- Wykonanie: każda noga po cenie otwarcia pierwszej minuty z transakcjami od 08:00 do 08:59. Sprzedaż o 1 tick
  niżej, kupno o 1 tick wyżej (0,0005 przy cenie od 0,005, 0,0001 poniżej). Premię przeliczam na USD po otwarciu
  perpetuala w tej minucie. Gdy któraś noga nie ma w tej godzinie transakcji, tego dnia na tej monecie nic nie robię.
- Opłata: min(0,03% · S, 12,5% · cena opcji · S) za każdą nogę, przy kupnie i sprzedaży. Opłaty za rozliczenie brak.
- Trzymam do wygaśnięcia, bez zabezpieczenia delty i bez stopów. Wypłata straddle'a to |D − K| po cenie rozliczenia
  D. Sprzedany daje premię minus wypłata minus opłaty, kupiony wypłatę minus premia minus opłaty. Wynik księguję na
  dzień wygaśnięcia.
- Miara: zwrot ponad bony od kapitału zaangażowanego. Dla sprzedanego straddle'a to 50% nominału bazowego obu nóg,
  jak w rundzie 25, dla kupionego zapłacona premia; łącznie najwyżej cały kapitał.
- Koszty ×2: 2 ticki i podwójne opłaty.
- **1 wariant**, bez walk-forward i bez PBO: dni, strona, strike, rozmiar i koszty są ustalone z góry. Kod:
  `cqs.strategies.weekend_straddle`, `cqs.research.run_round26`, testy `tests/test_round26.py`. Testy obejmują
  warunek, że wynik dnia nie zmienia się, gdy zmienić dane po nim.

### Ocena rundy 26
- Raport podaje:
  - fakty o danych (jak wyżej);
  - liczbę straddle'i na monetę i stronę oraz dni pominięte;
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne, połowy okna i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz 1/T dla T = liczba dni okna;
  - benchmarki w tym samym oknie;
  - wyniki osobno dla BTC i ETH oraz osobno dla sprzedaży w sobotę i kupna w niedzielę;
  - diagnostykę po przebiegu: wypłatę wobec premii na stronę, opłaty i tick wobec premii, przybliżoną zmienność
    implikowaną według dnia wejścia, najgorsze i najlepsze dni, skośność i kurtozę.
- Korelacji z wcześniejszymi strategiami nie liczę: ich dzienne wyniki zaczynają się w 2022 roku.
- Werdykt replikacji (główny wynik rundy):
  - „za mało straddle'i”, gdy jest ich mniej niż 150 (obie monety i strony razem);
  - „nie potwierdzona”, gdy Sharpe ponad bony ≤ 0;
  - „potwierdzona”, gdy PSR(0) ≥ 0,90, wynik przy kosztach ×2 jest dodatni i obie strony (sprzedaż w sobotę, kupno w
    niedzielę) mają dodatni łączny wkład;
  - „nierozstrzygnięta” w pozostałych przypadkach.
- R26A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 150 straddle'i;
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = 239; przy 666 dniach i zwrotach normalnych wymaga to Sharpe około
     2,45, przy dniach bez pozycji, skośności i grubych ogonach więcej);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie (w hossie 2020–2021 to wysoki próg);
  9. dodatni łączny wkład każdej monety;
  10. dodatni łączny wkład każdej strony.
- Potwierdzona replikacja bez spełnienia wszystkich warunków nie czyni R26A kandydatem. Reguła stałaby się wtedy
  czwartym tropem obok R9A, R21A i R24A, a sprawdzić ją mógłby tylko holdout albo handel papierowy, za zgodą
  właściciela.

### Zastrzeżenia rundy 26
- Hipoteza pochodzi z danych (diagnostyka rundy 25), dlatego testuję ją tylko na wcześniejszym okresie. Wybrałem
  dwie strony z najsilniejszym wzorem i najprostszym wyjaśnieniem, a pominąłem słabsze (wygaśnięcia w sobotę: 84% i
  90% premii; we wtorek: 113% i 114%).
- Okno jest krótkie (666 dni, w tym 2 dni z pozycją na tydzień), więc moc testu jest mała, a próg DSR wysoki.
- W 2020 roku handel opcjami dziennymi o 08:00 był rzadki, szczególnie na ETH, więc wiele dni wypada z próby, a
  pierwsza transakcja może być odległa od kwotowań. 1 tick to założenie o połowie spreadu; koszty ×2 zakładają
  2 ticki.
- Kupiony straddle ma ograniczoną stratę i dodatnią skośność, sprzedany odwrotnie. Wynik może zależeć od kilku dni z
  dużym ruchem.
- Pozostałe zastrzeżenia rundy 25 (opcje odwrotne liczone w USD, mała pojemność, dostępność Deribit w Polsce)
  obowiązują bez zmian.

Razem 1 próba, więc N w programie wzrośnie z 238 do 239. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(240).

## Runda 27 — premia za zmienność opcji miesięcznych BTC i ETH na Deribit: cotygodniowa sprzedaż straddle'a z dziennym zabezpieczeniem delty perpetualem, dane 2020–2025 (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 1–26 (239 prób) nie dały kandydata. Rundy 25 i 26 badały opcje jednodniowe. R25A (codzienna sprzedaż
jednodniowego straddle'a bez zabezpieczenia) straciła: Sharpe ponad bony −1,85, wypłata wyniosła 103% premii na BTC
i 109% na ETH. R26A (weekendowy kalendarz tych opcji) potwierdziła wzór dni tygodnia na latach 2020–2021, ale z
Sharpe 0,99 i DSR 0,37. Literatura mierzy premię za zmienność kryptowalut na horyzoncie miesiąca, a nie dnia. Runda
27 sprawdza ją na tym horyzoncie: na opcjach miesięcznych, zabezpieczonych deltą jak u Bakshiego i Kapadii.

Hipoteza rundy 27: zmienność implikowana miesięcznych opcji BTC i ETH na Deribit przewyższa średnio zmienność, która
potem się realizuje. Sprzedany straddle, zabezpieczany codziennie deltą, zarabia w przybliżeniu sumę
½ · Γ · S² · (σ_impl² − σ_zreal²) · Δt po dniach swojego życia, minus koszty. Zabezpieczenie usuwa większość ryzyka
kierunku, które w R25A decydowało o wyniku. Koszty są względnie niższe niż w opcjach dziennych: przy medianie ceny
straddle'a 10–24% ceny monety (fakty niżej) tick i opłata przy sprzedaży to około 1% premii, wobec około 8% w
opcjach dziennych. Dochodzi koszt codziennego zabezpieczenia.

Źródła: jak w rundzie 25 (Almeida, Grith, Miftachov, Wang: premia za wariancję BTC na horyzoncie miesiąca średnio 14%
rocznie w latach 07.2017–12.2022; Alexander i Imeraj; Carr i Wu 2009). Bakshi i Kapadia (2003) mierzą wynik opcji
zabezpieczonej deltą, czyli konstrukcję tej rundy, dla opcji na S&P 500: kupujący średnio traci. Żadna z tych prac
nie obejmuje lat 2023–2025 na kryptowalutach.

Co wiem przed testem:
- Z rundy 25: opcje jednodniowe w latach 2022–2025 nie miały premii. Z rund 25 i 26: opcje dzienne obejmujące
  weekend były za drogie. Opcja miesięczna obejmuje około 5 weekendów, więc jeśli tak samo wycenia weekendy, ten
  efekt sprzyja sprzedającemu. Nie liczyłem tego.
- Z wiedzy ogólnej: duże ruchy 12.03.2020, 19.05.2021, załamania z 2022 roku (Terra/Luna, FTX), 5.08.2024 i 04.2025
  oraz rekordowo niska zmienność zrealizowana BTC w 2023 roku. W takich dniach sprzedany straddle traci, a
  zabezpieczenie raz dziennie nie chroni przed ruchem w ciągu dnia.
- Fakty niżej podają medianę zmienności implikowanej przy sprzedaży według lat. Z wiedzy ogólnej z grubsza znam
  zmienność zrealizowaną BTC i ETH w tych latach, więc przybliżone porównanie da się zrobić w pamięci. Zmienności
  zrealizowanej w tym oknie nie liczyłem, wyniku żadnego straddle'a też nie.
- R2C: jak w rundzie 25, poziomu różnicy DVOL i zmienności zrealizowanej nie oglądałem.
- Holdout: cen rozliczenia nie pobierałem ponownie, używam zbioru rundy 26 (do 31.05.2025). Świece opcji kończą się
  30.05.2025 o 07:00. Żadnych danych z okresu holdoutu nie pobierałem ani nie oglądałem.

Co zrobiłem przed tym zapisem:
- Moduł `cqs.data.deribit_options` dostał ogólną funkcję wiersza opcji (`option_row`, wiersz jak w rundach 25–26;
  `atm_row` z niej korzysta, a testy rund 25 i 26 przechodzą) oraz funkcje opcji miesięcznych: termin (ostatni piątek
  miesiąca, 08:00 UTC), wybór terminu co najmniej 21 dni naprzód i świece godzinowe opcji.
- Dla 280 piątków od 3.01.2020 do 9.05.2025 pobrałem wybór strike'u (sprawdzenie kolejnych strike'ów) ze świecami
  1-minutowymi od 08:00 do 08:59 oraz świece godzinowe każdej wybranej opcji od jej pierwszej sprzedaży do godziny
  przed wygaśnięciem: 468 opcji BTC i 451 ETH, 327 724 i 327 745 świec, w nowych zbiorach `options_atm_monthly` i
  `options_monthly_hours`.
- Pierwotny plan zakładał wypełnienia jak w rundach 25–26: pierwsza minuta z transakcją od 08:00 do 08:59. Obie nogi
  miały transakcję w tej godzinie tylko w 126 tygodniach na BTC (45%) i 134 na ETH (48%), razem 260, mniej niż
  minimum 300. Przyczyną są mało płynne strike'i: obie nogi strike'u BTC niebędącego wielokrotnością 1000 miały
  transakcję w ciągu 12 godzin w 38% tygodni, a wielokrotności 1000 w 84%; na ETH 63% wobec 92% (wielokrotności 100).
  Nie zmieniłem wyboru strike'u, bo odsunąłby straddle od ceny. Wydłużyłem okno wypełnienia do 12 godzin na
  świecach godzinowych. Decyzję podjąłem na podstawie samego pokrycia transakcjami, przed policzeniem jakiegokolwiek
  zwrotu, wyniku straddle'a albo porównania ceny rozliczenia ze strike'iem.
- Sprawdziłem, że otwarcie świecy godzinowej to pierwsza transakcja w tej godzinie. Dla nóg z transakcją od 08:00 do
  08:59 równa się ono otwarciu pierwszej minuty z transakcją w 312 z 315 przypadków na BTC i w 330 z 334 na ETH. W
  godzinach z transakcjami równa się zamknięciu poprzedniej godziny tylko w 20% (BTC) i 17% (ETH) przypadków.
  Świeca bez transakcji powtarza poprzednie zamknięcie, dlatego takie godziny pomijam.
- Napisałem `cqs.strategies.hedged_straddle`, `cqs.research.run_round27` i 18 testów na danych ręcznych i
  syntetycznych: wynik bez zabezpieczenia, koszty i podział zabezpieczenia, zysk zabezpieczenia na ruchu ceny,
  opłata za rozliczenie, funding, wycena z ostatniej godziny z transakcjami, wypełnienia ze świec godzinowych, brak
  zaglądania w przyszłość i pominięcie tygodnia bez transakcji obu nóg.
- Fakty (280 piątków na monetę, bez zwrotów):
  - Termin miesięczny co najmniej 21 dni naprzód był notowany we wszystkich tygodniach obu monet. Okres do
    wygaśnięcia: 21–49 dni, mediana 35.
  - Strike najbliższy ceny znalazłem w pierwszej próbie w 195 tygodniach na BTC i w 69 na ETH, najdalej w 6. (BTC) i
    20. (ETH) próbie. Odległość strike'u od ceny: mediana 0,60% (BTC) i 0,74% (ETH), 90. percentyl 1,73% i 1,97%.
  - Obie nogi z transakcją w ciągu 12 godzin: 211 tygodni na BTC (75%) i 225 na ETH (80%), razem 436. Według lat
    (2020–2025, z 52, 53, 52, 52, 52 i 19 tygodni): BTC 47, 34, 31, 38, 44 i 17; ETH 33, 42, 46, 44, 43 i 17. Tylko
    jedna noga z transakcją: 3 tygodnie na BTC i 9 na ETH.
  - Wybrany strike był wielokrotnością 1000 w 81% tygodni na BTC i wielokrotnością 100 w 60% na ETH.
  - Wypełnienie: mediana w pierwszej godzinie, 90. percentyl 2 godziny (BTC) i 3 godziny (ETH) po 08:00; w pierwszej
    godzinie 74% i 73% nóg.
  - Mediana ceny straddle'a w ułamku ceny monety (2020–2025): BTC 14,0%, 19,2%, 14,4%, 10,0%, 13,0% i 11,8%; ETH
    16,0%, 24,4%, 18,2%, 10,4%, 15,2% i 14,1%.
  - Mediana zmienności implikowanej przy sprzedaży: BTC 59%, 82%, 66%, 44%, 53% i 51%; ETH 75%, 95%, 77%, 45%, 61%
    i 66%.
  - Dzienne wyceny: noga miała transakcję w ciągu 24 godzin przed wyceną w 92% wycen na BTC (13 200 wycen nóg) i w
    90% na ETH (14 082). W pozostałych wycena używa ostatniej znanej zmienności.
  - Brak cen rozliczenia dla 65 terminów: 0. Brak bonów: 0 dni. Brak świec perpetuala z 07:00 i 08:00: 0. Godziny
    fundingu w oknie: 47 374 na monetę.

### Dane rundy 27
- Deribit, opcje miesięczne BTC i ETH (odwrotne, ceny w monecie, kontrakt na 1 monetę): wybór strike'u i świece
  1-minutowe od 08:00 do 08:59 w dniu sprzedaży (`options_atm_monthly`; regule służą z nich tylko termin i strike)
  oraz świece godzinowe wybranych opcji do wygaśnięcia (`options_monthly_hours`: wypełnienia i wyceny).
- Deribit, perpetuale BTC i ETH: świece godzinowe (zamknięcie 07:00 to cena decyzji i wyceny, otwarcie 08:00 to cena
  wykonania zabezpieczenia, otwarcie godziny wypełnienia to kurs przeliczenia premii) i godzinowy funding.
- Ceny rozliczenia Deribit: zbiór `delivery_prices_from_2020` z rundy 26.
- Bony 3M: FRED DTB3 z opóźnieniem 1 dnia. Reżimy: dzienne zamknięcie BTCUSDT z Binance, jak dotąd.
- Okno: sprzedaże w 280 piątków od 3.01.2020 do 9.05.2025, wynik dzienny od 3.01.2020 do 30.05.2025 (1975 dni).
  Ostatnie wygaśnięcie, 30.05.2025 o 08:00, jest przed holdoutem.

### R27A — reguła (każda moneta osobno)
- Co piątek o 08:00 UTC sprzedaję straddle (1 call i 1 put z tym samym strike'iem) opcji miesięcznej, wygasającej w
  ostatni piątek miesiąca o 08:00 UTC, najbliższej z co najmniej 21 dniami do wygaśnięcia. Okres do wygaśnięcia
  wynosi więc 21–49 dni, a otwartych jest naraz 3–7 straddle'i na monetę.
- Cena S = zamknięcie świecy godzinowej 07:00 perpetuala. Strike K to notowany strike najbliższy S. Szukam na siatce
  500 (BTC) i 10 (ETH), do 20 kroków od najbliższego punktu siatki, a przy równej odległości wybieram niższy strike.
- Wielkość: n = 0,05 · E / S monet na nogę przy każdej sprzedaży, gdzie E to kapitał na początku dnia. Przy 5
  otwartych straddle'ach nominał bazowy brutto to około 0,5 E na monetę.
- Wypełnienie: każda noga po cenie otwarcia pierwszej godziny z transakcjami od 08:00 do 19:59 (świece godzinowe),
  sprzedaż o 1 tick niżej (0,0005 przy cenie od 0,005, 0,0001 poniżej). Premię przeliczam na USD po otwarciu
  perpetuala w tej godzinie. Gdy któraś noga nie ma transakcji w tych 12 godzinach, w tym tygodniu na tej monecie nic
  nie sprzedaję.
- Opłaty: przy sprzedaży min(0,03% · S, 12,5% · cena opcji · S) za nogę, przy rozliczeniu min(0,015% · D, 12,5% ·
  wypłata) za każdą nogę w pieniądzu.
- Trzymam do wygaśnięcia, bez stopów. Wypłata straddle'a to |D − K| po cenie rozliczenia D.
- Wycena codziennie o 08:00: każda noga według Blacka–Scholesa (stopa 0) przy zamknięciu perpetuala z godziny 07:00 i
  ostatniej zmienności implikowanej tej nogi. Liczę ją z ostatniej godziny z transakcjami zakończonej do 08:00
  (zamknięcie opcji i perpetuala w tej godzinie). Gdy noga nie miała transakcji, zostaje poprzednia zmienność, a na
  początku zmienność z wypełnienia.
- Zabezpieczenie codziennie o 08:00: pozycja w perpetualu równa sumie n · (Δcall + Δput) otwartych straddle'i, przy
  zmiennościach z wyceny, czyli przeciwna do delty sprzedanych opcji. Decyzja na zamknięciu 07:00, wykonanie po
  otwarciu 08:00, koszt 0,05% plus 2 pb poślizgu od obróconego nominału (`CostModel`). Pozycja płaci lub dostaje
  godzinowy funding Deribit. Straddle sprzedany danego dnia wchodzi do zabezpieczenia następnego dnia, bo o jego
  sprzedaży wiem dopiero po oknie wypełnienia.
- Wynik dnia d: zmiana wyceny opcji, wynik zabezpieczenia i funding od 08:00 dnia poprzedniego do 08:00 dnia d, plus
  sprzedaże i transakcje zabezpieczające z 08:00 dnia d, podzielone przez kapitał na początku dnia.
- Miara: zwrot ponad bony od kapitału zaangażowanego, czyli 50% nominału bazowego brutto otwartych straddle'i (jak w
  rundach 7–26), najwyżej cały kapitał.
- Koszty ×2: 2 ticki, podwójne opłaty za sprzedaż i rozliczenie, podwójny koszt zabezpieczenia.
- **1 wariant**, bez walk-forward i bez PBO: termin, strike, rozmiar, wypełnienie, zabezpieczenie i koszty są
  ustalone z góry. Kod: `cqs.strategies.hedged_straddle`, `cqs.research.run_round27`, testy `tests/test_round27.py`.

### Ocena rundy 27
- Raport podaje:
  - fakty o danych (jak wyżej);
  - liczbę straddle'i na monetę i średnią liczbę otwartych;
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne, połowy okna i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz 1/T dla T = liczba dni okna;
  - benchmarki w tym samym oknie;
  - wyniki osobno dla BTC i ETH;
  - diagnostykę po przebiegu: podział wyniku (opcje, zabezpieczenie, funding, koszty zabezpieczenia i sprzedaży,
    opłaty za rozliczenie), wypłatę wobec premii, zmienność implikowaną przy sprzedaży wobec zrealizowanej w czasie
    życia straddle'a (z cen perpetuala o 08:00), wyniki według lat, najgorsze straddle'e i dni, skośność i kurtozę,
    te same sprzedaże bez zabezpieczenia oraz korelację dziennych wyników z R9A, R21A i R24A we wspólnych dniach (od
    2022 roku).
- Werdykt: „za mało straddle'i”, gdy jest ich mniej niż 300 (obie monety razem); „negatywny”, gdy Sharpe ponad bony
  ≤ 0; „kandydat”, gdy spełnione są wszystkie warunki niżej; w pozostałych przypadkach „dodatni, bez kandydata”.
- R27A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 300 straddle'i;
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = 240; przy 1975 dniach i zwrotach normalnych wymaga to Sharpe około
     1,93, przy ujemnej skośności i grubych ogonach, typowych dla sprzedanych opcji, więcej);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji;
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie;
  9. dodatni łączny wkład każdej monety.
- Dodatni wynik bez spełnienia wszystkich warunków nie czyni R27A kandydatem. Reguła mogłaby wtedy zostać tropem, a
  sprawdzić ją mógłby tylko holdout albo handel papierowy, za zgodą właściciela.

### Zastrzeżenia rundy 27
- Regułę wypełnienia zmieniłem po obejrzeniu pokrycia transakcjami (opis wyżej), choć przed jakimkolwiek zwrotem.
  Tydzień wypada z próby, gdy noga nie ma transakcji w ciągu 12 godzin po decyzji. Zależy to głównie od płynności
  strike'u, ale o pominięciu decydują transakcje po chwili decyzji, jak w rundach 25–26 (tam w ciągu godziny).
- Cena wypełnienia to pierwsza transakcja w godzinie minus 1 tick. Nie wiem, czy była to transakcja kupna, czy
  sprzedaży, a historii arkusza zleceń nie mam. Do chwili wypełnienia cena opcji i perpetuala mogła się zmienić od
  decyzji; wycena i zabezpieczenie liczą się od ceny wypełnienia.
- Wycena dzienna pochodzi z modelu (Black–Scholes przy ostatniej zmienności z transakcji), więc przebieg dzienny i
  obsunięcie zależą od metody wyceny, a szum zmienności z pojedynczych transakcji zwiększa wahania dziennego wyniku i
  obniża zmierzony Sharpe. Wynik straddle'a od sprzedaży do rozliczenia od wyceny nie zależy, poza deltami
  zabezpieczenia.
- Zabezpieczenie raz dziennie nie chroni przed ruchem w ciągu dnia. Zabezpieczam perpetualem, a opcje rozliczają się
  po indeksie (średnia z 30 minut przed wygaśnięciem), więc różnica perpetuala i indeksu dodaje szum.
- Opcje miesięczne obejmują około 5 weekendów. Jeżeli wyceniają weekendy tak jak opcje dzienne w rundach 25–26, część
  ewentualnej premii pochodzi z tego samego źródła. Ta runda nie oddziela tych efektów.
- Okno pokrywa lata rund 25 (2022–2025) i 26 (2020–2021), ale cen opcji miesięcznych żadna runda nie wczytała (R2C
  używała tylko indeksu DVOL). Hipoteza pochodzi z literatury, nie z tych danych.
- Opcje odwrotne liczę w USD, jakby premię przeliczono od razu po wypełnieniu (jak w rundach 25–26). Pojemności nie
  badam. Dostępność Deribit w Polsce trzeba sprawdzić przed ewentualnym handlem papierowym.

Razem 1 próba, więc N w programie wzrośnie z 239 do 240. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(241).

## Runda 28 — cash-and-carry na kontraktach kwartalnych altcoinów Binance COIN-M: long spot, short najbliższego kontraktu kwartalnego na tę samą liczbę monet, gdy zablokowana baza po kosztach bije bony 3M, 12 monet, lata 2020–2025 (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 1–27 (240 prób) nie dały kandydata. Wśród reguł neutralnych rynkowo najbliżej progu była R24A: long spot BTC i
ETH, short najbliższego kontraktu kwartalnego na tę samą liczbę monet, gdy zablokowana baza bije bony 3M. W latach
2022-01..2025-05 dała Sharpe ponad bony 1,19, obsunięcie −3,7% i DSR 0,49, ale miała tylko 9 wejść. Odpadła na
liczbie niezależnych zakładów i na progu DSR (około 2,1). Runda 28 stosuje tę samą regułę do kontraktów kwartalnych
altcoinów na Binance COIN-M, na dłuższym oknie (od 09.2020).

Hipoteza rundy 28: na rynkach altcoinów kapitał arbitrażowy jest mniejszy, a popyt na dźwignię względnie większy niż
na BTC i ETH. Baza kontraktów altcoinów powinna więc być wyższa i częściej przekraczać koszty i bony. Dwanaście monet
daje wiele częściowo niezależnych epizodów. Para spot/kontrakt na tę samą liczbę monet zarabia bazę bez ekspozycji na
kierunek.

Źródła (cytowane z pamięci, bez ponownej lektury):
- Shleifer i Vishny, „The Limits of Arbitrage” (Journal of Finance, 1997): arbitraż wymaga kapitału, a jego brak
  pozwala odchyleniom cen trwać.
- Makarov i Schoar, „Trading and arbitrage in cryptocurrency markets” (Journal of Financial Economics, 2020): duże i
  trwałe różnice cen kryptowalut między rynkami tam, gdzie kapitał nie przepływa swobodnie.
- Schmeling, Schrimpf, Todorov, „Crypto carry” (BIS Working Paper 1087, 2023): baza futures BTC i ETH średnio około
  10% rocznie w latach 2019–2022, wyjaśniana popytem na dźwignię i rzadkim kapitałem arbitrażowym (opis w rundzie 24).
- Pracy o bazie kontraktów kwartalnych altcoinów nie znam. Tę lukę runda sprawdza.

Co wiem przed testem (runda jest częściowo zainspirowana danymi):
- Wynik R24A (wyżej) i diagnostyki rundy 6: średnia baza roczna BTC i ETH 7,5% i 6,4% w latach 2022-01..2025-05,
  18–19% w 2021.
- R7A (carry spot/perpetual na 50 monetach): w pierwszym oknie treningowym (2020–2021) Sharpe 9,8, w OOS 0,14. Wiem
  więc, że w latach 2020–2021 altcoiny płaciły bardzo wysoki funding, a baza ich kontraktów kwartalnych była zapewne
  też wysoka. Dlatego warunek 10 wymaga dodatniego wyniku także bez lat 2020–2021.
- Z wiedzy ogólnej: hossa 2021, bessa 2022 (Terra/Luna, FTX), rajd 2024 (ETF spot). Dzienne świece spotu tych monet
  program już wczytywał (rundy 7 i późniejsze). Cen kontraktów COIN-M altcoinów nie wczytał żaden wcześniejszy test.
- Nie policzyłem żadnej bazy kontraktów COIN-M, nie porównałem ich cen ze spotem i nie policzyłem żadnego zwrotu.

Co zrobiłem przed tym zapisem:
- `store.build` dostał odcięcie `until` („RRRR-MM”): pobiera tylko pliki archiwum z tego miesiąca i wcześniejszych.
  Dane od 06.2025 (holdout) nie trafiają na dysk.
- `cqs.data.quarterly` obsługuje kontrakty COIN-M (`build_cm`, `archive_symbols`, `cm_contract_usd`). Archiwum ma 170
  kontraktów kwartalnych 12 baz altcoinów. 155 ma pliki do 05.2025 i te pobrałem (świece godzinowe), 15 zaczyna się
  później.
- Fakty pokazały dwie wady danych. Obie usunąłem przed jakimkolwiek wynikiem:
  1. Miesięczne pliki 2023-08 kontraktów COIN-M nie mają dni 28–31.08.2023, choć pliki dzienne je mają.
     `store.build(fill_days=True)` dociąga pliki dzienne dni niepełnych w plikach miesięcznych (tylko do 05.2025) i
     dodaje świece z godzin, których brakuje. Istniejącej świecy nie zastępuje. Ponowne pobranie dociągnęło 349
     plików dziennych, w większości dni notowania i dostawy, które z natury są niepełne. Nowe świece dały tylko
     pliki dni 28–31.08.2023: po 96 w 14 kontraktach notowanych wtedy, razem 1344. Magazyn ma teraz 598 901 świec
     godzinowych.
  2. Kontrakty EOSUSD_210326, ETCUSD_210326 i TRXUSD_210326 przestały być notowane 12.01.2021 o 06:00 UTC, przed
     dostawą 26.03.2021 (pliki dzienne archiwum też się tam kończą), i nie mają następców. Silnik zamyka nogę bez
     świecy po jej ostatnim zamknięciu z poślizgiem wymuszonym 2%, a reguła R24A trzymałaby wtedy spot bez
     zabezpieczenia aż do rollu. Dlatego reguła rundy 28 zamyka pozycję, gdy spot albo trzymany kontrakt nie ma
     pełnej świecy dziennej (punkt 4 reguły).
- Licznik luk rundy 24 (`R24._gaps`) pomijał dni bez żadnej świecy godzinowej. Kontrakty USDⓈ-M rundy 24 (32
  sprawdzone) nie mają takich dni w jej oknie, więc R24A to nie dotyczy. Runda 28 liczy luki nowym licznikiem.
- Napisałem `cqs.research.run_round28` i 19 testów na danych syntetycznych i ręcznych: progi z kosztów, każda moneta
  ze swoim spotem, podział wyniku na monety zgodny z silnikiem, zysk z bazy moneta za monetę, brak wejścia poniżej
  bonów, wyjście przy brakującej świecy kontraktu i spotu, licznik luk, uzupełnianie dni i odcięcie miesiąca w
  magazynie, brak zaglądania w przyszłość, warunki kandydata i przebieg z rejestrem.
- Fakty (po ponownym pobraniu; żadna cena nie jest porównana z inną, bez bazy, bez zwrotów):
  - 1735 dni decyzji (zamknięcia od 31.08.2020 do 31.05.2025). Bony mają wartość w każdym z nich.
  - Wyceniony kontrakt frontowy (z pełną świecą dzienną): ADA i LINK (notowane od 20 i 22.07.2020) we wszystkich
    1735 dniach; BNB i DOT (od 4.11.2020) w 1669; XRP w 1643, LTC w 1642 i BCH w 1640 (notowane od 30.11–3.12.2020);
    SOL w 290 (od 14.08.2024); FIL w 99, EOS w 40, TRX w 35 i ETC w 34 (tylko kontrakty 201225 i 210326, od
    12.2020). Poza dniami bez notowanego kontraktu (przed pierwszym notowaniem i po ostatnim kontrakcie EOS, ETC,
    TRX i FIL) wycenionego kontraktu brakuje tylko EOS, ETC i TRX po 12.01.2021 (po 66 dni, do terminu rollu).
  - Monety z wycenionym kontraktem frontowym: średnio 4,4 w 2020, 7,3 w 2021, 7,0 w 2022 i 2023, 7,4 w 2024 i 8,0 w
    2025; najwyżej 11 naraz.
  - Luki: po uzupełnieniu każdy dzień życia użytych kontraktów (poza dniem notowania i dniem dostawy) ma pełną
    świecę, z wyjątkiem EOS, ETC i TRX 210326 od 12.01.2021 (po 73 dni). Spot ma pełną świecę w każdym dniu z
    kontraktem frontowym.
  - Obrót: mediana dziennego obrotu kontraktu frontowego w USD spadła z 3,2–33 mln w 2021 do 1,2–5,4 mln w 2022,
    0,33–1,6 mln w 2023, 0,14–0,94 mln w 2024 i 0,03–1,1 mln w 2025 (BCH 30 tys., DOT 70 tys.).
  - Świeca 23:00 bez transakcji (zamknięcie sprzed tej godziny): poniżej 0,6% dni z kontraktem frontowym u BNB,
    XRP, ADA, LINK, LTC, SOL i FIL, 2,5–5,7% u EOS, ETC, DOT, TRX i BCH. Świeca 00:00 następnego dnia bez transakcji
    (wykonanie po starej cenie): poniżej 0,4% dni poza BCH (4,4%), ETC i TRX (2,9%), EOS (2,5%) i DOT (2,1%).

### Dane rundy 28
- Binance spot XXXUSDT (BNB, XRP, ADA, LINK, BCH, DOT, LTC, SOL, EOS, ETC, FIL, TRX), świece dzienne z archiwum.
- Binance COIN-M: kontrakty kwartalne XXXUSD_RRMMDD, świece godzinowe z archiwum (pliki do 05.2025, dni uzupełnione z
  plików dziennych), ucięte w chwili dostawy (08:00 UTC w dniu z symbolu). Świeca dzienna jak w rundzie 24: otwarcie
  świecy 00:00 i zamknięcie świecy 23:00.
- Kontrakt COIN-M jest odwrotny (10 USD w monecie na kontrakt). Traktuję go liniowo w USD, moneta za monetę, jak
  kontrakty Deribit w rundach 6 i 24. USDT traktuję jak USD.
- Bony 3M: FRED DTB3 z opóźnieniem 1 dnia.
- Okno: decyzje od zamknięcia 31.08.2020, wynik za wszystkie dni od 1.09.2020 do 31.05.2025 (1734 dni), także bez
  pozycji. Moneta wchodzi do gry, gdy ma notowany kontrakt (punkt w czasie, także kontrakty zdjęte).

### R28A — reguła (każda moneta osobno)
- Reguła R24A bez zmian: kontrakt frontowy z rundy 6, baza roczna b = (F/S − 1) · 365/D, wejście, roll 7 dni przed
  dostawą, wyjście, gdy b spadnie poniżej bonów. Decyzja na zamknięciu dnia, wykonanie na otwarciu następnego. Cztery
  różnice:
  1. Rozmiar: spot +0,08 kapitału na monetę, kontrakt −0,08 · F/S (ta sama liczba monet). Najwięcej monet z
     wycenionym kontraktem naraz: 11, czyli najwyżej 0,88 kapitału w spocie i około tyle samo w kontraktach.
  2. Koszty: taker 0,05% od każdej transakcji. Poślizg 7 pb na spocie (razem 12 pb) i 15 pb na kontrakcie (razem 20
     pb, wobec 8 pb w rundzie 24), bo kontrakty altcoinów są cieńsze (fakty wyżej). Test z kosztami ×2.
  3. Progi wynikają z tych kosztów, jak w rundzie 24: wejście, gdy (b − rf) · (D − 7)/365 > 0,64% (pełny obrót obu
     nóg); roll, gdy (b′ − rf) · (D′ − 7)/365 > 0,40% (obrót samej nogi kontraktu).
  4. Pełna świeca: kontrakt frontowy musi mieć w dniu decyzji otwarcie i zamknięcie (inaczej go pomijam), a wejście
     wymaga też pełnej świecy spotu. Pozycja, której spot albo trzymany kontrakt nie ma w dniu decyzji pełnej
     świecy dziennej (awaria albo zdjęcie kontraktu przed dostawą), jest zamykana tego dnia („exit_missing”). Nogę
     bez świecy silnik zamknął już po jej ostatnim zamknięciu z poślizgiem 2%. Drugą nogę sprzedaję na następnym
     otwarciu. Ponowne wejście wymaga warunku wejścia.
- Żadna noga nie płaci fundingu. Wymaga konta, w którym monety ze spotu zabezpieczają kontrakt COIN-M. Likwidacji nie
  modeluję.
- Miara jak w rundach 7–27: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał.
- **1 wariant**, bez walk-forward i bez PBO: rozmiar i koszty ustalone wyżej, progi z kosztów. Kod:
  `cqs.strategies.cash_carry` (opcja rundy 28 w `plan`), `cqs.research.run_round28`, testy `tests/test_round28.py`.

### Ocena rundy 28
- Raport podaje:
  - fakty o danych (jak wyżej);
  - liczby wejść, rolli i wyjść z powodem (także „exit_missing”), udział dni w pozycji i epizody na monetę;
  - wkład netto i koszty każdej monety, podział na nogi spot i kontraktów;
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne, reżimy z dziennego zamknięcia BTCUSDT, połowy okna i podokno 2022-01..2025-05;
  - PSR(0) i DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie i ekspozycję brutto;
  - zlecenia, których silnik nie mógł wykonać, i wyjścia wymuszone;
  - korelację dziennych zwrotów z R9A, R21A, R24A i R26A.
- R28A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 20 wejść (wszystkie monety razem);
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 241; przy 1734 dniach i zwrotach normalnych
     wymaga to Sharpe około 1,97, a przy grubych ogonach więcej);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie;
  9. dodatni wynik netto (po kosztach, przed bonami) u więcej niż połowy monet, które miały wejście;
  10. dodatni Sharpe ponad bony w podoknie 1.01.2022–31.05.2025 (okno rundy 24, bez hossy bazy z lat 2020–2021).

### Zastrzeżenia rundy 28
- Runda jest częściowo zainspirowana danymi (R24A i R7A, opis wyżej). Ostatecznym testem pozostaje holdout.
- Płynność: mediana dziennego obrotu kontraktu frontowego spadła z milionów USD w 2021 do setek tysięcy w latach
  2024–2025, a u BCH i DOT w 2025 do 30–70 tys. USD. Koszt 20 pb może być za niski przy większym kapitale, a
  pojemność strategii jest mała.
- Ceny nieświeże: świeca 23:00 bez transakcji powtarza wcześniejsze zamknięcie, więc F może być starsze niż S, a
  świeca 00:00 bez transakcji daje wykonanie po starej cenie. Takich dni jest do 5,7% (BCH, TRX). Szum bazy może
  wywołać zbędne wejścia i wyjścia.
- Odwrotność kontraktu oraz USD wobec USDT traktuję w przybliżeniu (wyżej).
- Ryzyko kontrahenta (upadek giełdy), zdjęcia kontraktów przed dostawą (jak EOS, ETC i TRX) i zmiany zasad giełdy.
- Binance zawiesił większość usług w Polsce od 1.07.2026. Wykonanie wymagałoby innej giełdy z kontraktami
  kwartalnymi altcoinów. Sprawdzę to dopiero przy kandydacie.

Razem 1 próba, więc N w programie wzrośnie z 240 do 241. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(242).

## Runda 29 — czynnik adopcji sieci (NET, Cong, Karolyi, Tang i Zhao 2022): co tydzień long 30% kontraktów z najszybszym wzrostem liczby adresów z saldem, short 30% z najwolniejszym, dane on-chain Coin Metrics, lata 2021–2025 (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 1–28 sprawdzały ceny, funding, bazę, podaż tokenów, debiuty kontraktów, pozycje traderów i opcje. Żadna nie
użyła danych z samych blockchainów. Runda 29 sprawdza najprostszy czynnik fundamentalny: wzrost liczby użytkowników
sieci. Teoria efektów sieciowych (np. Cong, Li i Wang, „Tokenomics”, RFS 2021) mówi, że wartość tokena rośnie
z adopcją. Jeśli rynek wycenia adopcję z opóźnieniem, monety o szybszym przyroście użytkowników powinny w kolejnym
tygodniu zarabiać więcej niż monety o wolniejszym.

Hipoteza rundy 29: tygodniowy wzrost liczby adresów z dodatnim saldem porządkuje przekrój płynnych perpów Binance
także po próbie autorów. Źródło: Lin William Cong, G. Andrew Karolyi, Ke Tang, Weiyi Zhao, „Value Premium, Network
Adoption, and Factor Pricing of Crypto Assets”, wersja robocza z lipca 2022 (wersja opublikowana: „Crypto Value,
Factor Pricing, and Market Segmentation”, Management Science). Pracę odczytałem automatycznie, z dwóch odczytów
tekstu; liczby poniżej pochodzą z tekstu dosłownego, tabel internetowego aneksu nie widziałem. Według niej:
- próba to tygodnie od 1.01.2014 do 4.01.2021 (366 tygodni);
- czynnik NET: co tydzień monety „Core Sample” (616 monet z danymi IntoTheBlock) są dzielone na 30% najniższego,
  40% środkowego i 30% najwyższego wzrostu „total addresses with balances”; NET to portfel górny minus dolny
  (s. 17–18). Sposobu ważenia NET tekst, który odczytałem, nie podaje wprost; czynnik wartości VAL jest ważony
  kapitalizacją;
- NET zarabia średnio 3,76% tygodniowo (t = 2,82, tabela 6). Różnice skrajnych kwintyli wynoszą 2,8–4,0% tygodniowo
  (t od 2,03 do 2,85, tabela 5). Wzrost obrotu jako miara adopcji jest nieistotny. Tokeny platform mają istotnie
  większe różnice, tokeny płatnicze dodatnie, ale nieistotne (tabela 11);
- głównym czynnikiem wartości pracy jest ujemny zwrot z 52 tygodni. Ilorazy użytkowników do kapitalizacji (w tym
  adresy z saldem do kapitalizacji) nie dają według autorów istotnych portfeli long-short (s. 15). Dla VAL różnica
  maleje niemal monotonicznie z wielkością monety: od 15,1% tygodniowo w najmniejszym kwintylu do 0,8% w największym.
  Takiego podziału dla NET w odczytanym tekście nie ma.

Jak wybrałem tę hipotezę: rozważyłem też iloraz użytkowników do kapitalizacji (odrzucony, bo sama praca uznaje go za
nieistotny), zdarzenia notowań na Upbit i Coinbase (ich API są zablokowane przez sieć kontenera, odpowiedź 403) oraz
notowania spot Binance tokenów, które miały już perpa (tylko 30 zdarzeń w latach 2023–2025, za mało). Żadnej z tych
opcji nie testowałem i przy żadnej nie liczyłem zwrotów.

Co zrobiłem przed tym zapisem: napisałem kod i testy, pobrałem liczby adresów z saldem z Coin Metrics i policzyłem
fakty o danych bez zwrotów: pokrycie universe, dostępność sygnału i rozkład samego sygnału. Nie liczyłem żadnego
zwrotu, portfela ani korelacji sygnału ze zwrotami.
- Universe w oknie (niedziele od 10.01.2021 do 25.05.2025): 364 kontrakty z wycofanymi, wszystkie zmapowane przez
  Coin Metrics na aktywa. Serię AdrBalCnt w darmowym katalogu ma 47 z nich (dokładny identyfikator aktywa): 1INCH,
  ADA, ALGO, ALPHA, ANT, BAL, BAT, BCH, BNB, BSV, COMP, CRV, CVC, DASH, DGB, DOGE, DOT, ETC, ETH, FTT, GAS, ICP, KNC,
  LDO, LINK, LPT, LTC, MANA, MKR, NEO, OMG, PERP, POWR, QNT, REN, SNX, SRM, SUSHI, UMA, UNI, XLM, XRP, XTZ, XVG, YFI,
  ZEC i ZRX (kontrakty …USDT). Wszystkie mają funding.
- Średnio na niedzielę (całe universe / członkowie z serią / członkowie z sygnałem, w nawiasie najmniej z sygnałem):
  2021: 91,3 / 33,0 / 32,0 (23); 2022: 94,9 / 30,3 / 28,1 (21); 2023: 103,1 / 28,8 / 26,2 (20); 2024:
  144,5 / 27,5 / 24,6 (15); 2025: 137,6 / 23,0 / 20,5 (15). Test obejmuje więc od jednej szóstej do jednej trzeciej
  universe: stare sieci warstwy 1 i tokeny DeFi na Ethereum. Brakuje m.in. SOL, AVAX, MATIC, ATOM, NEAR, memecoinów
  i większości tokenów notowanych po 2021 r.
- Każda z 229 niedziel decyzji ma co najmniej 15 członków z sygnałem. 508 niedziel członkowskich nie ma sygnału
  (brak liczby albo seria zamrożona). Żaden dzień nie ma liczby ≤ 0 i żadne dwa kontrakty nie dzielą aktywa.
- Sygnał w 6191 niedzielach członkowskich: mediana +0,20% tygodniowo; percentyle 10, 30, 70 i 90: −0,07%, +0,06%,
  +0,42% i +1,33%; percentyle 1 i 99: −1,78% i +5,97%; skrajne −46,3% i +22,5%. Ujemny w 18,8% przypadków,
  |sygnał| > 10% w 0,47%, dokładnie 0 w 0,26%.
- Średnia korelacja rang sygnału z tygodnia na tydzień wynosi 0,62, więc rotacja nóg będzie umiarkowana.
- Udział dni bez zmiany liczby: ANT 21%, ALPHA 10%, FTT 9,4%, KNC 8,6%, UMA 8,3%, u sieci natywnych 0%.
- Pierwsza liczba: 1.01.2019 dla większości aktywów, później dla nowszych (np. LDO 17.12.2020, 1INCH 23.12.2020,
  ICP 6.05.2021).

### Dane rundy 29
- Binance: dzienne świece i funding USDⓈ-M z archiwum, z kontraktami wycofanymi, od 1.01.2020 do 31.05.2025.
- Coin Metrics Community API: dzienna metryka AdrBalCnt (liczba adresów z dodatnim saldem na koniec dnia) od
  1.01.2019 do 31.05.2025, tylko dla aktywów, które darmowy katalog podaje dla tej metryki. Zapytania kończą się na
  31.05.2025; holdout pozostaje zamknięty. Hasze odpowiedzi są w manifeście (`adr_bal.manifest.json`). Mapa
  kontraktów na aktywa pochodzi z Coin Metrics (`reference-data/markets`, już w repozytorium). Kontrakt, którego
  aktywo ma serię tylko pod identyfikatorem jednej sieci (np. `matic_eth`, `avaxc`, `shib_eth`), nie wchodzi do testu.
- Opóźnienie: liczba z dnia d jest dostępna na zamknięciu dnia d+1 (dane spoza giełdy, opóźnienie 1 dnia).

### R29A — reguła
- Sygnał na zamknięciu niedzieli t: A(t−1) / A(t−8) − 1, gdzie A(d) to AdrBalCnt aktywa z dnia d. Brak sygnału,
  gdy któraś z dwóch liczb nie istnieje albo nie jest dodatnia, albo gdy 8 liczb od t−8 do t−1 jest równych
  (seria zamrożona).
- Rynek: płynne universe point-in-time z R14A (wiek ≥ 90 dni, średni obrót z 30 dni ≥ 20 mln USDT, z kontraktami
  wycofanymi, bez BTC, indeksów, stablecoinów i znanych zmian nazwy), zawężone do członków z sygnałem.
- Portfel: na zamknięciu każdej niedzieli od 10.01.2021 do 25.05.2025, gdy co najmniej 15 członków ma sygnał,
  liczę ich rangi percentylowe (przy remisach ranga średnia).
  - Long: ranga powyżej 0,7 (górne 30%). Short: ranga do 0,3 (dolne 30%).
  - Wagi równe w nodze, +0,5 i −0,5 kapitału. Skład trzymam do następnej niedzieli.
  - Kontrakt bez świecy ma wagę 0, a reszta jego nogi przejmuje nominał. Gdy którakolwiek noga ma mniej niż 4 nazwy
    ze świecą, nie mam pozycji.
- Wykonanie i koszty jak w rundach 7–28: decyzja na zamknięciu niedzieli, wykonanie na otwarciu poniedziałku; taker
  0,05% i poślizg 10 pb (2 pb dla ETH) na każdej transakcji; rzeczywisty funding i test z kosztami ×2; pasmo
  rebalansu 20% wagi docelowej, a wejścia i wyjścia zawsze się wykonują; brak świecy kończy pozycję, a przy
  wycofaniu kontraktu silnik zamyka ją z poślizgiem 2%.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał, od 11.01.2021 do
  31.05.2025 (1602 dni, 229 niedziel decyzji). Pierwsza decyzja przypada po końcu próby autorów (4.01.2021).
- **1 wariant**, bez walk-forward i bez PBO. Żaden parametr nie jest wybierany na danych. Kod:
  `cqs.strategies.network`, `cqs.research.run_round29`, nowe funkcje `cqs.data.coinmetrics` (`catalog_assets`,
  `fetch_metric`, `download_addresses`), testy `tests/test_round29.py`. Testy obejmują warunek, że sygnał i wagi
  do dnia t się nie zmieniają, gdy zmienić liczby z dnia t i późniejsze.
- Runner odmawia przebiegu, gdy handlowany kontrakt nie ma fundingu.

### Odstępstwa od pracy (o ile znam jej metodę)
1. Dane: AdrBalCnt Coin Metrics zamiast liczby adresów z saldem z IntoTheBlock. Dla tokenów ERC-20 liczą się tylko
   salda na Ethereum, bez innych sieci i bez podziału sald giełd na klientów.
2. Rynek: 15–37 płynnych perpów Binance z serią Coin Metrics zamiast 616 monet „Core Sample”.
3. Wagi równe, jak w całym programie, zamiast (prawdopodobnie) ważonych kapitalizacją.
4. Wzrost z 7 dni liczony z liczb dziennych z opóźnieniem 1 dnia. Dokładnego okna i opóźnienia pracy nie znam.
5. Reguła serii zamrożonej, minimum 15 członków i 4 nazw w nodze to moje rozstrzygnięcia.
6. Wykonanie na otwarciu poniedziałku, z kosztami i fundingiem. Praca liczy zwroty tygodniowe bez kosztów.

### Ocena rundy 29
- Raport podaje:
  - fakty o danych (jak wyżej), niedziele z pozycjami, średnie liczby nazw w nogach i udział tygodni w nodze long
    i short dla każdego kontraktu (diagnostyka);
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku brutto na nogę long i short po latach, z fundingiem każdej nogi (diagnostyka);
  - tygodniową korelację rang sygnału ze zwrotem następnego tygodnia (od otwarcia poniedziałku do otwarcia kolejnego
    poniedziałku): średnią, t, udział dodatnich i lata (diagnostyka);
  - korelację dziennych zwrotów z R9A, R14A, R21A, R22A, R23A, R24A, R26A i R28A.
- R29A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 200 niedziel z pozycjami (z 229 w oknie);
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 242; przy 1602 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,0);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie.

### Zastrzeżenia rundy 29
- Dowody pracy pochodzą z lat 2014–2020 i z wielu małych monet. Dla VAL efekt wśród największych monet jest bliski
  zera, a dla NET podziału według wielkości nie znam. Wynik ujemny nie będzie więc zaskoczeniem.
- Test obejmuje tylko starsze sieci i tokeny DeFi na Ethereum (15–37 nazw tygodniowo, 4–12 w nodze). Wynik dotyczy
  tego podzbioru, nie całego rynku.
- Liczbę adresów mogą zawyżać airdropy, rozsyłanie pyłu i przenosiny portfeli giełd. Seria `bnb` Coin Metrics może
  dotyczyć BNB Beacon Chain, zamkniętej w 2024 r. (nie sprawdziłem), więc sygnał BNB może być wtedy zniekształcony.
  Tokeny ERC-20 tracą użytkowników przenoszących się do innych sieci.
- Coin Metrics może korygować dane wstecz, więc seria nie jest ściśle point-in-time.
- Moja wiedza o rynku obejmuje to okno, ale wyników tej reguły nie znam, a sygnał nie jest ceną.
- Okno ma 4,4 roku. Błąd standardowy rocznego Sharpe wynosi około 0,5.
- Binance zawiesił większość usług w Polsce od 1.07.2026. Wykonanie wymagałoby innej giełdy. Sprawdzę to dopiero
  przy kandydacie.

Razem 1 próba, więc N w programie wzrośnie z 241 do 242. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(243).

## Runda 30 — długoterminowe odwrócenie (czynnik wartości VAL, Cong, Karolyi, Tang i Zhao 2022): co tydzień long 30% kontraktów o najgorszym zwrocie z 52 tygodni, short 30% o najlepszym, lata 2021–2025 (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Runda 29 sprawdziła czynnik NET z pracy Conga, Karolyiego, Tanga i Zhao (wynik ujemny). Ta sama praca nazywa głównym
czynnikiem wartości kryptowalut ujemny zwrot z ostatnich 52 tygodni (NPast52): monety, które najbardziej straciły
w ostatnim roku, mają zarabiać więcej niż te, które najbardziej zyskały. Program nie testował dotąd tak długiego
horyzontu: rundy 1–4 sprawdzały momentum z 7–90 dni (H2a) i odwrócenie z 1–3 dni (H2b), runda 23 wskaźniki do 200
dni. Sygnał z 52 tygodni zmienia się powoli, więc rotacja nóg i koszty powinny być niskie, a koszty zjadły większość
wcześniejszych portfeli przekrojowych (runda 29: 22% kapitału przy obrocie 26× rocznie).

Hipoteza rundy 30: ranking ujemnego zwrotu z 52 tygodni porządkuje przekrój płynnych perpów Binance także po próbie
autorów. Źródło jak w rundzie 29 (wersja robocza z lipca 2022, odczytana automatycznie; liczby z tekstu
dosłownego, tabel aneksu nie widziałem). Według niej:
- czynnik VAL: co tydzień monety są dzielone na 30% najniższej, 40% środkowej i 30% najwyższej wartości oraz na
  połowę mniejszą i większą; sześć portfeli ważonych kapitalizacją, VAL to średnia wysokiej wartości (małe i duże)
  minus średnia niskiej (s. 17). Średnio 4,00% tygodniowo, t = 5,63 (tabela 6), próba 1.01.2014–4.01.2021
  (4007 monet z CoinMarketCap, bez stablecoinów);
- portfel long-short skrajnych decyli: 5,7% tygodniowo (t = 2,71, tabela 4). W próbie monet o kapitalizacji
  ≥ 1 mln USD różnica wynosi 1,7% tygodniowo (t = 1,44, nieistotne). Różnica maleje niemal monotonicznie z wielkością
  monety: od 15,1% tygodniowo w najmniejszym kwintylu do 0,8% w największym (s. 15);
- wkład VAL do maksymalnego kwadratu Sharpe spadł po połowie 2017 r. z ponad 30% do poniżej 5% i odbił po końcu 2019
  (rysunek 2, bez stóp zwrotu dla lat).

Co zrobiłem przed tym zapisem: napisałem kod i testy, a potem policzyłem fakty o danych. Faktem jest tylko liczba
członków universe, którzy mają zamknięcie sprzed 364 dni. Nie liczyłem wartości sygnału, jego rozkładu, żadnego
zwrotu po decyzji ani portfela.
- Universe w oknie: 364 kontrakty z wycofanymi, wszystkie z fundingiem. Wartość sygnału ma w jakiejś niedzieli
  243 z nich.
- Pierwsza niedziela z co najmniej 30 członkami z wartością to 11.07.2021 (wcześniej większość perpów nie ma roku
  historii). Od niej każda z 203 niedziel do 25.05.2025 ma co najmniej 30 takich członków.
- Średnio członków z wartością na niedzielę (najmniej–najwięcej): 2021 (od lipca) 54,6 (30–75), 2022 75,4 (47–99),
  2023 83,8 (58–109), 2024 100,4 (67–161), 2025 95,6 (76–119). Całe universe liczy wtedy średnio 95–145 członków.
  Noga ma więc od 9 do 49 nazw.

### Dane rundy 30
- Binance: dzienne świece i funding USDⓈ-M z archiwum, z kontraktami wycofanymi, od 1.01.2020 do 31.05.2025.
  Holdout pozostaje zamknięty. Innych danych runda nie używa.
- Sygnał niedzieli t używa zamknięć do zamknięcia t. Decyzja na zamknięciu niedzieli, wykonanie na otwarciu
  poniedziałku.

### R30A — reguła
- Wartość kontraktu na zamknięciu niedzieli t: −(C(t) / C(t − 364 dni) − 1), z dziennych zamknięć tego kontraktu.
  Brak wartości, gdy któreś zamknięcie nie istnieje.
- Rynek: płynne universe point-in-time z R14A (wiek ≥ 90 dni, średni obrót z 30 dni ≥ 20 mln USDT, z kontraktami
  wycofanymi, bez BTC, indeksów, stablecoinów i znanych zmian nazwy), zawężone do członków z wartością.
- Portfel: na zamknięciu każdej niedzieli od 11.07.2021 do 25.05.2025, gdy co najmniej 30 członków ma wartość,
  liczę ich rangi percentylowe (przy remisach ranga średnia).
  - Long: ranga powyżej 0,7 (30% największych przegranych roku). Short: ranga do 0,3 (30% największych
    zwycięzców).
  - Wagi równe w nodze, +0,5 i −0,5 kapitału. Skład trzymam do następnej niedzieli.
  - Kontrakt bez świecy ma wagę 0, a reszta jego nogi przejmuje nominał. Gdy którakolwiek noga ma mniej niż 5 nazw
    ze świecą, nie mam pozycji.
- Wykonanie i koszty jak w rundach 7–29: taker 0,05% i poślizg 10 pb (2 pb dla ETH) na każdej transakcji;
  rzeczywisty funding i test z kosztami ×2; pasmo rebalansu 20% wagi docelowej, a wejścia i wyjścia zawsze się
  wykonują; brak świecy kończy pozycję, a przy wycofaniu kontraktu silnik zamyka ją z poślizgiem 2%.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał, od 12.07.2021 do
  31.05.2025 (1420 dni, 203 niedziele decyzji). Pierwsza decyzja przypada po końcu próby autorów.
- **1 wariant**, bez walk-forward i bez PBO. Żaden parametr nie jest wybierany na danych; początek okna wynika tylko
  z liczby członków z wartością. Kod: `cqs.strategies.lt_reversal`, `cqs.research.run_round30`, testy
  `tests/test_round30.py`. Testy obejmują warunek, że wagi do dnia t się nie zmieniają, gdy zmienić ceny po t.
- Runner odmawia przebiegu, gdy handlowany kontrakt nie ma fundingu.

### Odstępstwa od pracy (o ile znam jej metodę)
1. Rynek: płynne perpy Binance (55–100 nazw z wartością) zamiast wszystkich monet CoinMarketCap.
2. Jedno sortowanie i wagi równe, jak w całym programie, zamiast podwójnego sortowania z wielkością i wag według
   kapitalizacji. Kapitalizacji point-in-time dla wszystkich perpów nie mam w tej formie.
3. Zwrot z 52 tygodni z zamknięć kontraktu perpetual, a nie z cen spot CoinMarketCap. Token z perpem krótszym niż rok
   nie ma wartości, nawet gdy jego spot jest starszy.
4. Wykonanie na otwarciu poniedziałku, z kosztami i fundingiem. Praca liczy zwroty tygodniowe bez kosztów.

### Ocena rundy 30
- Raport podaje:
  - fakty o danych (jak wyżej), niedziele z pozycjami, średnie liczby nazw w nogach i udział tygodni w nodze long
    i short dla każdego kontraktu (diagnostyka);
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku brutto na nogę long i short po latach, z fundingiem każdej nogi (diagnostyka);
  - tygodniową korelację rang wartości ze zwrotem następnego tygodnia (od otwarcia poniedziałku do otwarcia
    kolejnego poniedziałku): średnią, t, udział dodatnich i lata (diagnostyka);
  - korelację dziennych zwrotów z R9A, R14A, R21A, R22A, R23A, R24A, R26A, R28A i R29A.
- R30A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 180 niedziel z pozycjami (z 203 w oknie);
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 243; przy 1420 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,06);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie.

### Zastrzeżenia rundy 30
- Dowody pracy pochodzą głównie z małych monet: wśród największych różnica wynosi 0,8% tygodniowo, a w próbie
  monet ≥ 1 mln USD jest nieistotna. Wynik ujemny nie będzie więc zaskoczeniem.
- Tę samą pracę wykorzystała runda 29 (NET, wynik ujemny). Wybrałem VAL po tym wyniku, bo to główny czynnik pracy,
  a nie z powodu jakiegokolwiek zwrotu VAL na naszych danych.
- Moja wiedza o rynku obejmuje to okno. Wiem z niej ogólnie, że wielu zwycięzców hossy 2021 r. mocno straciło w 2022,
  a część przegranych 2022 r. odbiła w 2023. Nie wiem, jak wypada ta reguła po kosztach na tym universe, ale ta
  wiedza mogła wpłynąć na wybór hipotezy. Zgodnie z protokołem wynik oceniam bez taryfy ulgowej.
- Shorty największych zwycięzców to często monety w silnym trendzie wzrostowym. Krótka noga jest więc narażona na
  dalsze wzrosty i squeeze'y, a długa na monety w trwałym upadku.
- Okno ma 3,9 roku. Błąd standardowy rocznego Sharpe wynosi około 0,5.
- Binance zawiesił większość usług w Polsce od 1.07.2026. Wykonanie wymagałoby innej giełdy. Sprawdzę to dopiero
  przy kandydacie.

Razem 1 próba, więc N w programie wzrośnie z 242 do 243. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(244).

## Runda 31 — wariancja śróddzienna (Lee i Wang 2024): co tydzień long tercyla kontraktów o najniższej wariancji zrealizowanej z 15-minutowych zwrotów z 28 dni, short tercyla o najwyższej, lata 2020–2025 (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 29 i 30 sprawdziły dwa czynniki pracy Conga, Karolyiego, Tanga i Zhao (NET i VAL); oba dały wynik bliski
zera albo ujemny. Przed tą rundą przejrzałem prace z lat 2024–2026 i repozytoria na GitHubie, szukając efektu, który
nie zależy od małych monet ani od ograniczeń krótkiej sprzedaży (na perpach short jest zawsze możliwy):
- efekt kwadransa (Kim i Hansen 2026, perpy Binance): 0,5 pb brutto na sygnał, około jednej dziesiątej prowizji
  takera, więc odpada;
- arbitraż perp–spot (He, Manela, Ross i von Wachter 2024): po 2021 r. zwrot BTC i ETH 0,3–1,8% rocznie, poniżej
  bonów, a program sprawdził już carry (H4, R2A, R7A, R24A, R28A);
- rozbieżność opinii z nietypowego obrotu (Garfinkel, Hsiao i Hu 2025): efekt znika, gdy aktywo można shortować,
  więc na perpach nie powinien działać;
- funding przekrojowo (repozytorium OctopusTakopi/funding-rate-alpha): po 2021 r. Sharpe 0,77 bez poślizgu, a program
  sprawdził to już w H3a i R2B;
- niska zmienność i beta (Burggraf i Rudolf 2021, Kaya i Mostowfi 2022, Bitwise 2025): wyniki sprzeczne, liczone na
  zmienności dziennej.

Wybrałem pracę Lee i Wanga („Variance decomposition and cryptocurrency return prediction”, wersja ze stycznia 2024,
odczytana automatycznie: około 40% tekstu dosłownie, reszta ze streszczenia maszynowego; tabel w całości nie
widziałem). Według niej:
- dane: Kaiko, 15-minutowe zwroty ze środka kwotowań, 100 monet notowanych na Coinbase z co najmniej 9 miesiącami
  danych, bez stablecoinów, październik 2015 – czerwiec 2023 (średnia kapitalizacja około 5,4 mld USD według
  streszczenia);
- wariancja całkowita to tygodniowa suma kwadratów 15-minutowych zwrotów logarytmicznych; co tydzień monety są
  dzielone na tercyle według wariancji z tygodni w−3..w, a zwrot liczony jest w tygodniu w+1;
- najwyższa tercyla zarabia w kolejnym tygodniu średnio −3,6%, najniższa 0,1%; różnica wysoka minus niska wynosi
  −3,7% przy wagach równych i −3,0% przy wagach według kapitalizacji (istotna na poziomie 1%); alfa w modelu
  trzech czynników Liu, Tsyvinskiego i Wu pozostaje (według streszczenia −2,4% tygodniowo);
- efekt niosą dodatnie skoki i część ciągła wariancji, nie skoki ujemne; zmienność z dziennych zwrotów nie jest
  istotna (według streszczenia);
- mechanizm: preferencja loterii i handel detaliczny; autorzy nie znajdują wsparcia dla ograniczeń krótkiej
  sprzedaży, więc efekt może przetrwać na perpach.

Hipoteza rundy 31: ranking wariancji zrealizowanej z 15-minutowych zwrotów porządkuje przekrój płynnych perpów
Binance w kolejnym tygodniu: kontrakty o najniższej wariancji zarabiają więcej niż kontrakty o najwyższej, także po
kosztach i fundingu. Program nie testował dotąd wariancji śróddziennej: H5 skalował ekspozycję zmiennością dzienną,
runda 10 shortowała gwałtowne wzrosty (bez skutku), a H2b sprawdzał odwrócenie z 1–3 dni.

Co zrobiłem przed tym zapisem: pobrałem 15-minutowe świece członków universe (tylko miesiące archiwum do 05.2025),
napisałem kod i testy, a potem policzyłem fakty o danych. Faktem jest tylko liczba członków universe, którzy mają
wartość wariancji. Nie liczyłem wielkości wariancji, jej rozkładu, żadnego zwrotu po decyzji ani portfela.
- Universe w oknie: 364 kontrakty z wycofanymi, wszystkie ze świecami 15-minutowymi i fundingiem. Świece 363
  z nich pobrałem w tej rundzie; ETHUSDT ma plik z rundy 3, który zostawiłem bez zmian. Wartość ma każdy członek
  w każdej niedzieli (25 619 par członek–niedziela, żadnej bez wartości), więc próg 90% pokrycia nikogo nie odciął.
- Pierwsza niedziela z co najmniej 30 członkami to 6.12.2020 (wcześniej universe jest mniejsze). Od niej każda
  z 234 niedziel do 25.05.2025 ma co najmniej 30 członków z wartością.
- Średnio członków z wartością na niedzielę (najmniej–najwięcej): 2020 (grudzień) 32,8 (31–34), 2021 90,1 (31–120),
  2022 94,9 (63–118), 2023 103,1 (65–142), 2024 144,5 (105–218), 2025 137,6 (115–168). Noga ma więc od 10 do 73
  nazw.

### Dane rundy 31
- Binance USDⓈ-M z archiwum, z kontraktami wycofanymi: świece 15-minutowe (pliki miesięczne do 05.2025, braki dni
  uzupełnione plikami dziennymi do 05.2025), świece dzienne i funding od 1.01.2020 do 31.05.2025. Holdout pozostaje
  zamknięty. Innych danych runda nie używa.
- Sygnał niedzieli t używa świec, które zamykają się najpóźniej na zamknięciu t. Decyzja na zamknięciu niedzieli,
  wykonanie na otwarciu poniedziałku.

### R31A — reguła
- Wariancja kontraktu na zamknięciu niedzieli t (chwila b = poniedziałek 00:00 UTC): średnia kwadratów zwrotów
  logarytmicznych między zamknięciami sąsiednich 15-minutowych świec, które obie otwierają się w [b − 28 dni, b).
  Zwrot przez lukę (świece nie sąsiadują) się nie liczy. Brak wartości, gdy istnieje mniej niż 90% z 2687 możliwych
  zwrotów.
- Rynek: płynne universe point-in-time z R14A (wiek ≥ 90 dni, średni obrót z 30 dni ≥ 20 mln USDT, z kontraktami
  wycofanymi, bez BTC, indeksów, stablecoinów i znanych zmian nazwy), zawężone do członków z wartością.
- Portfel: na zamknięciu każdej niedzieli od 6.12.2020 do 25.05.2025, gdy co najmniej 30 członków ma wartość, liczę ich
  rangi percentylowe minus wariancji (przy remisach ranga średnia).
  - Long: ranga powyżej 2/3 (tercyla najniższej wariancji). Short: ranga do 1/3 (tercyla najwyższej wariancji).
  - Wagi równe w nodze, +0,5 i −0,5 kapitału. Skład trzymam do następnej niedzieli.
  - Kontrakt bez świecy dziennej ma wagę 0, a reszta jego nogi przejmuje nominał. Gdy którakolwiek noga ma mniej niż 5
    nazw ze świecą, nie mam pozycji.
- Wykonanie i koszty jak w rundach 7–30: taker 0,05% i poślizg 10 pb (2 pb dla ETH) na każdej transakcji;
  rzeczywisty funding i test z kosztami ×2; pasmo rebalansu 20% wagi docelowej, a wejścia i wyjścia zawsze się
  wykonują; brak świecy kończy pozycję, a przy wycofaniu kontraktu silnik zamyka ją z poślizgiem 2%.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał, od 7.12.2020 do 31.05.2025
  (1637 dni, 234 niedziele decyzji).
- **1 wariant**, bez walk-forward i bez PBO. Żaden parametr nie jest wybierany na danych: okno 28 dni, świece
  15-minutowe i tercyle pochodzą z pracy, próg 90% pokrycia i 30 członków ustaliłem przed liczeniem faktów, a początek
  okna wynika tylko z liczby członków z wartością. Kod: `cqs.strategies.realized_var`, `cqs.research.run_round31`,
  testy `tests/test_round31.py`. Testy obejmują warunek, że wariancja i wagi do dnia t się nie zmieniają, gdy zmienić
  ceny po t.
- Runner odmawia przebiegu, gdy handlowany kontrakt nie ma fundingu.

### Odstępstwa od pracy (o ile znam jej metodę)
1. Rynek: płynne perpy Binance zamiast monet notowanych na Coinbase.
2. Ceny: zamknięcia 15-minutowych świec perpa (ostatnia transakcja) zamiast środka kwotowań Kaiko. Odbicie między
   bid a ask dodaje szum, mały na płynnych kontraktach.
3. Tydzień od zamknięcia niedzieli do zamknięcia kolejnej niedzieli (UTC) i wykonanie na otwarciu poniedziałku, z
   kosztami i fundingiem. Praca liczy zwroty tygodniowe bez kosztów.
4. Tylko wagi równe (praca podaje też wagi według kapitalizacji).
5. Warunek 90% pokrycia okna zamiast wymogu 9 miesięcy danych; wiek ≥ 90 dni daje universe.
6. Kierunek: long niskiej, short wysokiej wariancji (w pracy różnica wysoka minus niska jest ujemna).

### Ocena rundy 31
- Raport podaje:
  - fakty o danych (jak wyżej), niedziele z pozycjami, średnie liczby nazw w nogach i udział tygodni w nodze long
    i short dla każdego kontraktu (diagnostyka);
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku brutto na nogę long i short po latach, z fundingiem każdej nogi, oraz betę każdej nogi i obu nóg
    razem względem BTC (diagnostyka);
  - tygodniową korelację rang minus wariancji ze zwrotem następnego tygodnia (od otwarcia poniedziałku do otwarcia
    kolejnego poniedziałku): średnią, t, udział dodatnich i lata (diagnostyka);
  - korelację dziennych zwrotów z R9A, R14A, R21A, R22A, R23A, R24A, R26A, R28A, R29A i R30A.
- R31A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 210 niedziel z pozycjami (z 234 w oknie);
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 244; przy 1637 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,0);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie.

### Zastrzeżenia rundy 31
- Noga short trzyma kontrakty najbardziej zmienne, zwykle z wyższą betą. Portfel neutralny dolarowo jest więc
  netto krótki na rynku i traci w silnych hossach (np. sezon altcoinów 2021). Wiedziałem o tym przed testem; nie
  koryguję tego, żeby zostać przy konstrukcji pracy z wagami równymi. Raport poda betę nóg.
- Okno pokrywa się z próbą autorów od 12.2020 do 06.2023, ale na innym rynku i innych danych (perpy Binance, ceny
  transakcyjne). Po 06.2023 dane są poza ich próbą.
- Krótka noga jest narażona na squeeze'y najbardziej zmiennych kontraktów (runda 10 pokazała, że gwałtowne wzrosty
  płynnych tokenów trwają dalej). Reguła nie ma stopów.
- Moja wiedza o rynku obejmuje to okno; wiem ogólnie, że wiele zmiennych altcoinów mocno straciło po 2021 r., a
  memecoiny miały okresy gwałtownych wzrostów. Nie wiem, jak wypada ta reguła po kosztach na tym universe.
- Okno ma 4,5 roku. Błąd standardowy rocznego Sharpe wynosi około 0,47.
- Binance zawiesił większość usług w Polsce od 1.07.2026. Wykonanie wymagałoby innej giełdy. Sprawdzę to dopiero
  przy kandydacie.

Razem 1 próba, więc N w programie wzrośnie z 243 do 244. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(245).

## Runda 32 — trend z kanałem Donchiana (Zarattini, Pagani i Barbon 2025): codziennie tylko long, średnia dziewięciu modeli wybicia z kanału na 20 najpłynniejszych perpach, wagi odwrotne do zmienności, lata 2021–2025 (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 29–31 sprawdziły czynniki przekrojowe (NET, VAL, wariancję śróddzienną); żaden nie dał dodatniego wyniku po
kosztach. Właściciel dopuścił swing trading. Program testował już trend w czasie: H1 (znak zwrotu z L dni; Sharpe poza
próbą 0,34 na BTC i ETH, −0,61 na całym universe), R3D (BOS na 4h, trend bez przewagi nad SMA200) i R23A (CTREND,
przekrój, wynik ujemny). Nie testował konstrukcji typowej dla funduszy trendowych: wybicia z kanału Donchiana
z kroczącym stopem, zespołu wielu horyzontów naraz i wag odwrotnych do zmienności na płynnym universe, które zmienia
się co miesiąc.

Przegląd przed wyborem (prace z lat 2025–2026 i GitHub):
- AdaptiveTrend (arXiv 2602.11708, „Systematic Trend-Following with Adaptive Portfolio Construction”, 2026):
  odrzucona. Reguła jest niedookreślona, parametry dobierano na okresie nazwanym testowym, a universe pomija
  kontrakty wycofane.
- Ponowna analiza CTREND (Pang i Wang, arXiv 2611.01951, opisana w rundzie 23): po poprawkach Sharpe spada z 2,08
  do 0,01. To niezależne potwierdzenie ujemnego wyniku R23A, a nie nowa reguła do testu.
- Zarattini, Pagani i Barbon: wybrana. Reguła jest w pełni opisana, ma jeden zestaw parametrów i jest prosta do
  wykonania na perpach.

Źródło: Carlo Zarattini, Alberto Pagani, Andrea Barbon, „Catching Crypto Trends: A Tactical Approach for Bitcoin and
Altcoins”, Swiss Finance Institute Research Paper 25-80 (wersja z 9.04.2025). Tekst odczytałem automatycznie: około
60% dosłownie (do rysunku 5), resztę w streszczeniu maszynowym. Według pracy:
- dane: dzienne OHLCV z CoinMarketCap (agregat giełd), 21 616 kryptowalut, bez stablecoinów, tokenów opakowanych
  i NFT; próba od 1.01.2015 do 19.03.2025, bez podziału na próbę i test;
- universe (sekcja 7.1), co miesiąc: notowanie od co najmniej 365 dni kalendarzowych i mediana dziennego obrotu
  z 30 dni co najmniej 2 mln USD; ranking według tej mediany, B = 20 największych. Wyjście, gdy mediana obrotu
  spadnie poniżej 1 mln USD albo gdy „mediana dziennej zmiany ceny” z tego okresu jest mniejsza niż 0,5%;
- modele: kanał Donchiana z zamknięć (góra, dół, środek) dla n ∈ {5, 10, 20, 30, 60, 90, 150, 250, 360} dni.
  Wejście long, gdy zamknięcie dotyka górnej granicy. Stop: TS(t+1) = max(TS(t), środek(t)), na start środek kanału
  z dnia wejścia. Wyjście na zamknięciu poniżej stopu. Bez ATR i mnożników;
- zespół: średnia wag dziewięciu modeli z wagą równą; w tekście głównym tylko long;
- wielkość pozycji: min(25% / σ, 200%) dla modelu w pozycji, σ to roczna zmienność z 90 dni (sekcja 4.2; sekcja
  4.3 i podpis rysunku 1 mówią o 3 miesiącach). Kapitał równy dla B aktywów, rebalans miesięczny, próg 20% tylko dla
  zmian wynikających ze zmienności;
- koszty 10 pb na transakcję od sekcji 5.1;
- wynik (tabela 4: top 20, 10 pb, próg 20%, tylko long): CAGR 18%, zmienność 9%, Sharpe 1,57, Sortino 1,97,
  maksymalne obsunięcie −11%, beta 0,08, alfa 10,8% rocznie. Sam BTC (tabela 3, 10 pb): CAGR 30%, Sharpe 1,56,
  obsunięcie −19%. Wyników rocznych ani okresu 2022–2025 osobno w odczytanym tekście nie ma;
- pozycje są przesunięte o dzień (zwrot t liczony z wagi t−1). Streszczenie deklaruje brak błędu przeżywalności,
  ale sposobu traktowania wycofanych tokenów praca nie opisuje.

Hipoteza rundy 32: zespół dziewięciu modeli wybicia z kanału Donchiana z kroczącym stopem, z wagami odwrotnymi do
zmienności, na 20 najpłynniejszych perpach USDT Binance, zarabia ponad bony po kosztach i fundingu przy małym
obsunięciu, tak jak w pracy na danych spot.

Co zrobiłem przed tym zapisem: napisałem kod i testy, a potem policzyłem fakty o danych: brakujące dni świec, liczbę
kontraktów spełniających filtry na końcach miesięcy i skład universe. Nie liczyłem stanów modeli, zespołu, wag,
zmienności portfela ani żadnego zwrotu po decyzji. Żeby wyjaśnić, dlaczego BTC nie jest członkiem w trzech
miesiącach, policzyłem medianę |zmiany dziennej| BTC na końcach miesięcy (to wejście filtra universe, nie wynik).
- Kandydaci: 473 perpy USDT od 1.01.2020 z wycofanymi, bez indeksów, stablecoinów i znanych zmian nazwy; wszystkie
  mają świece dzienne i każdy członek ma funding.
- W zapisanych plikach dziennych brakuje 323 dni w 52 kontraktach: 26–28.02.2022 w 48 kontraktach i 1–2.04.2022
  w 49, TLMUSDT 29 dni w 03.2023, BNXUSDT 26 dni (17.04, 9.06 i 10–12.08.2022 oraz 1–21.02.2023) i ICPUSDT 26 dni
  w 09.2022. Pliki 15-minutowe mają 318 z nich w komplecie (96 świec). Takie dni odbudowuję w pamięci: otwarcie pierwszej świecy, maksimum, minimum,
  zamknięcie ostatniej, sumy obrotu. Plików nie zmieniam. 5 dni ICPUSDT (22–26.09.2022) zostaje bez świecy; ICPUSDT
  nie jest członkiem w żadnym miesiącu okna. Po odbudowie żaden członek nie ma luki.
- Kontrakty spełniające filtry na końcu miesiąca: 31.12.2020 3, 31.01.2021 11, 28.02.2021 24 (pierwszy koniec
  miesiąca z co najmniej 20), 30.06.2021 30, 31.12.2021 76, 31.12.2022 118, 31.12.2023 137, 31.12.2024 201,
  31.05.2025 226. Wcześniej warunek 365 świec od początku archiwum (1.01.2020) wyklucza wszystkie kontrakty.
- 52 końce miesięcy decyzji od 28.02.2021 do 31.05.2025; skład z 31.05.2025 dotyczy już czerwca, więc nie wpływa na
  wynik. Każdy koniec miesiąca ma 20 członków; razem 107 różnych kontraktów. Najdłużej w universe (miesięcy z 52):
  ETH, ADA, BNB i XRP 52, BTC 49, LINK i DOGE 47, SOL 45, AVAX 41, LTC 40.
- BTC wypada w decyzjach z 31.07, 31.08 i 30.09.2023, bo mediana jego |zmiany dziennej| z 30 dni wynosi 0,41–0,43%,
  poniżej progu pracy 0,5%. Stosuję filtr tak, jak go zapisano, i nie robię wyjątku dla BTC.

### Dane rundy 32
- Binance USDⓈ-M z archiwum, z kontraktami wycofanymi: świece dzienne i funding od 1.01.2020 do 31.05.2025, świece
  15-minutowe tylko do odbudowy brakujących dni (do 31.05.2025). Holdout pozostaje zamknięty. Innych danych runda nie
  używa.
- Decyzja na dziennym zamknięciu (00:00 UTC) używa świec zamkniętych najpóźniej w tej chwili; wykonanie na otwarciu
  kolejnego dnia.

### R32A — reguła
- Universe: na zamknięciu ostatniego dnia każdego miesiąca kwalifikują się perpy USDT (z wycofanymi, bez indeksów,
  stablecoinów i zmian nazwy), które tego dnia mają świecę i niezerowy wolumen, mają co najmniej 365 świec dziennych
  od 1.01.2020, medianę dziennego obrotu z 30 dni (co najmniej 25 dni z danymi) co najmniej 2 mln USDT i medianę
  bezwzględnej dziennej zmiany zamknięcia z 30 dni (co najmniej 25 zmian) co najmniej 0,5%. 20 kontraktów o
  najwyższej medianie obrotu tworzy universe od decyzji z tego zamknięcia do decyzji z ostatniego dnia następnego
  miesiąca. BTC i ETH są w universe, gdy spełniają te same warunki.
- Modele: dla każdego kontraktu i n ∈ {5, 10, 20, 30, 60, 90, 150, 250, 360} kanał z ostatnich n zamknięć dziennych
  (z dzisiejszym): góra = maksimum, dół = minimum, środek = (góra + dół) / 2. Model wchodzi, gdy zamknięcie jest
  równe górze (najwyższe zamknięcie z n dni). Stop od wejścia to środek kanału z dnia wejścia, potem
  stop(t+1) = max(stop(t), środek(t)). Wyjście, gdy zamknięcie spadnie poniżej stopu; ponowne wejście przy kolejnym
  nowym maksimum z n dni. Model ma wartość 1 w pozycji i 0 poza nią. Stany liczę na całej historii kontraktu od
  1.01.2020, także poza członkostwem, więc nowy członek może przejąć trwający trend.
- Zespół E = średnia dziewięciu modeli (0, 1/9, …, 1).
- σ: odchylenie standardowe ostatnich 90 dziennych zwrotów zamknięcie–zamknięcie (co najmniej 60) razy √365.
- Waga decydowana na zamknięciu t: w = (1/20) × min(0,25 / σ, 2) × E dla członka, 0 dla pozostałych. Tylko long;
  nominał brutto najwyżej 2 kapitały (20 × 0,1).
- Wykonanie i koszty jak w rundach 7–31: taker 0,05% i poślizg 10 pb (2 pb dla BTC i ETH) na każdej transakcji;
  rzeczywisty funding i test z kosztami ×2; pasmo rebalansu 20% wagi docelowej dla każdej zmiany poza wejściem
  i wyjściem, które zawsze się wykonują; brak świecy kończy pozycję, a przy wycofaniu kontraktu silnik zamyka ją
  z poślizgiem 2%.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał, od 1.03.2021 do
  31.05.2025 (1553 dni, 51 miesięcy wyniku z 52 decyzji miesięcznych).
- **1 wariant**, bez walk-forward i bez PBO. Wszystkie parametry modelu, wag i universe pochodzą z pracy. Ode mnie
  pochodzą: odczytanie „mediany dziennej zmiany ceny” jako zmiany bezwzględnej (zmiana ze znakiem wykluczyłaby
  prawie wszystkie monety, a filtr ma usuwać monety o stałej cenie) i wymóg 25 z 30 dni w medianach, ustalony po
  wykryciu luk w świecach dziennych (fakt o licznościach), przed jakimkolwiek zwrotem. Początek okna wynika tylko
  z liczby kontraktów spełniających filtry. Kod: `cqs.strategies.donchian_trend`, `cqs.research.run_round32`,
  testy `tests/test_round32.py`. Testy obejmują przypadki ze znanym wynikiem (wejście, stop, wyjście, remis z górą
  kanału, skład universe, odbudowę dni) i warunek, że wagi do dnia t się nie zmieniają, gdy zmienić ceny po t.
- Runner odmawia przebiegu, gdy handlowany kontrakt nie ma fundingu.

### Odstępstwa od pracy (o ile znam jej metodę)
1. Rynek: perpy USDT Binance zamiast agregatu spot z CoinMarketCap, z fundingiem.
2. Wiek: co najmniej 365 świec dziennych perpa od początku archiwum (1.01.2020) zamiast 365 dni od notowania monety.
   Dlatego pierwsza decyzja przypada na 28.02.2021.
3. Warunki wyjścia pracy (mediana obrotu poniżej 1 mln USD, mediana zmiany poniżej 0,5%) sprawdzam tylko na końcu
   miesiąca, jako część kwalifikacji z progiem obrotu 2 mln.
4. Kapitał członka to codziennie 1/20 bieżącego kapitału; praca wyrównuje kapitał między aktywami co miesiąc.
5. Pasmo 20% obejmuje każdą zmianę poza wejściem i wyjściem: dryf cen, zmianę σ i zmianę zespołu. W pracy próg
   dotyczy tylko zmian σ. Gdy w pozycji jest co najmniej 5 z 9 modeli, zmiana o jeden model (mniej niż 20% wagi
   docelowej) może więc poczekać do kolejnej zmiany.
6. Koszty: 15 pb na stronę dla altcoinów i 7 pb dla BTC i ETH zamiast 10 pb, plus funding.
7. Dzienne zamknięcie Binance o 00:00 UTC; brakujące dni odbudowane ze świec 15-minutowych.

### Ocena rundy 32
- Raport podaje:
  - fakty o danych (jak wyżej) oraz decyzje: liczbę wejść kontraktów z pozycji zerowej, udział dni z pozycją,
    średnią liczbę pozycji, średni i maksymalny nominał brutto, średnią wartość zespołu u członków, liczbę epizodów
    pozycji i ich średnią długość (diagnostyka);
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie i wynik przy kosztach ×2;
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - benchmarki w tym samym oknie;
  - podział wyniku brutto: ceny i funding, BTC i ETH wobec pozostałych kontraktów po latach, najlepsze i najgorsze
    kontrakty, betę względem BTC oraz wynik pracy dla porównania (diagnostyka);
  - korelację dziennych zwrotów z R9A, R14A, R21A, R22A, R23A, R24A, R26A, R28A, R29A, R30A i R31A.
- R32A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 100 wejść kontraktów z pozycji zerowej w oknie;
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 245; przy 1553 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,0);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie.

### Zastrzeżenia rundy 32
- Próba pracy (2015 – 03.2025) obejmuje prawie całe nasze okno. To powtórzenie na innym rynku i innych danych, nie
  test na nowym okresie. Nowe dane dałby dopiero holdout.
- Praca podaje Sharpe 1,57 przy 10 pb i bez fundingu, poniżej progu DSR (około 2,0). Nawet wierne powtórzenie
  najpewniej nie przejdzie warunku 3. Wynik dodatni, ale poniżej progu, będzie tropem, nie kandydatem.
- Long na perpach płaci funding w hossach (w 2021 r. często 0,03–0,1% na 8 godzin). Praca na spocie tego kosztu nie
  ma i może on zjeść dużą część zysku z trendów.
- Moja wiedza o rynku obejmuje to okno: wiem, że 2021 r. był hossą altcoinów, 2022 r. bessą, a lata 2023–2024
  odbiciem. Trend tylko long zwykle zarabia w hossie i stoi z boku w bessie. Wyniku tej reguły po kosztach na tym
  universe nie znam.
- Okno ma 4,25 roku. Błąd standardowy rocznego Sharpe wynosi około 0,49.
- Binance zawiesił większość usług w Polsce od 1.07.2026. Wykonanie wymagałoby innej giełdy. Sprawdzę to dopiero
  przy kandydacie.

Razem 1 próba, więc N w programie wzrośnie z 244 do 245. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(246).

## Runda 33 — przekrojowy basis kontraktów kwartalnych (Chi, Hao, Hu i Ran 2023): codziennie long tercyla monet z kontraktem najtańszym względem spotu, short tercyla z najdroższym, kwartalne COIN-M Binance, lata 2020–2025 (prerejestracja 2026-11-30, przed jakimkolwiek testem tej rundy)

Rundy 29–32 nie dały kandydata. Program zarabiał dotąd głównie na poziomie basis w czasie: R24A (cash-and-carry
BTC i ETH, Sharpe 1,19) i R28A (ta sama reguła na altcoinach COIN-M, Sharpe 0,63) trzymają spot i krótki kontrakt
kwartalny tej samej monety. Przekrój basis między monetami program badał tylko na perpach, przez funding: H3a (long
dolny kwintyl fundingu, short górny, rebalans dzienny; Sharpe poza próbą 0,04) i R2B (ten sam ranking z rebalansem
co 7 lub 14 dni; 0,44). Nie badał przekroju basis kontraktów z terminem dostawy, których cena zbiega do spotu,
ani jednodniowego horyzontu, dla którego praca poniżej raportuje bardzo silny efekt.

Przegląd przed wyborem (teksty odczytane automatycznie; części obcięte znam ze streszczenia maszynowego):
- Almeida, Grith, Miftachov i Wang, „Risk Premia in the Bitcoin Market” (arXiv 2410.15195, 2025): odrzucona.
  Szacuje premię za ryzyko i premię za wariancję BTC z opcji Deribit, ale nie testuje reguły handlowej. Sprzedaż
  zmienności program sprawdził w R25A, R26A i R27A.
- Borri, Liu, Tsyvinski i Wu, „Cryptocurrency as an Investable Asset Class: Coming of Age” (arXiv 2510.14435,
  przegląd do Annual Review of Financial Economics 2026): odrzucona. Arbitraż między giełdami (CARB) wymaga 510 par
  BTC–waluta na 165 giełdach, wyniki są brutto, a według autorów tarcia blokują te transakcje. Carry na perpach BTC
  (Sharpe 6,45) to rodzina już testowana (R2A, R7A, R24A).
- He, Manela, Ross i von Wachter, „Fundamentals of Perpetual Futures” (arXiv 2212.06888, 2024): odrzucona.
  Arbitraż odchylenia perpa od spotu z progiem kosztów to wariant carry spot–perp, które program testował w R2A
  i R7A.
- Guidolin i Ionta, „Predictive sorting of cryptocurrencies based on fundamentals and sentiment” (JIFMIM 107,
  2026): odrzucona. Sortowanie tygodniowe i miesięczne według liczby użytkowników, hashrate i Google Trends;
  podobny czynnik sieciowy (NET) dał w R29A wynik ujemny, a Google Trends nie ma w danych programu.
- Chi, Hao, Hu i Ran: wybrana. Reguła jest w pełni opisana, horyzont z najsilniejszym wynikiem jest jeden, a regułę
  da się wykonać na kwartalnych COIN-M Binance, które program już ma.

Źródło: Yeguang Chi, Hao, Hu i Ran, „An empirical investigation on risk factors in cryptocurrency futures”, Journal
of Futures Markets 43(8), 2023, s. 1161–1180; odczytałem całą wersję roboczą „Factor Structure of Cryptocurrencies”
(z tabelami 1–8). Według pracy:
- dane: kontrakty kwartalne OKEx bieżącego kwartału (CQ), 12 monet, od 13.11.2017 do 31.03.2021; liczba monet
  rośnie w czasie (tabela 2: od 5 monet, portfele 1/1/1, do 12 monet, 4/4/4, od 11.09.2020). Źródła ceny spot
  praca nie podaje;
- basis (równanie 1): BB_t = (S_t − F_t^CQ) / F_t^CQ, w przybliżeniu s_t − f_t (logarytmy); tylko kontrakty CQ;
- portfele: ranking „na początku każdego dnia (tygodnia, miesiąca)” wśród wszystkich monet, trzy portfele z wagami
  równymi (górny, środkowy i dolny, np. 3/3/3); long portfel o najwyższym BB, short portfel o najniższym; 0,5 USD
  long i 0,5 USD short;
- zwroty kontraktów CQ z zamknięć minutowych zagregowanych do dni; roll o 16:00 (UTC+8) w ostatni piątek
  kwartału; czy zwroty z dnia rolla są korygowane, praca nie mówi. Stopa wolna od ryzyka: bony 1M;
- koszt transakcji: tabela 4 podaje wyniki bez kosztów i z kosztami, ale wysokości kosztu tekst nie podaje;
- wynik (tabela 4, trzymanie 1 dzień): basis high–low 326,58% rocznie bez kosztów i 304,03% z kosztami, średnio
  0,89% i 0,83% dziennie, t 7,07 i 6,60, Sharpe 3,83 i 3,57. Trzymanie tygodniowe: t 3,35 (tabela 5, bez
  oznaczenia kosztów); miesięczne: t 0,40, a według tekstu zyskowność „znika”. Wyników po latach praca nie podaje.

Hipoteza rundy 33: dzienny ranking basis kontraktów kwartalnych przewiduje zwrot kontraktów następnego dnia:
kontrakty najtańsze względem spotu zarabiają więcej niż najdroższe, także na Binance COIN-M po próbie pracy i po
kosztach.

Co zrobiłem przed tym zapisem: napisałem kod (`cqs.strategies.basis_xs`, `cqs.research.run_round33`) i 21 testów
na danych syntetycznych, pobrałem świece godzinowe kwartalnych COIN-M BTC i ETH (42 kontrakty, pliki archiwum do
05.2025, ostatnia świeca 31.05.2025 23:00) i policzyłem fakty o danych: które bazy są ważne w każdym dniu (front
z pełną świecą, transakcje w świecy 23:00, zamknięcie spotu) i obrót frontów w USD. Nie liczyłem basis ani żadnej
różnicy cen, rankingu, wag ani zwrotu na danych rzeczywistych. Fakty (dni decyzji od 1.08.2020 do 31.05.2025):
- Do 4.11.2020 ważne są tylko BTC, ETH, ADA i LINK (96 dni z 4 bazami). Pierwszy dzień z co najmniej 6 ważnymi
  bazami to 5.11.2020 (pierwszy pełny dzień kwartalnych BNB i DOT). Od niego do 31.05.2025 (1669 dni) liczba
  ważnych baz nigdy nie spada poniżej 6: 6 baz w 27 dniach, 7 w 8, 8 w 48, 9 w 1298, 10 w 254, 11 w 1, 12 w 2,
  13 w 31. Stąd k = 2 w 83 dniach, k = 3 w 1553 i k = 4 w 33.
- Dni ważne według baz: BTC i ETH codziennie; ADA 1759 i LINK 1755 (od 1.08.2020); BNB 1669 i DOT 1618 (od
  5.11.2020); XRP 1639 (od 1.12.2020); LTC 1636 (od 2.12.2020); BCH 1546 (od 4.12.2020 do 18.05.2025); EOS 39,
  ETC 33 i TRX 33 (od 12.2020 do 10.01.2021; ich kontrakty 210326 przestały być notowane 12.01.2021); FIL 99 (do
  18.03.2021, bez kolejnego kontraktu); SOL 290 (od 15.08.2024; archiwum ma jego kontrakty dopiero od 14.08.2024).
- Front bez transakcji w świecy 23:00, czyli baza nieważna tego dnia: BCH 94 dni, DOT 51, LINK 10, ADA i LTC po 6,
  XRP 4, TRX 2, EOS i ETC po 1. Spot zawsze ma zamknięcie, gdy front ma cenę.
- Ważne dni, po których front nie miał transakcji w świecy 00:00 następnego dnia (otwarcie, czyli cena wykonania,
  jest wtedy ostatnią ceną transakcji): 42 z 15 646 (0,3%): DOT 21 (2023 r. 5, 2024 r. 2, 2025 r. 14), BCH 14
  (2024 r. 3, 2025 r. 11), LTC 3, XRP 2 i LINK 2. Zostawiam konwencję świec rund 24 i 28.
- Fronty ważnych baz mają w każdym dniu tę samą datę dostawy (0 dni z różnymi), więc ranking basis rocznego jest
  w tym oknie tożsamy z rankingiem BB z pracy.
- Mediana dziennego obrotu frontu w USD: BTC 805 mln w 2021 r. i 72 mln w 2025 r., ETH 384 mln i 16 mln;
  altcoiny ważne przez cały 2021 r. od 7,8 mln (BCH) do 33 mln (BNB), w 2025 r. od 0,06 mln (BCH) i 0,07 mln (DOT)
  do 1,1 mln (SOL).
- Brakujące stopy bonów: 0.

### Dane rundy 33
- Binance COIN-M z archiwum, z kontraktami wycofanymi: świece godzinowe wszystkich kontraktów kwartalnych BTC, ETH
  i 12 altcoinów (`quarterly.CM_ALT_BASES`), pliki do 05.2025; świece dzienne spot XXXUSDT. Holdout pozostaje
  zamknięty.
- Świeca dzienna kontraktu powstaje ze świec godzinowych (otwarcie świecy 00:00, zamknięcie świecy 23:00), jak
  w rundach 24 i 28, więc F i zamknięcie spotu S dotyczą tej samej chwili (00:00 UTC).
- Bony 3M (FRED DTB3, z opóźnieniem 1 dnia) tylko do miary.

### R33A — reguła
- Bazy: BTC, ETH i 12 altcoinów COIN-M (BNB, XRP, ADA, LINK, BCH, DOT, LTC, SOL, EOS, ETC, FIL, TRX), point in
  time.
- Na zamknięciu dnia t (00:00 UTC dnia t+1) baza jest ważna, gdy:
  - ma kontrakt front według reguły rund 24 i 28: spośród kontraktów notowanych od co najmniej doby, z co najmniej
    7 dniami do dostawy (licząc od 00:00 dnia t+1) i z pełną świecą dzienną w dniu t (otwarcie i zamknięcie),
    ten o najbliższej dostawie;
  - ten front miał transakcje w świecy 23:00 dnia t, więc jego zamknięcie nie jest ceną sprzed wielu godzin;
  - spot XXXUSDT ma zamknięcie dnia t.
- Basis BB = (S − F) / F; ranking według BB × 365 / D, gdzie D to dni od 00:00 dnia t+1 do dostawy frontu. Gdy
  fronty mają wspólną dostawę (w tym oknie każdego dnia), jest to ranking BB z pracy.
- Przy n ≥ 6 ważnych bazach k = ⌊n / 3⌋: long fronty k baz o najwyższym basis (kontrakt najtańszy względem
  spotu), short fronty k baz o najniższym, +0,5/k i −0,5/k kapitału; remisy rozstrzyga nazwa bazy. Przy n < 6
  brak pozycji (w oknie to nie występuje).
- Decyzja na zamknięciu t, wykonanie na otwarciu dnia t+1, trzymanie do kolejnej decyzji (codziennie). Baza, która
  wypada z tercyla albo przestaje być ważna, jest zamykana; zmiana frontu (7 dni przed dostawą) przenosi pozycję na
  nowy kontrakt.
- Wykonanie i koszty: silnik programu; taker 0,05% na każdej transakcji; poślizg 15 pb na kontraktach altcoinów
  (runda 28) i 3 pb na kontraktach BTC i ETH (runda 24); pasmo rebalansu 20% wagi docelowej (rundy 30–32) dla
  zmian poza wejściem i wyjściem, które zawsze się wykonują; kontrakty kwartalne nie płacą fundingu. Decyzji
  w kontrakcie bez świecy następnego dnia silnik nie wykonuje (raport podaje takie przypadki), a pozycję
  w kontrakcie bez świecy zamyka z poślizgiem 2%. Kontrakty odwrotne (inverse) liczę liniowo, moneta za monetę,
  jak w rundach 6, 24 i 28.
- Miara: zwrot ponad bony 3M od depozytu równego 50% nominału brutto, najwyżej cały kapitał, od 6.11.2020 do
  31.05.2025 (1668 dni). Początek okna wynika tylko z liczby ważnych baz.
- **1 wariant**, bez walk-forward i bez PBO. Z pracy pochodzą: definicja BB, tercyle, 0,5/0,5, równe wagi
  i trzymanie 1 dzień. Ode mnie: minimum 6 baz (k ≥ 2), filtr świecy 23:00, reguła frontu oraz koszty z rund 24
  i 28 i pasmo 20%. Kod: `cqs.strategies.basis_xs`, `cqs.research.run_round33`, testy `tests/test_round33.py`.
  Testy obejmują przypadki o znanym wyniku (wartości BB, wybór frontu i roll, tercyle i remisy, wagi), fakty
  niezależne od poziomu cen i warunek, że wagi do dnia t się nie zmieniają, gdy zmienić ceny po t.

### Odstępstwa od pracy
1. Giełda i okres: Binance COIN-M od 11.2020 do 05.2025 zamiast OKEx od 11.2017 do 03.2021. Okno pokrywa się
   z próbą pracy przez 146 dni (6.11.2020–31.03.2021); pozostałe 1522 dni są po niej.
2. Monety: do 14 baz COIN-M, zwykle 9 ważnych, zamiast 12 monet OKEx; skład zmienia się z dostępnością kontraktów.
3. Front: kontrakt o najbliższej dostawie z co najmniej 7 dniami do niej (roll 7 dni przed dostawą) zamiast CQ
   do wygaśnięcia.
4. Filtr świecy 23:00 (front musi mieć transakcje w ostatniej godzinie przed zamknięciem); praca go nie ma.
5. Ranking basis w ujęciu rocznym (BB × 365/D); fronty mają w oknie zawsze wspólną dostawę, więc ranking jest
   identyczny z rankingiem BB.
6. Wykonanie na otwarciu następnego dnia (pierwsza świeca godzinowa po decyzji) zamiast zwrotów zamknięcie–zamknięcie
   z danych minutowych.
7. Koszty: 20 pb na stronę dla altcoinów i 8 pb dla BTC i ETH (taker plus poślizg); praca nie podaje wysokości
   kosztu.
8. Miara: nadwyżka nad bonami 3M od depozytu (50% nominału brutto) zamiast nad bonami 1M.
9. Kontrakty odwrotne liczone liniowo moneta za monetę.

### Ocena rundy 33
- Raport podaje:
  - fakty o danych (jak wyżej) i decyzje: dni z pozycjami po latach, średnią liczbę ważnych baz i k, dni long
    i short każdej bazy, liczbę handlowanych kontraktów, przypadki niewykonania i wymuszone wyjścia;
  - Sharpe zwrotu ponad bony, CAGR, maksymalne obsunięcie, wynik przy kosztach ×2 i przy kosztach zerowych
    (diagnostyka);
  - wyniki roczne i reżimy z dziennego zamknięcia BTCUSDT (definicje jak dotąd);
  - PSR(0) i Sharpe każdej połowy okna;
  - DSR z N = wszystkie próby programu: z wariancją 1/T dla T = 1978 dni oraz z surowszą wariancją 1/T dla T = liczba
    dni okna;
  - wynik w części okna wspólnej z próbą pracy (6.11.2020–31.03.2021) i po niej (1.04.2021–31.05.2025);
  - benchmarki w tym samym oknie;
  - wynik netto nóg long i short, wynik netto i koszty po bazach, obrót, koszty i nominał brutto (diagnostyka);
  - dzienny IC rangowy: korelację Spearmana między basis na zamknięciu t a zwrotem frontu od otwarcia t+1 do
    otwarcia t+2, średnią i statystykę t, w całym oknie i po próbie pracy (diagnostyka);
  - korelację dziennych zwrotów z R9A, R21A, R24A, R26A, R28A, R31A i R32A.
- R33A jest kandydatem tylko wtedy, gdy spełnia wszystkie warunki:
  1. co najmniej 730 dni z pozycjami;
  2. Sharpe ponad bony ≥ 1;
  3. DSR ≥ 0,95 (wariancja programu 1/1978, N = wszystkie próby, teraz 246; przy 1668 dniach i zwrotach normalnych
     wymaga to Sharpe około 2,0);
  4. dodatni Sharpe w każdej połowie okna, w miejsce PBO;
  5. maksymalne obsunięcie ≥ −25%;
  6. dodatni wynik przy kosztach ×2;
  7. Sharpe ≥ 0 w reżimach hossy, bessy i konsolidacji (reżim bez pozycji liczy się jako 0);
  8. Sharpe wyższy od najlepszego benchmarku w tym samym oknie;
  9. dodatni Sharpe po próbie pracy (1.04.2021–31.05.2025).

### Zastrzeżenia rundy 33
- Wynik pracy (Sharpe 3,57 z kosztami) jest bardzo wysoki jak na czynnik przekrojowy, a przy trzymaniu
  miesięcznym znika. Pasuje to do krótkotrwałych rozjazdów ceny kontraktu i spotu, np. nieaktualnych zamknięć
  mniej płynnych kontraktów OKEx; wykonanie na kolejnym otwarciu może taki zysk zabrać. Oczekuję wyniku dużo
  słabszego niż w pracy.
- Bliski odpowiednik, przekrój fundingu na perpach (H3a, R2B: long kontrakty tanie względem spotu, short drogie),
  dał poza próbą Sharpe 0,04 i 0,44, a obrót zjadał zysk. To przemawia przeciw tej rundzie.
- Kontrakty kwartalne altcoinów są cienkie: w latach 2023–2025 mediana dziennego obrotu frontu jest zwykle poniżej
  1 mln USD (BCH i DOT poniżej 0,1 mln w 2025 r.). Poślizg 15 pb może być za niski; test ×2 częściowo to sprawdza.
  Nawet przy dodatnim wyniku pojemność strategii byłaby bardzo mała.
- W 1553 z 1669 dni k = 3, więc każda noga to 3 bazy i wynik zależy od niewielu kontraktów.
- W 42 dniach-bazach (głównie DOT i BCH w 2025 r.) wykonanie następuje po ostatniej cenie transakcji sprzed decyzji.
  Jeśli ta cena była nieaktualna, wynik jest zawyżony; dotyczy to 0,3% dni.
- Znam wyniki R24A i R28A, w tym średni basis przy wejściu w R28A, czyli poziomy basis altcoinów w tym oknie.
  Przekroju basis między monetami ani jego związku z kolejnym dniem nie liczyłem. Wiem też, jak zachowywał się
  rynek w tym oknie (hossa 2021 r., bessa 2022 r.), ale reguła jest neutralna rynkowo (0,5/0,5), więc ta wiedza
  mniej jej dotyczy.
- 146 dni okna leży w próbie pracy; warunek 9 wymaga dodatniego wyniku po niej.
- Okno ma 4,6 roku. Błąd standardowy rocznego Sharpe wynosi około 0,47.
- Binance zawiesił większość usług w Polsce od 1.07.2026. Wykonanie wymagałoby innej giełdy. Sprawdzę to dopiero
  przy kandydacie.

Razem 1 próba, więc N w programie wzrośnie z 245 do 246. Runda 13, jeśli przebiegnie później, policzy N z rejestru
(247).

---

## Runda 34 (13.12.2026): R34A, portfel risk parity trzech tropów

### Hipoteza i uzasadnienie
Trzy tropy z tego samego okna 01.01.2022–31.05.2025 mają różne źródła zysku i niską wzajemną korelację:
R9A (short nowych perpetuali, Sharpe 1,30, DD −24,5%), R21A (short przed odblokowaniem tokenów insiderów, 0,90,
−10,1%) i R24A (cash-and-carry spot vs front kwartalny, 1,19, −3,7%). Korelacje dziennych zwrotów zapisane
w rundach 21 i 24: R9A–R21A 0,22, R9A–R24A 0,02, R21A–R24A −0,02. Żaden trop osobno nie przechodzi DSR. Hipoteza:
portfel o równym udziale ryzyka, z wagami liczonymi wyłącznie z przeszłości, ma Sharpe wyraźnie wyższy od każdego
składnika i przechodzi kryteria programu. R26A (2020–2021) nie ma wspólnych dni z pozostałymi, więc nie wchodzi.

### Reguła (`cqs.strategies.lead_portfolio`, `cqs.research.run_round34`)
- Wejście: zapisane dzienne serie zwrotów ponad bony (na marginesie, po wszystkich kosztach i fundingu)
  `R9A_oos.csv`, `R21A_daily.csv`, `R24A_daily.csv`; 1247 dni. Serie nie są przeliczane.
- Pierwszego dnia każdego miesiąca wagi w_i ∝ 1/σ_i, σ_i = odchylenie standardowe ostatnich 180 dziennych zwrotów
  składnika do dnia poprzedniego włącznie (co najmniej 60 obserwacji, inaczej wagi równe 1/3), annualizowane,
  z dolnym progiem 1%; każda waga najwyżej 0,6 (nadwyżka dzielona proporcjonalnie), suma wag 1, bez dźwigni.
  W styczniu 2022 r. wagi są równe (brak historii w oknie).
- Zwrot portfela = Σ w_i r_i (subkonta przywracane do wag dziennie, dryf ignoruję) minus koszt przebalansowania
  20 pb × Σ|Δw_i| w dniu zmiany wag (pierwsza alokacja płaci od pełnych wag).
- Koszty ×2: dodatkowy koszt każdego składnika przy kosztach ×2 (z jego zapisanego raportu) naliczam jako stały
  dzienny ubytek d_i = (ln(1+TR_i) − ln(1+TR_i,×2)) / 1247, a koszt przebalansowania podwajam. To przybliżenie
  rozkłada koszt równomiernie w czasie; na wynik łączny wpływa poprawnie, na zmienność nieznacznie.
- Jedna próba. N w programie wzrośnie z 246 do 247.

### Kryteria (wszystkie muszą być spełnione)
1. co najmniej 730 dni; 2. Sharpe ponad bony ≥ 1; 3. DSR ≥ 0,95 (wariancja 1/1978, N = 247; przy 1247 dniach
i zwrotach normalnych wymaga to Sharpe około 2,1); 4. dodatni Sharpe w każdej połowie okna (w miejsce PBO);
5. maksymalne obsunięcie ≥ −25%; 6. dodatni wynik przy kosztach ×2; 7. Sharpe ≥ 0 w hossie, bessie i konsolidacji;
8. Sharpe wyższy od najlepszego benchmarku w tym oknie (BTC SMA200, 0,915).
Diagnostyka (nie próba, nie może zostać kandydatem): portfel o równym kapitale 1/3, wagi średnie, udział miesięcy
z wagą na limicie, wkład składników, macierz korelacji, wyniki roczne.

### Zastrzeżenia rundy 34
- To nie jest niezależny test. Składniki wybrałem jako najlepsze z 246 prób, a znam ich Sharpe, obsunięcia,
  wyniki roczne i korelacje. Wynik portfela da się w dużej mierze przewidzieć: przy równym ryzyku i znanych
  korelacjach Sharpe wyniesie około (1,30 + 0,90 + 1,19) / √(3 + 2·0,22) ≈ 1,8, o ile wagi będą bliskie równego
  ryzyka. To poniżej progu DSR (około 2,1), więc oczekuję braku kandydata.
- DSR liczony z N = 247 zaniża tu karę za selekcję: portfel łączy trzy maksima z wielu prób, a nie jest jednym
  losowaniem. Nawet przy spełnieniu wszystkich kryteriów R34A będzie tylko kandydatem do potwierdzenia na danych
  spoza okna (holdout za zgodą właściciela albo handel papierowy).
- Wartość rundy jest inna: ustala z góry jedną regułę łączenia tropów, którą można sprawdzić na holdoucie
  01.06.2025–23.11.2026 bez dalszego doboru. Holdout pozostaje zamknięty.
- R21A zarabiał tylko w latach 2024–2025 (pierwsza połowa okna Sharpe −0,18); R9A ma 64% zysku w 10 dniach,
  głównie w 2025 r. Portfel dziedziczy tę koncentrację.
- Wagi zależą od zmienności; R24A ma najmniejszą zmienność, więc zapewne często dojdzie do limitu 0,6. Portfel
  będzie miał niski zwrot roczny (R24A: CAGR 3,8% ponad bony). Dźwigni nie stosuję.
- Wykonanie wymagałoby giełdy innej niż Binance (zawieszenie usług w Polsce od 1.07.2026). Sprawdzę to dopiero
  przy kandydacie.

## Test końcowy R34A na holdoucie (prerejestracja 2026-12-13, przed jakimkolwiek otwarciem holdoutu; za zgodą właściciela)

Zgoda właściciela: 13.12.2026 na karcie decyzji w wątku rundy 34 wybrał „Otwórz holdout dla R34A” (pytanie:
„Otworzyć jednorazowo holdout dla portfela R34A?”). R34A nie jest kandydatem (odpadł na DSR 0,85), więc test jest
wyjątkiem od reguły z rundy 3 (holdout tylko dla kandydata), zatwierdzonym przez właściciela. Holdout otwieram raz;
wynik jest ostateczny i nie będzie poprawiany ani powtarzany. Wcześniej przygotowany test końcowy R9A
(`final_r9a`) nie jest uruchamiany: R9A wchodzi tu jako składnik, w swojej wersji walk-forward.

### Okno i reguły (bez zmian względem rund 9, 21, 24 i 34)
- Okno oceny: 01.06.2025–23.11.2026 (541 dni, `config.HOLDOUT_START`..`HOLDOUT_END`). Miara: zwrot ponad bony
  na marginesie, jak w składnikach.
- R9A: trzy warianty stopu (brak, 0,5, 1,0) symulowane w sposób ciągły od pierwszego zapisanego słupka do końca
  holdoutu, sklejane tym samym walk-forwardem co `R9A_oos.csv` (24 mies. treningu, 3 mies. testu, okna od
  01.01.2020). Okno 04–07.2025 zachowuje swój wybór (k = 0,5); kolejne okna wybierają wariant z 24 miesięcy przed
  swoim początkiem. Zdarzenia R7C i R8B do 23.11.2026, koszyk top 20 rankingowany ze wszystkich kontraktów
  (jak w `final_r9a`).
- R21A: reguła rundy 21, ostatni dzień zdarzenia E przesunięty na 23.11.2026; koszyk top 20 ze wszystkich
  kontraktów; podaż Coin Metrics pobrana ponownie do końca holdoutu (rewizje danych historycznych możliwe).
  Harmonogramy odblokowań z pliku rundy 21 (adaptery DefiLlama z 01.04.2026) i ta sama mapa tokenów.
- R24A: reguła rundy 24 na Binance (spot + front kwartalny BTC i ETH), ostatni dzień decyzji przesunięty na
  23.11.2026. Potwierdzenie na Deribit nie jest liczone.
- Portfel: reguła R34A bez zmian. Wagi liczone na połączonej serii: zapisane serie badawcze 2022-01..2025-05,
  potem przeliczone serie holdoutu, więc pierwszy miesiąc holdoutu ważą wyłącznie dane badawcze.
- Koszty ×2: tu mam pełne przebiegi składników przy kosztach ×2 (bez przybliżenia z rundy 34); koszt przebalansowania
  ×2. Dla historii wag przy ×2 używam serii badawczych z dziennym ubytkiem z rundy 34.

### Kontrola przed otwarciem
Po odbudowie danych w nowym kontenerze najpierw, przy zamkniętym holdoucie, przeliczam składniki na
2022-01-01..2025-05-31 i porównuję z zapisanymi seriami. Test końcowy uruchamia się tylko wtedy, gdy każdy składnik
ma korelację ≥ 0,999 z zapisem i Sharpe różny o nie więcej niż 0,02, a wybory walk-forwardu R9A są identyczne.
Wynik porównania zapisuję w `FINAL_R34A_reproduction.json` i commituję przed otwarciem.

### Reguła zaliczenia (wszystkie trzy)
1. Sharpe portfela ponad bony na 01.06.2025–23.11.2026 ≥ 1,0;
2. maksymalne obsunięcie ≥ −25%;
3. Sharpe przy kosztach ×2 > 0.
Diagnostyka (bez wpływu na werdykt): wyniki składników, korelacje, wagi, wyniki miesięczne, PSR, benchmarki w oknie.

### Zastrzeżenia
- 541 dni to krótka próba: błąd standardowy rocznego Sharpe wynosi około 0,82. Zaliczenie byłoby słabym dowodem,
  a niezaliczenie nie przekreśla tropów bez reszty. Werdykt przyjmuję jednak taki, jaki wyjdzie.
- Wiem z danych treningowych (do połowy 2026 r.) i z incydentu rundy 25, że BTC pod koniec holdoutu był znacznie
  niżej niż na jego początku. Reguły są zamrożone w tej sekcji, więc ta wiedza nie może wpłynąć na wynik.
- Harmonogramy odblokowań pochodzą z repozytorium z 01.04.2026, czyli z czasu holdoutu. Mogły zostać poprawione po
  fakcie, a tokeny notowane po budowie mapy w rundzie 21 nie dają zdarzeń. Zaniża to raczej liczbę zdarzeń R21A.
- Lista kontraktów, spot i podaż są budowane od nowa w tym kontenerze. Archiwum Binance mogło się zmienić; kontrola
  odtworzenia wyżej to wyłapie.
- Zaliczenie daje pierwszą strategię zwalidowaną poza próbą i otwiera etap 4 (handel papierowy). Wykonanie wymaga
  giełdy innej niż Binance (zawieszenie usług w Polsce od 1.07.2026) i potwierdzenia pojemności (R9A ok. 0,5 mln USD).

### Uzupełnienie przed otwarciem (13.12.2026, holdout nadal zamknięty)
Pierwsza kontrola odtworzenia nie przeszła dla R9A (korelacja 0,969), bo w odbudowanym magazynie znalazły się
kontrakty, których oryginalny magazyn nie miał: perpetuale BUSD i USDC (np. ADABUSD liczony jako „nowy kontrakt”)
oraz 18 archiwalnych duplikatów z przyrostkiem SETTLED (np. TLMUSDTSETTLED). Usunąłem je z magazynu (oryginał
zawierał tylko kontrakty USDT), a dzienne pliki kwartalników (oryginał miał tylko godzinowe). Po tym kontrola
przeszła: wszystkie trzy składniki mają korelację 1,0 z zapisem, Sharpe 1,3002 / 0,8987 / 1,1943 jak w zapisie,
a wybory walk-forwardu R9A są identyczne (`FINAL_R34A_reproduction.json`). Ta sama zawartość magazynu obowiązuje
w teście końcowym; nowe kontrakty USDT notowane w holdoucie są w nim tak jak w regule.

## Runda 35 — kompozyt trzech źródeł danych, tylko long w altach, hedge bez shortu pojedynczych altów: R35A (hedge koszykiem top-20) i R35B (hedge BTC z betą), lata 2020–2025 (prerejestracja 2026-12-14, przed jakimkolwiek testem tej rundy)

Kontekst: R34A przegrał na holdoucie (R9A −62%); holdout jest zużyty dla R9A, R21A, R24A i R34A. Właściciel
(14.12.2026): „używaj wszystkiego, ucz się na poprzednich próbach, mieszaj, kombinuj, nie zamykaj się na jednej
bazie”. Ta runda łączy trzy źródła danych i wnioski z porażek:
- R31A (wariancja 15m): sygnał porządkował przekrój (IC 0,095, t 6,6, dodatni co roku), ale portfel long–short
  przegrał (Sharpe −0,41), bo noga short trzymała kontrakty „loteryjne”: 1% tygodnio-nazw z wybuchem decydował
  o wyniku (ta sama lekcja co w R7B i R10A).
- R14A (podaż z Coin Metrics, rozwodnienie): Sharpe 0,61, kruchy, tylko 2024–2025.
- Funding przekrojowo (H3a, R2B): słaby, ale z innego źródła (pozycjonowanie dźwigni).
- R21A (short przed unlockami insiderów) jako jedyny trop utrzymał się poza próbą: mechanizm podaży działa,
  więc rozwodnienie zostaje w kompozycie.

Hipoteza: średnia rang trzech słabych, częściowo niezależnych sygnałów (niska wariancja śróddzienna, niski funding,
niskie rozwodnienie podaży) wybiera trzecią część płynnego universe, która po kosztach i fundingu zarabia więcej niż
hedge. Noga short nie trzyma pojedynczych altów: to zdywersyfikowany koszyk top-20 albo BTC.

**Uczciwość co do danych:** wszystkie trzy sygnały były już testowane na tym samym oknie, więc ta runda jest
inspirowana danymi (data-inspired). Liczy się do N, a DSR liczę po całym programie (N = 249 po tej rundzie).
Nawet wynik spełniający wszystkie progi nie jest dowodem: wymaga potwierdzenia na danych po 2026-11-23
(paper trading albo dane archiwum od 12.2026) albo, wyłącznie za zgodą właściciela, na holdoucie 06.2025–11.2026,
który dla tych reguł nie był jeszcze użyty. Wiem, że w holdoucie alty mocno spadły względem BTC; to dotyczy
obu nóg R35A (alt vs alt), ale R35B (alt vs BTC) byłby na holdoucie skażony tą wiedzą.

Co zrobiłem przed tym zapisem: pobrałem świece dzienne i funding 492 perpów USDT (pliki archiwum do 05.2025, nic
z holdoutu), świece 15-minutowe członków universe i podaż Coin Metrics; napisałem kod i testy; policzyłem fakty
o danych: tylko to, ilu członków ma każdy sygnał i kompozyt. Nie liczyłem wartości sygnałów, zwrotów ani portfeli.
- Universe w oknie: 364 kontrakty (z wycofanymi); każdy ma świece 15-minutowe, funding i mapowanie do Coin Metrics.
  Koszyk top-20 rundy 8 w oknie: 162 kontrakty. Liczności zgadzają się z R31A (ta sama pierwsza niedziela).
- Pierwsza niedziela z ≥ 30 kompozytami: 6.12.2020; od niej każda z 234 niedziel do 25.05.2025 ma ≥ 30 kompozytów.
  Okno miary: 7.12.2020–31.05.2025 (1637 dni).
- Średnio na niedzielę (członkowie / z wariancją / z fundingiem / z rozwodnieniem / z kompozytem; najmniej
  kompozytów): 2020 (XII) 32,8/32,8/32,8/25,8/32,8 (31); 2021 90,1/90,1/89,5/78,3/89,8 (31);
  2022 94,9/94,9/93,7/87,1/94,6 (63); 2023 103,1/103,1/103,0/92,2/103,0 (64); 2024 144,5/144,5/144,5/121,0/144,5
  (105); 2025 137,6/137,6/137,6/111,5/137,6 (115). Noga long ma więc od około 10 do 48 nazw.

### Dane rundy 35
- Binance USDⓈ-M z archiwum, z kontraktami wycofanymi: świece dzienne i funding od 1.01.2020, świece 15-minutowe
  (pliki do 05.2025, braki uzupełnione plikami dziennymi), wszystko do 31.05.2025.
- Coin Metrics Community: CapMrktEstUSD / PriceUSD = szacowana podaż w obiegu (jak R14A), wartość z dnia d używalna
  na zamknięciu d+1. Wartości mogą być rewidowane, więc nie są ściśle point-in-time (zastrzeżenie z R14A).
- FRED DTB3 (bony 3M) do miary nadwyżki. Holdout pozostaje zamknięty (strażnik `cqs.data.guard`).

### Reguła (wspólna dla R35A i R35B; kod `cqs.strategies.composite`, `cqs.research.run_round35`, testy `tests/test_round35.py`)
- Universe: płynne universe point-in-time z R14A (wiek ≥ 90 dni, średni obrót 30 dni ≥ 20 mln USDT, z wycofanymi,
  bez BTC, indeksów, stablecoinów).
- Na zamknięciu każdej niedzieli t (b = poniedziałek 00:00 UTC) trzy sygnały:
  1. wariancja: dokładnie jak R31A (średnia kwadratów 15-minutowych zwrotów log z 28 dni przed b, ≥ 90% pokrycia);
  2. funding: średnia stawek rozliczonych w [b − 7 dni, b), co najmniej 9 rozliczeń;
  3. rozwodnienie: wzrost szacowanej podaży z 180 dni (jak R14A z L = 180; to L wybrał walk-forward R14A,
     co zaznaczam jako wybór znany z danych).
- Każdy sygnał → ranga percentylowa wśród członków, którzy go mają, odwrócona (niska wartość = wysoka ranga).
  Kompozyt = średnia dostępnych rang, wymaga co najmniej 2 z 3 sygnałów. Wagi równe, bez estymacji.
- Long: ranga kompozytu powyżej 2/3 wśród członków z kompozytem, gdy jest ich co najmniej 30; wagi równe, razem +0,5
  kapitału; co najmniej 5 nazw ze świecą, inaczej brak pozycji. Skład do następnej niedzieli.
- **R35A**: short równymi wagami koszyka top-20 altów z rundy 8 (point-in-time, bez BTC, indeksów, stablecoinów)
  na nominał nogi long; nazwa w obu nogach się netuje.
- **R35B**: short BTCUSDT na nominał β × noga long; β = OLS dziennych zwrotów (zamknięcie–zamknięcie) koszyka long
  z równymi wagami na zwrotach BTC z 90 dni do niedzieli włącznie, co najmniej 60 obserwacji, przycięte do [0,5; 2].
- Wykonanie i koszty jak w rundach 7–34: decyzja na zamknięciu, wykonanie na otwarciu poniedziałku; taker 0,05%,
  poślizg 10 pb (2 pb BTC/ETH); rzeczywisty funding; test z kosztami ×2; pasmo rebalansu 20%; wycofanie kontraktu
  zamyka pozycję z poślizgiem 2%.
- Miara: nadwyżka ponad bony 3M od depozytu 50% nominału brutto, od poniedziałku po pierwszej niedzieli
  z ≥ 30 kompozytami do 31.05.2025.
- **2 warianty** (R35A, R35B), bez walk-forward i bez PBO, żaden parametr nie jest dobierany w tej rundzie.
- Progi kandydata (wszystkie muszą być spełnione, jak R31A): pozycje w ≥ 90% niedziel; Sharpe nadwyżki ≥ 1;
  DSR ≥ 0,95 (N programu, wariancja zerowa 1/T); obie połowy > 0; maks. obsunięcie ≥ −25%; dodatni przy kosztach ×2;
  Sharpe ≥ 0 w reżimach hossa/bessa/konsolidacja; lepszy niż najlepszy benchmark w tym samym oknie.
- Diagnostyka (nie próby): IC każdego sygnału i kompozytu, bety nóg, podział brutto, korelacje z R9A, R14A, R21A,
  R24A, R31A, R32A.
- Potwierdzenie: kandydat (albo wariant, który przejdzie wszystko poza DSR) idzie do paper tradingu od pierwszej
  niedzieli po decyzji właściciela, z tą samą regułą bez zmian; holdout tylko za zgodą właściciela.

## Paper trading R21A i R24A (decyzja właściciela 2026-12-14, zapis przed oceną jakiegokolwiek dnia od 24.11.2026)

- Decyzje właściciela: karta „Uruchomić paper trading niezmienionych reguł R21A i R24A równolegle z kolejnymi
  rundami?” → „Tak, paper trading + rundy”; karta o trybie paper w strażniku → „Tak, dodaj tryb paper”.
- Reguły R21A i R24A bez żadnej zmiany: kod `cqs.research.final_r34a.r21a` / `.r24a` (ten sam, który dał test
  końcowy R34A); runner `cqs.paper.forward`, tryb `guard.paper_trading` (CQS_PAPER=1, każde otwarcie w rejestrze).
  Lista unlocków `research/data/unlock_insider_days.csv` zostaje zamrożona w wersji z rundy 21.
- Symulacja jest ciągła od startu badań; dowodem są wyłącznie dni od 24.11.2026. Żadnych zleceń.
- Kontrola potoku (nie test): przeliczenie okresu 06.2025–11.2026 w tym kontenerze odtworzyło
  FINAL_R34A_holdout.csv dokładnie (korelacja 1,0; R21A +7,77%, R24A +0,99%).
- Funding z archiwum jest miesięczny: dni po ostatnim pliku fundingu są wstępne i zostaną przeliczone.
- Migawki `paper/runs/<dzień>.json` zapisują zdarzenia R21A w chwili przebiegu; `changed_decisions` pokazuje każdą
  późniejszą zmianę wejść (rewizje Coin Metrics, korekty archiwum).
- Ocena (z góry): po 12 miesiącach (30.11.2027), dla R21A, R24A i ich średniej 50/50 osobno. Potwierdzenie wymaga:
  Sharpe nadwyżki ≥ 1,0, maks. obsunięcie ≥ −25%, wynik dodatni przy kosztach ×2. Przegląd pośredni 31.05.2027
  to tylko raport, bez decyzji. Wynik słabszy niż próg oznacza brak potwierdzenia, bez strojenia reguł.
- Uczciwie: ten zapis powstał po pierwszym przebiegu, który pokazał już 20 dni (24.11–13.12.2026: R21A +0,14%,
  R24A bez pozycji). Progi oceny nie zostały do nich dopasowane; te dni wchodzą do oceny bez wyjątku.

## Test końcowy R26A na holdoucie (prerejestracja 2026-12-14, przed jakimkolwiek otwarciem holdoutu; za zgodą właściciela)

- Decyzja właściciela 2026-12-14 (karta „Otworzyć jednorazowo holdout 06.2025–11.2026 dla R26A (weekendowe straddle
  Deribit)?” → „Tak, test końcowy R26A”). Holdout nie był dotąd używany dla żadnej reguły na opcjach.
- Reguła R26A bez żadnej zmiany (runda 26): BTC i ETH, w sobotę 08:00 UTC sprzedaż straddle'a ATM opcji dziennej
  wygasającej w niedzielę 08:00, w niedzielę 08:00 kupno straddle'a wygasającego w poniedziałek 08:00; strike
  najbliższy cenie perpa Deribit z 07:00–08:00 (siatka 250 / 5, 8 kroków), wypełnienie o tick gorsze od pierwszej
  transakcji 08:00–08:59, opłaty i rozliczenie jak w rundzie 25, wielkość 0,25 kapitału na monetę i nogę, bez
  hedgingu, miara: nadwyżka ponad bony 3M od kapitału zaangażowanego. Kod `run_round26.simulate` i `.run`
  (z log=False) bez zmian; runner `cqs.research.final_r26a`.
- Okno: dni wygaśnięcia 1.06.2025–23.11.2026 (wejścia od soboty 31.05.2025 do niedzieli 22.11.2026).
- Kroki: (1) odtworzenie zapisanego szeregu 2020–2021 z danych pobranych od nowa przy zamkniętym holdoucie
  (korelacja ≥ 0,999 i Sharpe ±0,02; inaczej test się nie odbywa); (2) jedno otwarcie holdoutu przez
  `guard.final_test` (CQS_ALLOW_HOLDOUT=1, powód z decyzją właściciela), w nim pobranie wierszy opcji, cen dostawy
  i świec perpów z okresu holdoutu do osobnych zbiorów (`options_atm_weekend_holdout`, `delivery_prices_holdout`).
  Moduł `deribit_options` sięga po dane holdoutu tylko wewnątrz zadeklarowanego testu (zmiana z testami).
- Zaliczenie (z góry, jak R34A): Sharpe nadwyżki ≥ 1,0, maks. obsunięcie ≥ −25%, Sharpe przy kosztach ×2 (dwa ticki,
  podwójne opłaty) > 0. Wszystko inne (monety, strony, lata, miesiące, wypłata/premia, benchmarki) tylko raportuję.
  Test nigdy się nie powtarza; wynik negatywny zamyka R26A.
- Co wiem o okresie holdoutu (ujawnienie): ogólny poziom BTC (powyżej 100 tys. USD w 2025 r., około 59–62 tys.
  w końcu 11.2026, około 47 tys. w 12.2026) z wiedzy modelu i z sondy Deribit z 30.11.2026 (ceny dostawy
  25–29.11.2026, po końcu holdoutu). Nie znam żadnej ceny opcji ani premii weekendowej z okresu holdoutu. Diagnostyka
  rundy 25 (premia sobotnia BTC 0,72) dotyczy lat 2022–05.2025, przed holdoutem.
- Przebieg 1 (2026-12-14, commit f779fa0): holdout otwarty i zamknięty (oba zdarzenia w rejestrze), ale runner
  przerwał się w pobieraniu wierszy opcji: druga blokada holdoutu w `deribit_options.minutes` odmówiła pierwszego
  zapytania. Żaden wiersz opcji, żadna premia ani zwrot nie zostały policzone ani pokazane. Poprawka: `minutes`
  sięga po holdout tylko wewnątrz zadeklarowanego testu (test jednostkowy). Reguła i progi bez zmian; test
  uruchamiam ponownie.

## Runda 36 — emisja stablecoinów (USDT + USDC, Coin Metrics) jako sygnał napływu kapitału do BTC i ETH: R36A (sam napływ) i R36B (napływ i trend SMA200), lata 2020–2025 (prerejestracja 2026-12-14, przed jakimkolwiek testem tej rundy)

Kontekst: właściciel 14.12.2026: „Szukaj dalej”; koordynator: nowy mechanizm, nie wariant R9A, R21A, R24A ani R26A.
Program nie używał dotąd danych o stablecoinach. Mechanizm: nowe USDT i USDC powstają, gdy pieniądze wchodzą na rynek
krypto (i leżą na giełdach jako siła nabywcza), a umorzenia zmniejszają podaż, gdy kapitał wychodzi. Literatura jest
sprzeczna: Ante, Fiedler i Strehle (Finance Research Letters 2021, badanie zdarzeń dużych emisji 2019–2020) widzą
dodatnie nadzwyczajne zwroty BTC po emisjach; Wei (Economics Letters 2018) i Kristoufek (Finance Research Letters
2022) nie widzą wpływu na zwroty. Hipoteza jest więc otwarta, a test uczciwy.

Ryzyko znane z góry: emisja stablecoinów rośnie w hossie, więc sygnał może być tylko zastępnikiem trendu. Dlatego
R36B łączy oba źródła (podaż on-chain i cenę), a progi wymagają pokonania benchmarku SMA200 w tym samym oknie.

Co zrobiłem przed tym zapisem: pobrałem SplyCur `usdt` (wszystkie sieci) i `usdc` z Coin Metrics Community
(1.01.2019–31.05.2025, nic z holdoutu), napisałem kod i 4 testy, policzyłem tylko dostępność danych: brak luk
w obu szeregach od 06.2019; pierwsza niedziela, w której istnieją napływ, oba zamknięcia i obie średnie 200-dniowe
perpów: 19.07.2020; 254 niedziele decyzji do 25.05.2025; funding jest dla obu perpów. Nie liczyłem wartości sygnału,
jego rozkładu, zwrotów ani portfela.

### Reguła (kod `cqs.strategies.stablecoin_flow`, `cqs.research.run_round36`, testy `tests/test_round36.py`)
- S(d) = podaż USDT + USDC ostemplowana dniem d, używalna na zamknięciu d+1 (opóźnienie danych spoza giełdy);
  brak wartości, gdy brakuje któregokolwiek. Inne stablecoiny (DAI, BUSD, FDUSD, TUSD) pomijam: mały udział i FDUSD
  poza zakresem Community.
- Na zamknięciu każdej niedzieli t: napływ g(t) = S(t−1)/S(t−8) − 1 (emisja netto z 7 dni).
- **R36A**: gdy g(t) > 0, long BTCUSDT i ETHUSDT po 0,5 kapitału od otwarcia poniedziałku do następnej decyzji;
  inaczej brak pozycji.
- **R36B**: jak R36A, ale każda moneta tylko wtedy, gdy jej dzienne zamknięcie w t jest powyżej jej SMA z 200 dni.
- Wykonanie i koszty jak w rundach 7–35: taker 0,05%, poślizg 2 pb dla BTC i ETH, rzeczywisty funding, koszty ×2 jako
  test, pasmo rebalansu 20%. Miara: nadwyżka ponad bony 3M od depozytu 50% nominału, 20.07.2020–31.05.2025.
- **2 warianty**, bez walk-forward i PBO, żaden parametr nie jest dobierany: 7 dni to tygodniowy przepływ (decyzja
  co tydzień), 200 dni to standardowy filtr trendu z benchmarku programu, 0,5 na monetę jak w innych rundach.
- Progi kandydata (wszystkie): ≥ 15 wejść; Sharpe nadwyżki ≥ 1; DSR ≥ 0,95 przy N programu (251 po tej rundzie);
  obie połowy > 0; maks. obsunięcie ≥ −25%; dodatni przy kosztach ×2; Sharpe ≥ 0 w hossie, bessie i konsolidacji;
  lepszy niż najlepszy benchmark (BTC i BTC+ETH: kup i trzymaj, SMA200) w tym samym oknie.
- Diagnostyka po teście (nie próby): średni zwrot w tygodniu po napływie i po odpływie, zgodność sygnału z SMA200,
  korelacje z R21A, R24A, R32A, R35A.
- Holdout jest zużyty dla tropów programu; kandydat z tej rundy mógłby być potwierdzony tylko w paper tradingu
  albo, za zgodą właściciela, na holdoucie (dla tej reguły jeszcze nieużytym).

## Test końcowy R36A na holdoucie i paper trading R36A (prerejestracja 2026-12-14, przed jakimkolwiek otwarciem holdoutu dla R36A; za zgodą właściciela)

- Decyzja właściciela 2026-12-14 (karta „Jak potwierdzić R36A (napływ stablecoinów), skoro przeszedł 6 z 8 progów?”
  → „Holdout raz + paper trading”).
- Reguła R36A bez żadnej zmiany (runda 36), kod `run_round36.simulate`; runner `cqs.research.final_r36a`.
  Symulacja ciągła od 20.07.2020; ocenie podlegają wyłącznie dni 1.06.2025–23.11.2026 (541 dni).
- Kroki: (1) odtworzenie zapisanego szeregu 2020–2025 przy zamkniętym holdoucie: wykonane, identyczne (korelacja 1,0,
  Sharpe 1,258 = 1,258); (2) jedno otwarcie holdoutu przez `guard.final_test`; w nim pobranie SplyCur usdt i usdc do
  23.11.2026 do osobnego pliku. Świece dzienne i funding BTCUSDT i ETHUSDT z okresu holdoutu leżą już na dysku
  (pobrane do paper tradingu, czytane tylko przez strażnika); funding musi sięgać końca holdoutu.
- Zaliczenie (z góry, jak R34A i R26A): Sharpe nadwyżki ≥ 1,0, maks. obsunięcie ≥ −25%, Sharpe przy kosztach ×2 > 0.
  Uwaga z góry: R36A to długa pozycja 1× w BTC i ETH, w badanym oknie obsunięcie wyniosło −52,7%; próg −25% może nie
  zostać spełniony nawet przy dodatniej przewadze. Progu nie zmieniam. Raportuję też benchmarki, miesiące, zwroty po
  tygodniach napływu i odpływu. Test nigdy się nie powtarza.
- Co wiem o okresie holdoutu (ujawnienie): BTC spadł z ponad 100 tys. USD (2025) do około 59–62 tys. pod koniec
  11.2026 (wiedza modelu, sonda Deribit, paper trading od 24.11.2026); z wiedzy modelu wiem, że podaż stablecoinów
  w 2025 r. ogólnie rosła. Nie znam tygodniowych przepływów USDT+USDC z okresu holdoutu ani wyniku tej reguły.
- Paper trading: R36A dołącza do `cqs.paper.forward` z tą samą regułą (podaż pobierana przy każdym przebiegu, w migawce
  zapisany napływ i pozycja ostatniej niedzieli). Dowód od 24.11.2026; ocena jak R21A i R24A: 30.11.2027, Sharpe
  nadwyżki ≥ 1,0, obsunięcie ≥ −25%, dodatni przy kosztach ×2; 31.05.2027 tylko raport. Pierwszy przebieg paper
  z R36A dopiero po teście końcowym, żeby obliczenia ciągłe nie przeliczyły holdoutu wcześniej.
