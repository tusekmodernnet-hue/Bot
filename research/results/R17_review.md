# Runda 17 — przegląd wyniku po teście (2026-11-29)

Surowe wyniki rundy są w `R17A.json`, `R17A_oos.csv` i `R17_summary.json` i nie zostały zmienione. Formalnie R17A
spełniła wszystkie siedem kryteriów prerejestracji: walk-forward wybrał we wszystkich 14 oknach wariant X = 0,5%,
d = 1 s. Sharpe OOS ponad bony wyniósł 5,45, przy kosztach ×2 2,20, obsunięcie −0,75%, PBO 0,00, a DSR 1,00 przy
227 próbach. Wynik zależy jednak od założenia, które przeczy zasadom giełdy, dlatego **R17A nie jest kandydatem**
i nie wnioskuję o holdout dla niej.

## Założenie, które nie wytrzymało sprawdzenia
Backtest zakładał, że pozycja otwarta 1–2 sekundy po rozliczeniu nie płaci fundingu, bo w archiwum czas naliczenia
(calc_time) odbiega od pełnej godziny najwyżej o 47 ms. Prerejestracja wymieniała to jako ryzyko: gdyby giełda
zapisywała pozycje później, pozycja przy d = 1 s mogłaby zapłacić stawkę. Po teście sprawdziłem dokumentację giełd
(strony wczytane 2026-11-29):
- Binance, „Introduction to Binance Futures Funding Rates” (https://www.binance.com/en/support/faq/360033525031):
  „There is a 15-second deviation in the actual funding fee transaction time.” Strona podaje przykład: pozycja
  otwarta o 08:00:05 UTC może nadal zapłacić albo otrzymać funding.
- OKX, „Perpetual funding fee mechanism” (https://www.okx.com/help/360053909272): „The actual fee assessment may
  take up to a minute.” Pozycja otwarta o 00:00:20 UTC może nadal podlegać opłacie.
- Bybit (https://www.bybit.com/en/help-center/article/Funding-fee-Calculation): otwarcie lub zamknięcie pozycji
  w ciągu 5 sekund od rozliczenia nie gwarantuje wyłączenia z naliczenia.

Wejście R17A następowało w medianie 1,2–1,5 s po rozliczeniu, czyli w oknie, w którym Binance może naliczyć funding.
Strona płacąca zapłaciłaby wtedy stawkę, której backtest nie liczył.

## Co pokazują same dane
- Spadek ceny strony otrzymującej rozkłada się na pierwsze sekundy po rozliczeniu. Do mediany wejścia przy d = 1 s
  następuje 35–36% spadku. Przy d = 10 s przed wejściem następuje 99–100% spadku, a od wejścia do wyjścia cena
  zmienia się o 1–5% stawki. Warianty d = 10 s mają Sharpe od −1,1 do −4,2.
- Taki przebieg zgadza się z wyceną ryzyka naliczenia w oknie przetwarzania: cena spada w miarę, jak maleje szansa,
  że pozycja zostanie jeszcze objęta fundingiem. Wejście po 1,2–1,5 s zarabia na dalszym spadku mniej więcej tyle,
  ile wynosi oczekiwana opłata, której ta pozycja nadal podlega.

## Wrażliwość na opłatę (arytmetyka na wynikach OOS, nie nowa próba)
| Wariant (d = 1 s) | Transakcje OOS | Średni wynik bez opłaty | Średnia stawka | Wynik przy pełnej opłacie | Próg prawdopodobieństwa opłaty |
|---|---|---|---|---|---|
| X = 0,5% | 1538 | +0,44% | 1,15% | −0,71% | 0,39 |
| X = 1% | 685 | +0,76% | 1,60% | −0,85% | 0,47 |
| X = 2% | 223 | +1,12% | 2,11% | −0,99% | 0,53 |

Próg to prawdopodobieństwo naliczenia stawki, powyżej którego średni wynik jest ujemny. Cena w chwili wejścia sugeruje,
że rynek ocenia to prawdopodobieństwo na ok. 0,65 (zostaje jeszcze 65–67% spadku), czyli powyżej każdego progu.
Wyjaśnieniem jest więc okno naliczenia, a nie przewaga.

## Wniosek
Rynek wycenia funding jak dywidendę, z dokładnością do okna, w którym giełda nalicza opłatę. Sześć prób zostaje
w rejestrze i liczy się do N (227). Nie stroję tej rundy i nie testuję innych opóźnień: każde d krótsze niż 15 s
leży w oknie Binance, a przy d = 10 s ruch jest już zakończony.
