# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 9 — Klasyfikacja tekstu i analiza sentymentu
**Autor / grupa:** Maja Świniarska / [uzupełnij grupę]
**Data:** 10.12.2026

## 1. Cel ćwiczenia

Celem ćwiczenia było sprawdzenie, czy model domenowy lepiej rozpoznaje sentyment w swojej domenie i jak radzi sobie poza nią. Jako domenę wybrano **finanse**. Model domenowy `bardsai/finance-sentiment-pl-base` porównano z polskim modelem odniesienia `Voicelab/herbert-base-cased-sentiment` na tych samych 36 ręcznie oznaczonych zdaniach, podzielonych na część ogólną i część finansową (po 18 zdań). Zadaniem dodatkowym było porównanie obu klasyfikatorów z klasyfikacją zero-shot opartą na NLI (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`).

## 2. Metoda i implementacja

**Narzędzia i modele:** Hugging Face Transformers (`pipeline`), PyTorch, scikit-learn, pandas, matplotlib; środowisko Google Colab.

| Rola | Model | Uwagi |
|---|---|---|
| Model odniesienia | `Voicelab/herbert-base-cased-sentiment` | `id2label`: 0 negative, 1 neutral, 2 positive |
| Model domenowy (finanse) | `bardsai/finance-sentiment-pl-base` | `id2label`: 0 positive, 1 neutral, 2 negative |
| Zero-shot (dla chętnych) | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | `multi_label=False`, szablon `Wydźwięk tej wypowiedzi jest {}.` |

Kolejność indeksów klas różni się między modelami, dlatego przed obliczeniem metryk sprawdzono `model.config.id2label` i zastosowano jawne mapowanie do wspólnego zestawu `pozytywny / neutralny / negatywny`. Funkcja pomocnicza zgłasza `KeyError`, gdy model zwróci etykietę spoza mapowania.

**Zbiór testowy.** 36 własnych zdań: 18 ogólnych (codzienne sytuacje: restauracja, kurier, transport, elektronika) i 18 finansowych (wyniki spółek, dywidendy, kursy, komunikaty zarządu). W każdej części jest po 6 zdań z każdej klasy (wymóg minimum 5). Etykiety przypisano ręcznie **przed** uruchomieniem modeli. Oznaczono 14 zdań trudniejszych, rozłożonych równo na obie części (po 7), z czterema zjawiskami językowymi:

> 📋 **WKLEJ TUTAJ:** tabelę `crosstab` trudnych zdań (wynik komórki 5 w notatniku: zjawisko × część zbioru).

**Zasady oznaczania.** Wydźwięk oceniano z perspektywy autora wypowiedzi (część ogólna) oraz z perspektywy opisywanej spółki, czyli czy wiadomość jest dla niej korzystna, obojętna czy niekorzystna (część finansowa). Zdania neutralne to czysto informacyjne komunikaty bez wyraźnej oceny (godziny, terminy, kursy, adresy). Opinie mieszane (pochwała i krytyka w jednym zdaniu) oznaczano klasą przeważającą pod względem skutków dla autora lub spółki. Np. problem z komfortem po godzinie noszenia słuchawek lub spadek marż do najniższego poziomu od pięciu lat przeważają nad pochwałą, więc oba zdania mają etykietę negatywną.

**Najważniejsze fragmenty kodu** (pełny kod: notatnik `LAB9_Zadanie_Maja_Swiniarska.ipynb`):

```python
ref_pipe = pipeline('sentiment-analysis', model='Voicelab/herbert-base-cased-sentiment', device=dev)
dom_pipe = pipeline('sentiment-analysis', model='bardsai/finance-sentiment-pl-base', device=dev)

MAPA_REF = {'negative': 'negatywny', 'neutral': 'neutralny', 'positive': 'pozytywny',
            'LABEL_0': 'negatywny', 'LABEL_1': 'neutralny', 'LABEL_2': 'pozytywny'}
MAPA_DOM = {'negative': 'negatywny', 'neutral': 'neutralny', 'positive': 'pozytywny'}
ETYKIETY = ['pozytywny', 'neutralny', 'negatywny']   # stała kolejność klas w macierzach

def klasyfikuj(pipe, teksty, mapa):
    wyniki = pipe(list(teksty), batch_size=16, truncation=True)
    # ... mapowanie etykiet, kontrola etykiet spoza mapowania ...

# metryki (etykiety ręczne w wierszach, predykcje w kolumnach)
accuracy_score(gold, pred)
f1_score(gold, pred, labels=ETYKIETY, average='macro', zero_division=0)
confusion_matrix(gold, pred, labels=ETYKIETY)
classification_report(gold, pred, labels=ETYKIETY, zero_division=0)

# zero-shot (zadanie dla chętnych)
zs_pipe(list(df.tekst), candidate_labels=ETYKIETY,
        hypothesis_template='Wydźwięk tej wypowiedzi jest {}.', multi_label=False)
```

Pełna tabela zdań z predykcjami znajduje się w Załączniku A oraz w plikach `tabela_predykcji.csv` i `tabela_predykcji_z_zeroshot.csv`.

## 3. Wyniki

### 3.1. Cały zbiór (36 zdań)

> 📋 **WKLEJ TUTAJ:** tabelę porównania trzech modeli: accuracy i macro-F1 (wynik komórki 18, ramka `porownanie`). Dodaj kolumnę „Trafienia” (24/36, 23/36, 23/36).

**Macierze pomyłek** (wiersze: etykieta ręczna, kolumny: predykcja; kolejność: pozytywny, neutralny, negatywny):

> 📋 **WKLEJ TUTAJ:** macierz pomyłek **Voicelab** (wynik komórki 12, pierwsza macierz).

> 📋 **WKLEJ TUTAJ:** macierz pomyłek **bardsai finance** (wynik komórki 12, druga macierz).

> 📋 **WKLEJ TUTAJ:** macierz pomyłek **zero-shot mDeBERTa** (wynik komórki 18).
>
> 📋 **WKLEJ TUTAJ (opcjonalnie):** wykres z dwiema macierzami pomyłek (komórka 12, obraz).

**Metryki dla poszczególnych klas** (po 12 zdań w każdej klasie):

> 📋 **WKLEJ TUTAJ:** precision / recall / F1 dla każdej klasy, trzy modele (wyniki `classification_report` z komórek 12 i 18).

### 3.2. Osobno część ogólna i część finansowa (po 18 zdań)

> 📋 **WKLEJ TUTAJ:** tabelę osobno dla części ogólnej i domenowej (komórka 14, ramka `podsumowanie`, plik `podsumowanie_czesci.csv`; wiersze „całość” możesz pominąć).

Dla zadania dodatkowego (zero-shot): część ogólna 13 / 18, accuracy 0,722, macro-F1 0,690; część finansowa 10 / 18, accuracy 0,556, macro-F1 0,472.

### 3.3. Trafność w zależności od trudności zdania

> 📋 **WKLEJ TUTAJ:** tabelę „Błędy wg rodzaju trudności” (komórka 16, ostatni wynik). Dodaj kolumnę zero-shot, jeśli ją policzysz.

Liczba błędów wg zjawiska (z notatnika): negacja (6 zdań) — Voicelab 0, finance 3; ocena pośrednia (4) — 2 i 2; ironia (2) — 1 i 2; pochwała + krytyka (2) — 1 i 1.

### 3.4. Porównanie z baseline

Za baseline przyjęto Voicelab. Na całym zbiorze różnica wynosi jedno zdanie (24 vs 23 trafienia, 2,8 p.p. accuracy, 0,05 macro-F1) na korzyść Voicelab. Rozkład tej różnicy między częściami jest jednak przeciwny: model domenowy wygrywa o 2 zdania w finansach (+11,1 p.p. accuracy, +0,09 macro-F1) i przegrywa o 3 zdania w części ogólnej (−16,7 p.p., −0,18 macro-F1).

## 4. Analiza i interpretacja

### 4.1. Specjalizacja a domena

Wyniki wskazują na efekt specjalizacji zgodny z oczekiwaniem, choć niewielki i statystycznie niepewny. W części finansowej model domenowy trafił 12 z 18 zdań, a Voicelab 10 z 18. Poza domeną model domenowy wypadł wyraźnie słabiej (11 vs 14 trafień). Warto jednak pamiętać o wielkości próbki: w części liczącej 18 zdań jedno trafienie zmienia accuracy o około 5,6 punktu procentowego, więc różnica w finansach to zaledwie dwa zdania. Policzone pary rozbieżne w części finansowej (tylko Voicelab trafia: 4, tylko model domenowy: 6) i ogólnej (5 vs 2) są zbyt małe, żeby uznać różnicę za istotną. Wynik traktuję jako wskazówkę, a nie dowód.

### 4.2. Profile błędów obu modeli

Modele mylą się w różny sposób, co lepiej tłumaczy wyniki niż sama accuracy.

- **Voicelab** (dostrojony na recenzjach) ma tendencję do nadawania **pozytywnej** etykiety zdaniom czysto informacyjnym: w 5 z 12 zdań neutralnych przewidział klasę pozytywną (np. zdania 8, 10, 27, 28, 29). Najlepiej radzi sobie z klasą negatywną (F1 0,83) i z negacją (0 błędów w 6 zdaniach).
- **bardsai finance** ma silne przesunięcie ku klasie **neutralnej**: przewidział ją aż 23 razy na 36 zdań. Dzięki temu rozpoznał wszystkie 12 zdań neutralnych (recall 1,00, ale precision tylko 0,52), a jednocześnie przepuścił jako neutralne 6 z 12 zdań negatywnych (recall negatywnej 0,33). Jego przewaga w finansach wynika głównie z klasy neutralnej (6/6 poprawnych wobec 3/6 u Voicelab), a nie z lepszego wykrywania negatywów (2/6 wobec 5/6).
- **Zero-shot** rzadko wybiera klasę neutralną (4 razy na 36, recall 0,17), a klasy neutralne przypisuje najczęściej do negatywnej (6 z 12). Hipoteza „Wydźwięk tej wypowiedzi jest neutralny.” rzadko jest uznawana za wynikającą z tekstu. Dobrze wykrywa za to klasy pozytywną i negatywną (recall 0,83 i 0,92).

### 4.3. Omówienie wybranych przypadków

> 📋 **WKLEJ TUTAJ:** tabelę 3–5 wybranych przypadków błędnych lub rozbieżnych (numer zdania, tekst, etykieta ręczna, Voicelab, finance, zero-shot). Wybierz je z listy w komórce 16. Poniższe omówienia dotyczą zdań 19, 32, 34, 14 i 10, więc jeśli wybierzesz inne, zmień je.

1. **Zdanie 19 (sukces modelu domenowego).** Stwierdzenie o wzroście sprzedaży o 30% jest jednoznacznie korzystne dla spółki. Voicelab uznał je za negatywne, a model finansowy za pozytywne. To ilustracja przewagi specjalizacji, ale to zdanie, jak i zdanie 21 (dywidenda), dotyczy typowego języka wiadomości giełdowych, którego model recenzyjny mógł nie widzieć w danych uczących. Jest to hipoteza, bez sprawdzenia danych treningowych nie potwierdzę przyczyny.
2. **Zdanie 32 (błąd modelu domenowego w swojej domenie).** Model finansowy uznał spadek kursu o 12% za pozytywny, a Voicelab trafił. Możliwe wyjaśnienie: czasownik „potaniały” poza kontekstem giełdowym oznacza korzyść dla kupującego, a model nie powiązał go z perspektywą spółki. To pokazuje, że specjalizacja nie eliminuje błędów w prostych zdaniach, a model finansowy pomylił też zdanie 33 (zawieszenie dywidendy → neutralny).
3. **Zdanie 34 (ironia, błąd obu modeli).** Oba klasyfikatory uległy powierzchownemu sygnałowi „Świetnie” i zignorowały opis strat i obniżonych prognoz. Zero-shot trafił, co pokazuje, że przy ironii sam wybór modelu domenowego nie pomaga. Dla porównania w części ogólnej analogiczne zdanie 13 („Świetnie, znowu odwołali mój pociąg”) rozpoznał Voicelab (negatywny), a model finansowy zwrócił neutralny. Ironia nie jest więc rozwiązywana systematycznie przez żaden z modeli.
4. **Zdanie 14 (opinia mieszana).** Oba modele zwróciły klasę neutralną, jakby uśredniły pochwałę i krytykę. Zgodnie z przyjętą instrukcją przeważa ocena negatywna (ból uszy po godzinie), więc błąd wynika w dużej mierze z jednoznacznej, lecz arbitralnej decyzji o wyborze jednej etykiety. Ten sam typ zdania w finansach (nr 35, wzrost zysku o 2% przy spadku marż) oba modele rozpoznały poprawnie, więc jedna obserwacja nie pozwala uogólniać.
5. **Zdanie 10 (zdanie informacyjne uznane za pozytywne).** Voicelab nadał etykietę pozytywną godzinom otwarcia biblioteki, co wpisuje się w jego tendencję do pozytywnej klasy dla faktów (zdania 8, 10, 27, 28, 29). Zdania neutralne poprawnie rozpoznał model finansowy. Zero-shot również pomylił się tu w tę samą stronę.

**Trudne zdania rozpoznane poprawnie przez oba modele:** 12 (negacja, neutralne), 16 (negacja, negatywne), 23 (ocena pośrednia, pozytywne), 30 (negacja, neutralne), 35 (pochwała + krytyka, negatywne). Wszystkie to zdania zawierające dodatkowo wyraźne słownictwo oceniające lub jednoznaczny kontekst („okropna”, „nie polecam”, „mniejsza, niż obawiali się analitycy”), co ułatwia zadanie niezależnie od zjawiska.

### 4.4. Zero-shot z NLI (zadanie dla chętnych)

Zero-shot osiągnął macro-F1 = 0,583 i accuracy 0,639 na całym zbiorze, czyli najniższe macro-F1 ze wszystkich trzech podejść (Voicelab 0,667, finance 0,617), mimo że nie był dostrajany do tego zadania. Dwa przykłady rozbieżności:

- **Zdanie 13** „Świetnie, znowu odwołali mój pociąg.” (ręczna: negatywny): zero-shot — pozytywny, Voicelab — negatywny, finance — neutralny. Zero-shot uległ słowu „Świetnie”.
- **Zdanie 9** „Jutro w Warszawie zapowiadane jest zachmurzenie.” (ręczna: neutralny): zero-shot — negatywny, oba klasyfikatory — neutralny. Zachmurzenie zostało odczytane jako wynikające negatywne, co jest typowym problemem z klasą neutralną w podejściu NLI.

### 4.5. Ograniczenia

- Mała próbka (36 zdań, po 18 w każdej części, 6 zdań na klasę) i jeden adnotator, bez miary zgodności międzyanotatorskiej.
- Zdania własne, pisane na potrzeby zadania, mogą być bardziej prototypowe lub jednoznaczne niż dane rzeczywiste. Część „domenowa” obejmuje wyłącznie finanse i nie reprezentuje mediów społecznościowych.
- Etykiety opinii mieszanych i zdań finansowych zależą od przyjętej perspektywy (autor vs spółka), a przy kilku zdaniach alternatywna interpretacja jest możliwa.
- Wyniki pochodzą z jednego uruchomienia, bez przedziałów ufności. Przyczyny błędów podane w 4.3 są hipotezami wnioskowanymi z treści zdań, a nie wynikiem analizy danych treningowych modeli.
- Oceniono tylko jeden model domenowy (finansowy). Model `bardsai/twitter-sentiment-pl-base` nie był uruchamiany.

## 5. Wnioski

1. Specjalizacja pomogła w wybranej domenie: model finansowy trafił 12/18 zdań finansowych wobec 10/18 u modelu odniesienia (accuracy 0,667 vs 0,556, macro-F1 0,639 vs 0,549), ale poza domeną wypadł gorzej (11/18 vs 14/18, accuracy 0,611 vs 0,778). Różnice to 2 i 3 zdania, więc wniosek jest wstępny i wymaga większej próby.
2. Na całym zbiorze lepszy był model odniesienia (accuracy 0,667 vs 0,639, macro-F1 0,667 vs 0,617), przy różnicy tylko jednego zdania (2,8 p.p.). Jest bardziej zrównoważony między klasami.
3. Modele mają odmienne typowe błędy: Voicelab nadaje etykietę pozytywną zdaniom informacyjnym (5 z 12 neutralnych), a model finansowy zbyt często wybiera klasę neutralną (23 z 36 predykcji) i przeoczył połowę zdań negatywnych (recall 0,33). Jego przewaga w finansach opiera się głównie na lepszym rozpoznawaniu zdań neutralnych.
4. Trudne zjawiska językowe nie są rozwiązane przez specjalizację. Ironię (zdanie 34) i opinie mieszane (zdanie 14) oba klasyfikatory często mylą. Model finansowy wypadł dużo słabiej na zdaniach trudniejszych (6/14) niż Voicelab (10/14), choć lepiej na prostych (17/22 vs 14/22).
5. Zero-shot z NLI, bez dostrajania, osiągnął porównywalną accuracy (0,639), ale najniższe macro-F1 (0,583), głównie z powodu bardzo słabego rozpoznawania klasy neutralnej (recall 0,17).

**Kierunki poprawy:** zwiększenie zbioru (np. kilkadziesiąt zdań na klasę w każdej części) i drugi adnotator z policzeniem Cohena κ; przedziały ufności (bootstrap) lub test McNemara dla par modeli; uruchomienie także modelu `bardsai/twitter-sentiment-pl-base` na części ogólnej i w domenie mediów społecznościowych; analiza progów pewności (`score`) zamiast samej etykiety; ewentualne dostrojenie modelu na własnych przykładach trudnych zjawisk; sprawdzenie innych szablonów hipotezy dla zero-shot, zwłaszcza dla klasy neutralnej.

---

## Załącznik A. Pełna tabela zdań i predykcji

> 📋 **WKLEJ TUTAJ:** pełną tabelę 36 zdań z predykcjami (plik `tabela_predykcji_z_zeroshot.csv` albo komórka 10 + kolumna `pred_zeroshot` z komórki 19). Kolumny: nr, część, zdanie, etykieta ręczna, Voicelab, finance, zero-shot, trudność.

---

## Kryteria oceny (rubryka)

| Element | Waga |
|---|---|
| Poprawność implementacji | 40% |
| Wyniki i ich interpretacja | 30% |
| Czytelność kodu (PEP8, komentarze) | 20% |
| Wnioski | 10% |

Próg zaliczenia sprawozdań (O1): 90%. Oddanie: do tygodnia po zajęciach.

---

Prowadzący: dr Tomasz Cieplak / mgr inż. Patryk Marek, Rok akademicki: 2026/27
