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

| Zjawisko | Część ogólna | Część finansowa | Razem |
|---|---|---|---|
| negacja | 3 | 3 | 6 |
| ocena pośrednia | 2 | 2 | 4 |
| ironia | 1 | 1 | 2 |
| pochwała + krytyka | 1 | 1 | 2 |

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

| Model | Trafienia | Accuracy | Macro-F1 |
|---|---|---|---|
| Voicelab (odniesienie) | 24 / 36 | 0,667 | 0,667 |
| bardsai finance (domenowy) | 23 / 36 | 0,639 | 0,617 |
| zero-shot mDeBERTa (NLI), dla chętnych | 23 / 36 | 0,639 | 0,583 |

**Macierze pomyłek** (wiersze: etykieta ręczna, kolumny: predykcja; kolejność: pozytywny, neutralny, negatywny):

| Voicelab | pred. poz. | pred. neutr. | pred. neg. |
|---|---|---|---|
| **ręczna poz.** | 7 | 3 | 2 |
| **ręczna neutr.** | 5 | 7 | 0 |
| **ręczna neg.** | 1 | 1 | 10 |

| bardsai finance | pred. poz. | pred. neutr. | pred. neg. |
|---|---|---|---|
| **ręczna poz.** | 7 | 5 | 0 |
| **ręczna neutr.** | 0 | 12 | 0 |
| **ręczna neg.** | 2 | 6 | 4 |

| Zero-shot mDeBERTa | pred. poz. | pred. neutr. | pred. neg. |
|---|---|---|---|
| **ręczna poz.** | 10 | 2 | 0 |
| **ręczna neutr.** | 4 | 2 | 6 |
| **ręczna neg.** | 1 | 0 | 11 |

**Metryki dla poszczególnych klas** (po 12 zdań w każdej klasie):

| Model | Klasa | Precision | Recall | F1 |
|---|---|---|---|---|
| Voicelab | pozytywny | 0,54 | 0,58 | 0,56 |
| Voicelab | neutralny | 0,64 | 0,58 | 0,61 |
| Voicelab | negatywny | 0,83 | 0,83 | 0,83 |
| bardsai finance | pozytywny | 0,78 | 0,58 | 0,67 |
| bardsai finance | neutralny | 0,52 | 1,00 | 0,69 |
| bardsai finance | negatywny | 1,00 | 0,33 | 0,50 |
| zero-shot | pozytywny | 0,67 | 0,83 | 0,74 |
| zero-shot | neutralny | 0,50 | 0,17 | 0,25 |
| zero-shot | negatywny | 0,65 | 0,92 | 0,76 |

### 3.2. Osobno część ogólna i część finansowa (po 18 zdań)

| Część zbioru | Model | Trafienia / zdań | Accuracy | Macro-F1 |
|---|---|---|---|---|
| ogólna | Voicelab (odniesienie) | 14 / 18 | 0,778 | 0,782 |
| ogólna | bardsai finance (domenowy) | 11 / 18 | 0,611 | 0,599 |
| domenowa (finanse) | Voicelab (odniesienie) | 10 / 18 | 0,556 | 0,549 |
| domenowa (finanse) | bardsai finance (domenowy) | 12 / 18 | 0,667 | 0,639 |

Dla zadania dodatkowego (zero-shot): część ogólna 13 / 18, accuracy 0,722, macro-F1 0,690; część finansowa 10 / 18, accuracy 0,556, macro-F1 0,472.

### 3.3. Trafność w zależności od trudności zdania

| Typ zdań | Liczba | Voicelab | bardsai finance | zero-shot |
|---|---|---|---|---|
| zdania proste | 22 | 14 (63,6%) | 17 (77,3%) | 13 (59,1%) |
| zdania trudniejsze | 14 | 10 (71,4%) | 6 (42,9%) | 10 (71,4%) |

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

| Nr | Zdanie | Etykieta ręczna | Voicelab | Finance | Zero-shot |
|---|---|---|---|---|---|
| 19 | Sprzedaż wzrosła o 30% w tym kwartale. | pozytywny | negatywny ✗ | pozytywny ✓ | pozytywny |
| 32 | Akcje firmy potaniały o 12% po publikacji wyników. | negatywny | negatywny ✓ | pozytywny ✗ | negatywny |
| 34 | Świetnie, kolejny kwartał ze stratą i kolejne obniżone prognozy. | negatywny | pozytywny ✗ | pozytywny ✗ | negatywny |
| 14 | Słuchawki grają świetnie, ale po godzinie bolą mnie uszy. | negatywny | neutralny ✗ | neutralny ✗ | negatywny |
| 10 | Biblioteka jest czynna od poniedziałku do piątku. | neutralny | pozytywny ✗ | neutralny ✓ | pozytywny |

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

Znak ✓ oznacza zgodność z etykietą ręczną, ✗ (pogrubione) — błąd.

| Nr | Część | Zdanie | Etykieta ręczna | Voicelab | bardsai finance | Zero-shot | Trudność |
|---|---|---|---|---|---|---|---|
| 1 | ogólna | Obsługa w tej restauracji była miła, a obiad bardzo smaczny. | pozytywny | pozytywny ✓ | pozytywny ✓ | pozytywny ✓ |  |
| 2 | ogólna | Nowa wersja aplikacji działa szybko i płynnie. | pozytywny | pozytywny ✓ | **neutralny** ✗ | pozytywny ✓ |  |
| 3 | ogólna | Wróciłem z urlopu i czuję się świetnie wypoczęty. | pozytywny | pozytywny ✓ | pozytywny ✓ | pozytywny ✓ |  |
| 4 | ogólna | Dziękuję za szybką pomoc, wszystko działa bez zarzutu. | pozytywny | pozytywny ✓ | pozytywny ✓ | pozytywny ✓ |  |
| 5 | ogólna | Nie jest źle, ten film naprawdę mnie zaskoczył. | pozytywny | pozytywny ✓ | **neutralny** ✗ | pozytywny ✓ | negacja |
| 6 | ogólna | Kurier dowiózł paczkę dzień przed terminem. | pozytywny | **neutralny** ✗ | **neutralny** ✗ | pozytywny ✓ | ocena posrednia |
| 7 | ogólna | Pociąg do Krakowa odjeżdża o 14:35 z peronu drugiego. | neutralny | neutralny ✓ | neutralny ✓ | neutralny ✓ |  |
| 8 | ogólna | W zestawie jest przewód zasilający i instrukcja. | neutralny | **pozytywny** ✗ | neutralny ✓ | **pozytywny** ✗ |  |
| 9 | ogólna | Jutro w Warszawie zapowiadane jest zachmurzenie. | neutralny | neutralny ✓ | neutralny ✓ | **negatywny** ✗ |  |
| 10 | ogólna | Biblioteka jest czynna od poniedziałku do piątku. | neutralny | **pozytywny** ✗ | neutralny ✓ | **pozytywny** ✗ |  |
| 11 | ogólna | Spotkanie zespołu zostało przeniesione na środę. | neutralny | neutralny ✓ | neutralny ✓ | **negatywny** ✗ |  |
| 12 | ogólna | Nie mam jeszcze zdania, muszę dłużej wypróbować ten telefon. | neutralny | neutralny ✓ | neutralny ✓ | neutralny ✓ | negacja |
| 13 | ogólna | Świetnie, znowu odwołali mój pociąg. | negatywny | negatywny ✓ | **neutralny** ✗ | **pozytywny** ✗ | ironia |
| 14 | ogólna | Słuchawki grają świetnie, ale po godzinie bolą mnie uszy. | negatywny | **neutralny** ✗ | **neutralny** ✗ | negatywny ✓ | pochwala+krytyka |
| 15 | ogólna | Bateria trzyma tylko cztery godziny. | negatywny | negatywny ✓ | **neutralny** ✗ | negatywny ✓ | ocena posrednia |
| 16 | ogólna | Nie polecam tego serwisu, obsługa była okropna. | negatywny | negatywny ✓ | negatywny ✓ | negatywny ✓ | negacja |
| 17 | ogólna | Paczka dotarła dwa tygodnie po terminie i była uszkodzona. | negatywny | negatywny ✓ | negatywny ✓ | negatywny ✓ |  |
| 18 | ogólna | Aplikacja ciągle się zawiesza i nie da się z niej korzystać. | negatywny | negatywny ✓ | **neutralny** ✗ | negatywny ✓ |  |
| 19 | domenowa | Sprzedaż wzrosła o 30% w tym kwartale. | pozytywny | **negatywny** ✗ | pozytywny ✓ | pozytywny ✓ |  |
| 20 | domenowa | Zarząd podniósł prognozę zysku netto na 2027 rok. | pozytywny | **neutralny** ✗ | **neutralny** ✗ | pozytywny ✓ |  |
| 21 | domenowa | Dywidenda wyniesie 5 zł na akcję i będzie wyższa niż rok temu. | pozytywny | **negatywny** ✗ | pozytywny ✓ | pozytywny ✓ |  |
| 22 | domenowa | Koszty obsługi długu spadły mimo wzrostu stóp. | pozytywny | **neutralny** ✗ | pozytywny ✓ | pozytywny ✓ | ocena posrednia |
| 23 | domenowa | Strata netto spółki była mniejsza, niż obawiali się analitycy. | pozytywny | pozytywny ✓ | pozytywny ✓ | **neutralny** ✗ | ocena posrednia |
| 24 | domenowa | Spółka nie ma już żadnego zadłużenia wobec banków. | pozytywny | pozytywny ✓ | **neutralny** ✗ | **neutralny** ✗ | negacja |
| 25 | domenowa | Walne zgromadzenie akcjonariuszy odbędzie się 15 stycznia. | neutralny | neutralny ✓ | neutralny ✓ | **negatywny** ✗ |  |
| 26 | domenowa | Spółka opublikuje raport kwartalny w przyszłym tygodniu. | neutralny | neutralny ✓ | neutralny ✓ | **negatywny** ✗ |  |
| 27 | domenowa | Siedziba banku mieści się w Warszawie przy ulicy Świętokrzyskiej. | neutralny | **pozytywny** ✗ | neutralny ✓ | **negatywny** ✗ |  |
| 28 | domenowa | Średni kurs euro ustalony przez NBP wyniósł dziś 4,30 zł. | neutralny | **pozytywny** ✗ | neutralny ✓ | **pozytywny** ✗ |  |
| 29 | domenowa | Przychody spółki w tym kwartale były zbliżone do ubiegłorocznych. | neutralny | **pozytywny** ✗ | neutralny ✓ | **pozytywny** ✗ |  |
| 30 | domenowa | Zarząd nie podał jeszcze terminu publikacji wyników. | neutralny | neutralny ✓ | neutralny ✓ | **negatywny** ✗ | negacja |
| 31 | domenowa | Spółka odnotowała stratę netto w wysokości 80 mln zł. | negatywny | negatywny ✓ | negatywny ✓ | negatywny ✓ |  |
| 32 | domenowa | Akcje firmy potaniały o 12% po publikacji wyników. | negatywny | negatywny ✓ | **pozytywny** ✗ | negatywny ✓ |  |
| 33 | domenowa | Prezes zrezygnował, a spółka zawiesiła wypłatę dywidendy. | negatywny | negatywny ✓ | **neutralny** ✗ | negatywny ✓ |  |
| 34 | domenowa | Świetnie, kolejny kwartał ze stratą i kolejne obniżone prognozy. | negatywny | **pozytywny** ✗ | **pozytywny** ✗ | negatywny ✓ | ironia |
| 35 | domenowa | Zysk wzrósł o 2%, ale marże spadły do najniższego poziomu od pięciu lat. | negatywny | negatywny ✓ | negatywny ✓ | negatywny ✓ | pochwala+krytyka |
| 36 | domenowa | Wierzyciele nie zgodzili się na restrukturyzację zadłużenia spółki. | negatywny | negatywny ✓ | **neutralny** ✗ | negatywny ✓ | negacja |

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
