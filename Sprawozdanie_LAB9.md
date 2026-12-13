# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 9 – Klasyfikacja tekstu i analiza sentymentu
**Autor / grupa:** …
**Data:** …

## 1. Cel ćwiczenia

Celem ćwiczenia było sprawdzenie, czy model sentymentu wyspecjalizowany w jednej domenie lepiej rozpoznaje wydźwięk tekstów z tej domeny i jak radzi sobie poza nią. Jako domenę wybrano **wiadomości finansowe**. Model domenowy `bardsai/finance-sentiment-pl-base` porównano z polskim modelem odniesienia `Voicelab/herbert-base-cased-sentiment` na tym samym, ręcznie oznaczonym zbiorze 36 zdań (część ogólna i część finansowa). Dodatkowo (zadanie dla chętnych) uruchomiono klasyfikację zero-shot opartą na NLI.

## 2. Metoda i implementacja

**Narzędzia i modele**

| Rola | Model | Zastosowanie |
|---|---|---|
| Model odniesienia | `Voicelab/herbert-base-cased-sentiment` | polski klasyfikator sentymentu dostrojony na recenzjach |
| Model domenowy | `bardsai/finance-sentiment-pl-base` | polskie wiadomości finansowe |
| Zero-shot (dla chętnych) | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | NLI, wielojęzyczny (w tym polskie pary zdań) |

Środowisko: Google Colab (GPU T4), Hugging Face Transformers (`pipeline`), scikit-learn (metryki), pandas, matplotlib.

**Zbiór testowy.** Przygotowano 36 własnych zdań po polsku: 18 w części ogólnej (codzienne sytuacje: usługi, sprzęt, transport, aplikacje) i 18 w części domenowej (krótkie komunikaty finansowe o spółkach). Każda część zawiera po 6 zdań z każdej klasy (`pozytywny`, `neutralny`, `negatywny`), czyli więcej niż wymagane minimum 5. Etykiety ręczne przypisano przed uruchomieniem modeli.

Wśród zdań jest 14 trudniejszych, po 7 w każdej części:

| Zjawisko | Część ogólna | Część domenowa | Razem |
|---|---|---|---|
| negacja | 3 | 3 | 6 |
| ocena pośrednia | 2 | 2 | 4 |
| ironia | 1 | 1 | 2 |
| pochwała + krytyka | 1 | 1 | 2 |

**Instrukcja oznaczania.** Wydźwięk w części ogólnej oceniano z perspektywy autora wypowiedzi (klienta/użytkownika), a w części finansowej z perspektywy opisywanej spółki i jej akcjonariuszy: czy informacja jest dla niej korzystna, obojętna czy niekorzystna. Zdanie podające sam fakt bez oceny i bez jasnych skutków dla spółki oznaczano jako neutralne. W opiniach mieszanych o etykiecie decyduje ocena, która przeważa w skutkach dla autora lub spółki, zwykle ta podana po „ale”. Dlatego „Słuchawki grają świetnie, ale po godzinie bolą mnie uszy” oraz „Zysk wzrósł o 2%, ale marże spadły do najniższego poziomu od pięciu lat” mają etykietę negatywną.

**Implementacja.** Oba modele uruchomiono przez `pipeline("sentiment-analysis")` (batch 16, `truncation=True`). Najpierw sprawdzono `model.config.id2label`, ponieważ modele mają różną kolejność klas:

- Voicelab: `{0: 'negative', 1: 'neutral', 2: 'positive'}`
- bardsai finance: `{0: 'positive', 1: 'neutral', 2: 'negative'}`

Etykiety mapowano jawnie po nazwie, a nie po indeksie, na wspólny zestaw `pozytywny / neutralny / negatywny`. Etykieta spoza mapowania przerywa działanie z błędem, więc nie trafi niezauważona do metryk:

```python
MAPA_DOM = {'negative': 'negatywny', 'neutral': 'neutralny', 'positive': 'pozytywny'}
ETYKIETY = ['pozytywny', 'neutralny', 'negatywny']

def klasyfikuj(pipe, teksty, mapa):
    wyniki = pipe(list(teksty), batch_size=16, truncation=True)
    etykiety, score = [], []
    for w in wyniki:
        if w['label'] not in mapa:
            raise KeyError(f"Etykieta spoza mapowania: {w['label']!r} — sprawdź id2label")
        etykiety.append(mapa[w['label']])
        score.append(w['score'])
    return etykiety, score
```

Metryki policzono funkcjami `accuracy_score`, `f1_score(average="macro")`, `confusion_matrix` i `classification_report` (z `zero_division=0`). W obu macierzach zachowano tę samą kolejność klas: etykiety ręczne są w wierszach, a predykcje w kolumnach. Zero-shot uruchomiono z trzema etykietami sentymentu, szablonem `Wydźwięk tej wypowiedzi jest {}.` i `multi_label=False`.

Tabela ze zdaniami, etykietami ręcznymi, predykcjami i rodzajem trudności jest zapisana w notatniku oraz w plikach `tabela_predykcji.csv` i `tabela_predykcji_z_zeroshot.csv`. Notatnik: `LAB9_Zadanie.ipynb` (link do repozytorium: …).

## 3. Wyniki

### 3.1. Cały zbiór (36 zdań)

| Model | Trafienia | Accuracy | Macro-F1 |
|---|---|---|---|
| Voicelab (odniesienia) | 24 / 36 | 0,667 | 0,667 |
| bardsai finance (domenowy) | 23 / 36 | 0,639 | 0,617 |
| zero-shot mDeBERTa (NLI) | 23 / 36 | 0,639 | 0,583 |

**Metryki dla poszczególnych klas** (12 zdań w każdej klasie):

| Klasa | Voicelab P | Voicelab R | Voicelab F1 | finance P | finance R | finance F1 |
|---|---|---|---|---|---|---|
| pozytywny | 0,54 | 0,58 | 0,56 | 0,78 | 0,58 | 0,67 |
| neutralny | 0,64 | 0,58 | 0,61 | 0,52 | **1,00** | 0,69 |
| negatywny | 0,83 | 0,83 | **0,83** | 1,00 | **0,33** | 0,50 |

**Macierze pomyłek** (wiersze to etykieta ręczna, kolumny to predykcja):

Voicelab (odniesienia):

| ręczna \ pred | pozytywny | neutralny | negatywny |
|---|---|---|---|
| **pozytywny** | 7 | 3 | 2 |
| **neutralny** | 5 | 7 | 0 |
| **negatywny** | 1 | 1 | 10 |

bardsai finance (domenowy):

| ręczna \ pred | pozytywny | neutralny | negatywny |
|---|---|---|---|
| **pozytywny** | 7 | 5 | 0 |
| **neutralny** | 0 | 12 | 0 |
| **negatywny** | 2 | 6 | 4 |

![Macierze pomyłek obu modeli](macierze_pomylek.png)

### 3.2. Wyniki osobno dla części zbioru

| Część zbioru | Model | Trafienia / zdań | Accuracy | Macro-F1 |
|---|---|---|---|---|
| ogólna | Voicelab (odniesienia) | 14 / 18 | **0,778** | **0,782** |
| ogólna | bardsai finance (domenowy) | 11 / 18 | 0,611 | 0,599 |
| domenowa (finanse) | Voicelab (odniesienia) | 10 / 18 | 0,556 | 0,549 |
| domenowa (finanse) | bardsai finance (domenowy) | 12 / 18 | **0,667** | **0,639** |

W każdej części jest 18 zdań, więc jedno trafienie zmienia accuracy o około 5,6 punktu procentowego.

### 3.3. Błędy według rodzaju trudności

| Rodzaj zdania | Liczba zdań | Błędy Voicelab | Błędy finance |
|---|---|---|---|
| zdanie proste | 22 | 8 | 5 |
| negacja | 6 | 0 | 3 |
| ocena pośrednia | 4 | 2 | 2 |
| ironia | 2 | 1 | 2 |
| pochwała + krytyka | 2 | 1 | 1 |

### 3.4. Zero-shot (dla chętnych)

Macierz pomyłek dla mDeBERTa (NLI):

| ręczna \ pred | pozytywny | neutralny | negatywny |
|---|---|---|---|
| **pozytywny** | 10 | 2 | 0 |
| **neutralny** | 4 | 2 | 6 |
| **negatywny** | 1 | 0 | 11 |

Macro-F1 zero-shot wynosi 0,583, czyli mniej niż w obu klasyfikatorach sentymentu (0,667 i 0,617). Accuracy jest równe modelowi domenowemu (0,639). Model dobrze rozpoznaje skrajne klasy (recall: pozytywna 0,83, negatywna 0,92), ale prawie nie przewiduje klasy neutralnej (recall 0,17). Zero-shot różni się od co najmniej jednego klasyfikatora w 27 z 36 zdań. Dwa przykłady:

| # | Zdanie | Ręczna | Voicelab | finance | Zero-shot |
|---|---|---|---|---|---|
| 34 | Świetnie, kolejny kwartał ze stratą i kolejne obniżone prognozy. | negatywny | pozytywny | pozytywny | **negatywny** |
| 13 | Świetnie, znowu odwołali mój pociąg. | negatywny | negatywny | neutralny | pozytywny |

Przy tych dwóch ironicznych zdaniach zero-shot zachowuje się niespójnie. W zdaniu finansowym poprawnie odczytał ironię, choć oba klasyfikatory się pomyliły. W zdaniu ogólnym dał się zwieść słowu „Świetnie”. Kolejne rozbieżności dotyczą neutralnych faktów, które zero-shot często uznaje za negatywne (np. #11 „Spotkanie zespołu zostało przeniesione na środę”, #25 „Walne zgromadzenie akcjonariuszy odbędzie się 15 stycznia”). Hipoteza „Wydźwięk tej wypowiedzi jest neutralny.” najwyraźniej słabo wynika z tekstów, które nie mówią nic o wydźwięku.

## 4. Analiza i interpretacja

**Charakter błędów obu modeli.** Modele mylą się w przeciwnych kierunkach:

- **Voicelab** ma skłonność do nadawania ocen: 5 z 12 neutralnych zdań uznał za pozytywne. Najwięcej tych pomyłek dotyczy rzeczowych komunikatów finansowych (#27, #28, #29). Klasę negatywną rozpoznaje najlepiej (F1 = 0,83).
- **bardsai finance** ma skłonność do klasy neutralnej. Rozpoznał wszystkie 12 neutralnych zdań (recall 1,00), ale 11 z jego 13 błędów to błędna predykcja „neutralny”. Poza swoją domeną wszystkie 7 jego błędów to właśnie „neutralny”, także przy wyraźnie negatywnych opiniach klientów. Stąd niski recall klasy negatywnej (0,33) przy precyzji 1,00.

**Omówienie wybranych przypadków:**

| # | Zdanie | Ręczna | Voicelab | finance | Możliwa przyczyna |
|---|---|---|---|---|---|
| 19 | Sprzedaż wzrosła o 30% w tym kwartale. | pozytywny | **negatywny** | pozytywny | Perspektywa: Voicelab uczono na recenzjach, gdzie „wzrost” liczony w procentach to zwykle wzrost cen, niekorzystny dla klienta. Model finansowy ocenia skutek dla spółki. Podobny błąd Voicelab popełnia w #21 („dywidenda … wyższa niż rok temu” → negatywny). |
| 28 | Średni kurs euro ustalony przez NBP wyniósł dziś 4,30 zł. | neutralny | **pozytywny** | neutralny | Voicelab nie zna stylu suchych komunikatów finansowych i nadaje im ocenę. Model domenowy uczony na wiadomościach finansowych, w których przeważają informacje bez wydźwięku, poprawnie rozpoznaje fakt. |
| 34 | Świetnie, kolejny kwartał ze stratą i kolejne obniżone prognozy. | negatywny | **pozytywny** | **pozytywny** | Ironia: oba modele opierają się na silnie pozytywnym słowie „Świetnie” na początku zdania i nie zestawiają go z treścią o stracie. Specjalizacja nie pomogła, a ironia praktycznie nie występuje w wiadomościach finansowych. |
| 14 | Słuchawki grają świetnie, ale po godzinie bolą mnie uszy. | negatywny | **neutralny** | **neutralny** | Pochwała z krytyką: oba modele „uśredniają” dwie przeciwne oceny do klasy neutralnej. Etykieta ręczna wynika z przyjętej reguły (przeważa ocena po „ale”), której modele nie znają. |
| 32 | Akcje firmy potaniały o 12% po publikacji wyników. | negatywny | negatywny | **pozytywny** | Błąd modelu domenowego we własnej domenie. Słowo „potaniały” pochodzi raczej z języka konsumenckiego (tanieje, czyli korzystnie dla kupującego), a w wiadomościach giełdowych częściej pisze się „spadły”. Model mógł połączyć je z korzyścią. |
| 18 | Aplikacja ciągle się zawiesza i nie da się z niej korzystać. | negatywny | negatywny | **neutralny** | Wyjście poza domenę: model finansowy nie zna słownictwa opinii o produktach i nawet jednoznaczną skargę uznaje za neutralną. To samo dotyczy #13 i #15. |

**Trudne zdania trafione przez oba modele:** #16 „Nie polecam tego serwisu…” (negacja), #23 „Strata netto spółki była mniejsza, niż obawiali się analitycy” (ocena pośrednia, poprawnie pozytywna mimo słowa „strata”), #35 „Zysk wzrósł o 2%, ale marże spadły…” (pochwała + krytyka) oraz #12 i #30 (neutralne zdania z negacją). Negacja nie sprawia Voicelabowi trudności (0 błędów na 6 zdań). Model finansowy pomylił się w 3 z 6 zdań z negacją (#5, #24, #36) i we wszystkich trzech przypadkach przewidział klasę neutralną.

**Czy specjalizacja pomogła?** W części finansowej model domenowy wypadł lepiej: 12/18 wobec 10/18 trafień (+11,1 p.p. accuracy, macro-F1 0,639 wobec 0,549). Zysk wynika głównie z poprawnego rozpoznawania neutralnych komunikatów (#27–#29) i z oceny z perspektywy spółki (#19, #21, #22). W części ogólnej sytuacja jest odwrotna: Voicelab ma 14/18 trafień wobec 11/18 (−16,7 p.p. dla modelu domenowego). Na całym zbiorze Voicelab jest minimalnie lepszy (24 wobec 23 trafień).

**Wielkość próbki.** Różnice są małe w liczbach bezwzględnych: 2 zdania w części domenowej i 3 w części ogólnej. W części finansowej Voicelab trafił 4 zdania, w których pomylił się model domenowy, a model domenowy trafił 6 zdań, w których pomylił się Voicelab. Dokładny test McNemara daje p ≈ 0,75, w części ogólnej (5 wobec 2) p ≈ 0,45, a na całym zbiorze p ≈ 1,0. Na 18 zdaniach na część nie można więc stwierdzić statystycznie istotnej przewagi żadnego modelu. Wyniki należy traktować jako wskazanie kierunku, a nie dowód.

**Ograniczenia:**

- mały zbiór (36 zdań), więc pojedyncze zdanie znacząco zmienia metryki;
- etykiety nadała jedna osoba, bez pomiaru zgodności oznaczających; przy opiniach mieszanych etykieta zależy od przyjętej reguły;
- zdania są krótkie i pisane specjalnie do testu, więc mogą odbiegać stylem od prawdziwych wiadomości finansowych;
- nie analizowano progów pewności (`score`), tylko etykietę z najwyższym wynikiem.

## 5. Wnioski

1. Specjalizacja domenowa pomogła w części finansowej: model `bardsai/finance-sentiment-pl-base` trafił o 2 zdania więcej niż Voicelab (accuracy 0,667 wobec 0,556). Najbardziej pomogła w odróżnianiu neutralnych komunikatów od ocen i w ocenianiu informacji z perspektywy spółki.
2. Poza domeną model finansowy traci skuteczność (accuracy 0,611 wobec 0,778 dla Voicelab), bo większość nieznanych mu opinii, także wyraźnie negatywnych, klasyfikuje jako neutralne. Na całym zbiorze lepszy jest ogólny model Voicelab (macro-F1 0,667 wobec 0,617).
3. Żaden model nie radzi sobie dobrze z ironią i opiniami mieszanymi. Lepiej pod tym względem wypadł nawet zero-shot NLI w ironicznym zdaniu finansowym, choć jako całość jest najsłabszy (macro-F1 0,583) i prawie nie rozpoznaje klasy neutralnej.
4. Ze względu na małą próbkę (18 zdań na część, p ≈ 0,75 w teście McNemara dla części domenowej) wnioski są orientacyjne.

**Kierunki poprawy:** powiększenie zbioru do co najmniej kilkudziesięciu zdań na klasę w każdej części, oznaczanie przez dwie osoby z pomiarem zgodności (np. kappa Cohena), dostrojenie modelu na małym zbiorze zdań z ironią i opiniami mieszanymi, a dla zero-shot sprawdzenie innych szablonów hipotezy (np. „Ta wypowiedź nie wyraża żadnej oceny.” dla klasy neutralnej).
