# Sprawozdanie — Laboratorium 8

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** 8 — Projekt generacyjny cz. 3: generowanie i ocena tekstu

**Autor / grupa:** Maja Świniarska GL.04

**Data:** 03.12.2026

## 1. Cel ćwiczenia

- Wczytanie Char-RNN z laboratorium 7.
- Zbadanie wpływu temperatury, filtrów top-k i top-p oraz długości tekstu startowego na kontynuację.
- Porównanie z polskim modelem papuGaPT2.
- Zakres dodatkowy: blokada powtórzonych 3-gramów.

## 2. Metoda i implementacja

- **[Notatnik z kodem](LINK_DO_NOTATNIKA)** (`LAB8_Zadanie_Maja_Swiniarska.ipynb`)
- **Narzędzia:** PyTorch 2.14.1 (CUDA), Transformers, pandas, Google Colab (GPU).

### 2.1. Model i jego wczytanie

- **Checkpoint:** `char_rnn_best.pt` z lab 7. To checkpoint `best` wybrany na walidacji: krok 24 000, epoka 1.77, PPL val 4.296.
- **Wczytanie:**
  - klasa `CharRNN` jest taka sama jak w lab 7;
  - architektura odtworzona z `ck['config']`: GRU, 2 warstwy, emb 64, hidden 256, dropout 0.2;
  - wagi wczytane z `state_dict`;
  - słownik (`stoi` / `itos`) wzięty z checkpointu, V = 83 (z UNK).
- **Liczba parametrów:** 668 691.
- **Kontrola wczytania:** strata walidacyjna na rozłącznych oknach 40 znaków wynosi 1.4549, czyli PPL 4.284. Wartość w checkpoincie to 4.296, więc model i słownik zostały wczytane poprawnie.
- **SEKW = 40**, odczytane z `ck['trening']['sekw']`. Ta sama wartość była w sprawozdaniu z lab 7.

### 2.2. Teksty startowe

Wszystkie znaki trzech początków są w słowniku (0 znaków spoza słownika).

| Początek | Tekst | Długość |
|---|---|---|
| krótki-korpus | `Winicjusz spojrzał na Ligię i ` | 30 |
| krótki-inny | `Programista włączył laptop i ` | 29 |
| długi-korpus | `Po uczcie Winicjusz spojrzał na Ligię i ` | 40 (= SEKW) |

### 2.3. Ustawienia dekodowania

- Dla każdego początku generowane jest 150 nowych znaków. Model dostaje cały tekst startowy.
- Ziarna losowania: 0, 1, 2. Greedy uruchomiony raz dla każdego początku.
- Razem 66 próbek, zapisanych w `probki_charrnn.csv`.

| Wariant | T | Filtr |
|---|---|---|
| greedy | — | — |
| próbkowanie | 0.3 / 0.8 / 1.0 / 1.5 / **2.0** (własna) | brak |
| top-k | 1.0 | k = 5 |
| top-p | 1.0 | p = 0.9 |

### 2.4. Miary pomocnicze

Liczone dla każdej kontynuacji i uśredniane po ziarnach:
- **% słów z korpusu** — odsetek słów kontynuacji, które występują w zbiorze treningowym (22 539 form). Przybliża poprawność pisowni.
- **% unikalnych 3-gramów znaków** — niska wartość oznacza powtórzenia.
- **% unikalnych słów.**

Fragmenty oznaczone **[gen.]** to tekst wygenerowany przez model (sama kontynuacja, bez tekstu startowego).

## 3. Wyniki

### 3.1. Char-RNN — miary dla krótkiego początku z korpusu

Długi początek dał **identyczne** wartości, a krótki-inny bardzo zbliżone (patrz 3.3).

| Wariant | % słów z korpusu | Unikalne 3-gramy [%] | Unikalne słowa [%] |
|---|---|---|---|
| greedy | 100.0 | 37.2 | 40.0 |
| T = 0.3 | 97.6 | 72.3 | 72.3 |
| T = 0.8 | 90.2 | 90.3 | 93.0 |
| T = 1.0 | 83.6 | 92.8 | 97.3 |
| T = 1.5 | 50.5 | 96.6 | 96.8 |
| T = 2.0 | 34.0 | 98.4 | 98.7 |
| top-k = 5 (T = 1.0) | 92.1 | 86.9 | 92.2 |
| top-p = 0.9 (T = 1.0) | 92.0 | 90.8 | 98.4 |

### 3.2. Wybrane fragmenty — ustawienia dekodowania (krótki-korpus)

| Wariant | Ziarno | Kontynuacja [gen.] |
|---|---|---|
| greedy | — | „począł przed sobą jak pod nim i **począł powtarzać się w tym domu i począł powtarzać się w tym domu i** począł…” |
| T = 0.3 | 2 | „począł powtarzać i poczęła się pod nimi i poczęła przed nimi i na stary poczęły się…” |
| T = 0.8 | 0 | „podniósł się i zaprowadził się przez kolana, lecz gdyż jesteśmy wszystko ceni Kwartus rzekł:” |
| T = 1.0 | 2 | „potem z miłował **Edążnej** powszechnik począł wyrzuty na bam odbije sobie **lzucia**…” |
| T = 1.5 | 2 | „pobawię, **fosidowędą**. Ligia zbliżając, gdybym zawąż życia odbijna **sestylzę**.” |
| T = 2.0 | 1 | „**upikującychśliła** lektyki, ale galwą śmiechu. Myar porwan także, **śdyśnejnadetałó**? rozumieli agód;.” |
| top-k = 5 | 1 | „spokój; powiedział: — Panie, całą jej niepokój. W pieniędza niż powinno mi człowiek. — Wiem, co tym być wiersze…” |
| top-p = 0.9 | 1 | „upijaną pokrytą naukę z radę, wiedział Chilon. Nigdy na bramy zaś winogradem chrześcijańskich. To chwila milczenia, wiedział Tygellinus…” |

### 3.3. Krótki vs długi początek (te same ustawienia i ziarna)

- Kontynuacje krótkiego i długiego początku są **identyczne znak w znak we wszystkich 22 parach**: greedy oraz 7 wariantów × 3 ziarna. Miary również są identyczne.

| Wariant / ziarno | Krótki [gen.] | Długi [gen.] |
|---|---|---|
| greedy | „począł przed sobą jak pod nim i począł powtarzać się w tym domu…” | „począł przed sobą jak pod nim i począł powtarzać się w tym domu…” |
| top-p = 0.9 / 2 | „potem z miłości. Kocham powszechnie pochodnia za posądzam od najdroższe.” | „potem z miłości. Kocham powszechnie pochodnia za posądzam od najdroższe.” |

- Krótki-inny („Programista…”) dał kontynuację identyczną z krótkim-korpus w **9 z 22** prób:
  - top-k = 5 dla wszystkich 3 ziaren;
  - T = 0.3, ziarna 0 i 2;
  - T = 0.8, ziarna 0 i 2;
  - T = 2.0, ziarno 2, oraz top-p = 0.9, ziarno 0.
- W żadnej próbie model nie nawiązał do tematu informatycznego. Przykład dla T = 1.0, ziarno 0 [gen.]: „Petroniusza: — To lecz Akte miałbym konsularnego. Ligia był zgoła…”.

### 3.4. Porównanie z papuGaPT2

| | Char-RNN (best, lab 7) | papuGaPT2 (`flax-community/papuGaPT2`) |
|---|---|---|
| Architektura | GRU, 2 warstwy | GPT-2, transformer z uwagą przyczynową |
| Parametry | 668 691 | 124 439 808 (×186) |
| Jednostka | znak (V = 83) | token BPE |
| Długość „Winicjusz spojrzał na Ligię i ” | 30 pozycji | 8 tokenów |
| Długość „Programista włączył laptop i ” | 29 pozycji | 8 tokenów |
| Dane treningowe | Quo vadis, około 870 tys. znaków | polski korpus webowy |

**Ustawienia generowania:**
- Wspólne dla obu modeli: T = 1.0, top-p = 0.9, ziarna 0, 1, 2.
- papuGaPT2: dodatkowo `top_k = 0`, które wyłącza domyślny filtr top-k = 50 z biblioteki Transformers, oraz `max_new_tokens = 60`.
- Kontynuacje papuGaPT2 zostały przycięte do 150 znaków, czyli tej samej długości co u Char-RNN.

| Początek | Model | % słów z korpusu Quo vadis | Unikalne 3-gramy [%] | Unikalne słowa [%] |
|---|---|---|---|---|
| krótki-korpus | Char-RNN | 92.0 | 90.8 | 98.4 |
| krótki-korpus | papuGaPT2 | 70.2 | 92.3 | 94.6 |
| krótki-inny | Char-RNN | 92.4 | 93.7 | 98.6 |
| krótki-inny | papuGaPT2 | 65.7 | 91.2 | 97.0 |

| Początek / ziarno | Char-RNN [gen.] | papuGaPT2 [gen.] |
|---|---|---|
| krótki-korpus / 1 | „upijaną pokrytą naukę z radę, wiedział Chilon. Nigdy na bramy zaś winogradem chrześcijańskich.” | „stęknął z bólu. Nie dał po sobie poznać, że się rozpłakał. W gabinecie dało się dostrzec deskę.” |
| krótki-korpus / 0 | „padały przyjdzie swoją miasta, a przynajmniej znacznie jesteśmy wszystko…” | „zapytał, jak znalazł tuszy kolegów w okresie 911/92. – Słuchaj co? – Rocznik Świnkowy zażartował sobie na antenie programu śniadaniowego.” |
| krótki-inny / 0 | „padały przyjdzie swoją miasta, a przynajmniej znacznie jesteśmy wszystko…” | „zapytał, jak znalazł się na stronie wtc, ponieważ nie było tam podrukowanych programów, a strona miała inny kod źródłowy.” |
| krótki-inny / 1 | „upiętego, i ja. W okrutnika! Posłuchaj niepodobieństwo obok niego jak chrześcijan…” | „prosi o identyfikację. Udało się mu odnaleźć nowy sprzęt, który ostatecznie nie został wyczyszczony z instalatora.” |

### 3.5. Zakres dodatkowy — blokada 3-gramów

- Zapętlony początek: `i rzekł: nie wiem. i rzekł: nie wiem. i rzekł: nie wiem. ` (57 znaków).
- Historia blokady obejmuje tekst startowy i wygenerowaną kontynuację.
- Kontynuacja ma zawsze 150 znaków: blokada ani razu nie wykluczyła wszystkich znaków.

| Początek | Wariant | Blokada | Unikalne 3-gramy [%] | „się” | „nie” | „rzekł” |
|---|---|---|---|---|---|---|
| zapętlony | greedy | nie | 33.8 | 4.0 | 1.0 | 0 |
| zapętlony | greedy | tak | **100.0** | 1.0 | 0.0 | 0 |
| zapętlony | T = 0.8 | nie | 90.8 | 1.3 | 0.7 | 0 |
| zapętlony | T = 0.8 | tak | 100.0 | 0.7 | 0.0 | 0 |
| krótki-korpus | greedy | nie | 37.2 | 3.0 | 0.0 | 0 |
| krótki-korpus | greedy | tak | **100.0** | 1.0 | 1.0 | 0 |
| krótki-korpus | T = 0.8 | nie | 90.3 | 2.0 | 0.0 | 0.3 |
| krótki-korpus | T = 0.8 | tak | 100.0 | 0.7 | 0.3 | 0 |

Dla T = 0.8 wartości są średnią z 3 ziaren.

| Wariant | Kontynuacja [gen.] |
|---|---|
| zapętlony, greedy, bez blokady | „Jednakże nie mogę się w tym domu i **począł powtarzać się w tym domu i począł powtarzać się w tym domu i** począł…” |
| zapętlony, greedy, z blokadą | „Jednakże na to poczęła się w tym domu **istotnia** nowe przyjaźń dla **mnik** imieniu, ale jak pierwszy wydał sobie, żem ci patrząc nudziła.” |
| krótki-korpus, T = 0.8, ziarno 1, z blokadą | „upijaną pokrytą dla niej nocą wieczora w jednej. Pamiętaj takiego Kapitona, trzeba było z **pragniać** ilość do nóg Puteu.” |

## 4. Analiza i interpretacja

**Temperatura:**
- Wraz ze wzrostem T poprawność słów spada, a różnorodność rośnie:
  - % słów z korpusu: 100 (greedy) → 97.6 (T = 0.3) → 90.2 (0.8) → 83.6 (1.0) → 50.5 (1.5) → 34.0 (2.0);
  - % unikalnych 3-gramów: 37.2 → 72.3 → 90.3 → 92.8 → 96.6 → 98.4.
- **Greedy i T = 0.3** wpadają w pętlę „począł powtarzać się w tym domu i”. Greedy powtarza ją do końca: 37.2% unikalnych 3-gramów. Przy T = 0.3 we wszystkich 3 ziarnach powtarzają się „począł” i „poczęła się”.
- **T = 0.8–1.0:** słowa w większości poprawne, ale zdania niespójne, z błędną odmianą: „swoją miasta”, „z radę”. Pojawiają się postacie z korpusu (Chilon, Tygellinus, Petroniusz) i dialogi z „—”.
- **T = 1.5:** połowa słów nie występuje w korpusie („fosidowędą”, „sestylzę”). Model nadal zachowuje strukturę: akapity, dialog, kropki.
- **T = 2.0 względem T = 1.5:**
  - % słów z korpusu spada z 50.5 do 34.0;
  - rozpada się też interpunkcja: „,,”, „;.”, „Utr—g”;
  - pojawiają się zbitki niemożliwe w polszczyźnie („tmfrai”, „Acpń”, „śdyśnejnadetałó”).

**Filtry przy T = 1.0:**
- top-k = 5 i top-p = 0.9 podnoszą % słów z korpusu z 83.6 do 92.1 i 92.0, bo odcinają ogon rozkładu.
- top-k = 5 zmniejsza różnorodność (86.9% unikalnych 3-gramów).
- top-p = 0.9 zachowuje różnorodność na poziomie T = 1.0 (90.8% unikalnych 3-gramów, 98.4% unikalnych słów).

**Kilka ziaren:**
- Ten sam seed daje te same pierwsze znaki przy T = 0.8, 1.0 i top-p. Na przykład ziarno 1 zawsze zaczyna się od „upij…”, a ziarno 2 od „pot…”. Pierwsze losowania trafiają na te same znaki, a różnice pojawiają się później.
- Pętla przy niskiej T i rozpad słów przy T ≥ 1.5 występują dla wszystkich 3 ziaren, więc to cecha ustawienia, a nie pojedynczej próby.

**Dodatkowy kontekst:**
- Dopisanie „Po uczcie ” nie zmieniło ani jednego znaku w 22 próbach.
- Krótki-inny pokrył się z krótkim-korpus w 9 z 22 prób.
- Wniosek: stan GRU po przetworzeniu początku zależy praktycznie tylko od ostatnich kilku znaków (tu „…ę i ” / „…p i ”). Wcześniejszy kontekst jest „zapominany”.
- Możliwe przyczyny:
  - trening na krótkich oknach (SEKW = 40) ze stanem zerowanym na początku każdego okna;
  - mały model (668 tys. parametrów) uczony tylko przez 1.77 epoki.
- Model nie utrzymuje tematu: początek o programiście zawsze przechodzi w realia Quo vadis.

**Char-RNN vs papuGaPT2:**
- **Temat.** papuGaPT2 podejmuje temat początku: dla „Programista…” pisze o stronie, kodzie źródłowym, logowaniu i haśle. Char-RNN ignoruje temat i generuje styl powieści.
- **Gramatyka.** Zdania papuGaPT2 są poprawne gramatycznie („Nie dał po sobie poznać, że się rozpłakał.”). Char-RNN myli odmianę („swoją miasta”, „z radę”).
- **Zgodność z początkiem.** Przy początku z Quo vadis papuGaPT2 odchodzi od realiów powieści („okres 911/92”, „program śniadaniowy”). To wiarygodnie brzmiący, ale zmyślony tekst (halucynacja).
- **Co mierzy % słów z korpusu.** Niższy wynik papuGaPT2 (70.2 / 65.7 wobec 92.0 / 92.4) wynika ze współczesnego słownictwa spoza Quo vadis, a nie z błędów pisowni.
- **Przyczyny różnic:**
  - 186 razy więcej parametrów;
  - tokenizacja BPE: 8 tokenów zamiast 30 znaków, więc kontekst jest liczony w słowach, a nie w literach;
  - uwaga przyczynowa ma bezpośredni dostęp do całego początku, a RNN do jednego stanu;
  - znacznie większy i różnorodny korpus.

**Blokada 3-gramów:**
- Zawsze daje 100% unikalnych 3-gramów i przerywa pętlę greedy (z 33.8% i 37.2% do 100%).
- Fraza z zapętlonego początku („rzekł”) nie była powtarzana nawet bez blokady. Model przeszedł we własną pętlę „w tym domu i począł powtarzać się”.
- Blokada usuwa naturalne powtórzenia: „się” w greedy spada z 4.0 do 1.0 i z 3.0 do 1.0, w T = 0.8 z 1.3 do 0.7 i z 2.0 do 0.7.
- Wymusza słowa spoza korpusu („istotnia”, „mnik”, „pragniać”). Historia obejmuje początek, więc po „Ligię i ” 3-gram „ i ” jest zablokowany do końca.

**Ograniczenia:**
- 3 ziarna na wariant.
- Miary są przybliżone: % słów z korpusu nie ocenia gramatyki ani sensu.
- Spójność oceniona jakościowo, na podstawie fragmentów.

## 5. Wnioski

1. **Temperatura:** niska (greedy, 0.3) daje poprawne słowa w pętli (37.2% i 72.3% unikalnych 3-gramów). Wysoka (1.5, 2.0) daje różnorodny, ale zepsuty tekst (50.5% i 34.0% słów z korpusu). T = 2.0 psuje dodatkowo interpunkcję i strukturę zdań.
2. **Filtry:** przy T = 1.0 podnoszą poprawność słów z 83.6% do około 92%. top-p = 0.9 nie traci przy tym różnorodności, a top-k = 5 traci: 86.9% unikalnych 3-gramów.
3. **Dodatkowy kontekst:** dopisanie 10 znaków przed początkiem nie zmieniło żadnej kontynuacji. Model praktycznie nie korzysta z kontekstu dalszego niż kilka ostatnich znaków i nie utrzymuje tematu początku.
4. **papuGaPT2** generuje gramatyczne zdania i podejmuje temat początku, ale może halucynować treści niezgodne z kontekstem. Char-RNN dobrze naśladuje styl i nazwy z Quo vadis, bez sensu i spójności na poziomie zdania.
5. **Blokada 3-gramów** skutecznie przerywa pętle, ale przy 150 znakach jest zbyt restrykcyjna: usuwa naturalne powtórzenia („się”) i wymusza nieistniejące słowa.
6. **Wybrane ustawienie: próbkowanie T = 1.0 z top-p = 0.9.** Daje najlepszy kompromis: 92.0% słów z korpusu, 90.8% unikalnych 3-gramów, 98.4% unikalnych słów, bez pętli i bez rozpadu słów. Przykład [gen.]: „Nigdy na bramy zaś winogradem chrześcijańskich. To chwila milczenia, wiedział Tygellinus…”.
7. **Kierunki poprawy:**
   - trening na dłuższych oknach lub z przenoszeniem stanu między oknami (truncated BPTT), żeby model wykorzystywał dłuższy kontekst;
   - większy model i dłuższy trening;
   - zamiast blokady 3-gramów łagodniejsza kara za powtórzenia, np. repetition penalty.
