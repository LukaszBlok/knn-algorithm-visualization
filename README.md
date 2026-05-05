# Klasyfikator KNN - K Najbliższych Sąsiadów

Projekt zaliczeniowy z przedmiotu **Eksploracja Danych**
Autor: Łukasz Błok (318094)

---

## Opis programu

Interaktywna aplikacja graficzna implementująca algorytm **K-Nearest Neighbors (KNN)**. Program wczytuje dane uczące z pliku, wyświetla je na wykresie 2D i umożliwia klasyfikację nowych punktów poprzez kliknięcie na wykres.

---

## Wymagania

- Python 3.x
- `numpy`

Instalacja:

```
pip install numpy
```

---

## Uruchomienie

```
python main.py
```

---

## Format pliku wejściowego

Program obsługuje pliki `.txt` oraz `.csv`.

Każda linia zawiera dwie cechy i etykietę klasy oddzielone przecinkami:

```
x1,x2,kategoria
5.1,3.5,1
4.9,3.0,2
6.3,3.3,3
```

- `x1`, `x2` - wartości liczbowe (cechy punktu)
- `kategoria` - liczba całkowita oznaczająca klasę
- Nagłówek w pierwszym wierszu jest opcjonalny - program wykrywa go automatycznie
- Puste linie i nieprawidłowe wiersze są ignorowane

W folderze projektu znajdują się przykładowe pliki z danymi: `input.csv` oraz `input.txt`.

---

## Obsługa programu

1. Kliknij **"Wczytaj dane"** i wybierz plik z danymi uczącymi
2. Punkty uczące pojawią się na wykresie jako kolorowe kółka - każda klasa ma inny kolor
3. Ustaw parametry klasyfikacji w górnym panelu
4. **Kliknij dowolne miejsce na wykresie**, aby sklasyfikować nowy punkt
5. Punkt zostanie narysowany jako kwadrat w kolorze przypisanej klasy
6. Panel po prawej stronie wyświetli szczegóły klasyfikacji
7. Przycisk **"Wyczyść punkty"** usuwa wszystkie kliknięte punkty z wykresu

---

## Parametry klasyfikacji

### Liczba sąsiadów (k)

Zakres: 1-20. Określa, ilu najbliższych sąsiadów bierze udział w głosowaniu. Mała wartość k daje bardziej szczegółowe granice klas, duża k - bardziej wygładzone.

### Metryka odległości

| Metryka | Wzór | Opis |
|---------|------|------|
| **Euklidesowa** | `sqrt((x1-x2)^2 + (y1-y2)^2)` | Odległość w linii prostej |
| **Miejska (Manhattan)** | `|x1-x2| + |y1-y2|` | Suma różnic współrzędnych |

### Tryb głosowania

| Tryb | Opis |
|------|------|
| **Proste** | Każdy sąsiad ma jeden głos - wygrywa klasa z największą liczbą głosów |
| **Ważone** | Bliższy sąsiad ma większy wpływ - waga głosu = `1 / odległość^2` |

---

## Obsługa remisów

Gdy głosowanie nie wyłoni jednoznacznego zwycięzcy:

1. Program sprawdza, która z remisujących klas ma więcej reprezentantów w zbiorze uczącym - ta klasa wygrywa
2. Jeśli nadal nie można rozstrzygnąć - punkt jest rysowany jako **czarny kwadrat**

---

## Szczegóły implementacji

- **Normalizacja** - dane są skalowane do zakresu [-1, 1] przed klasyfikacją, co zapewnia równy wpływ obu cech niezależnie od ich oryginalnej skali
- **Obsługa remisów w odległości** - jeśli kilka punktów jest w dokładnie tej samej odległości co k-ty sąsiad, wszystkie są uwzględniane w głosowaniu
- **Dynamiczna aktualizacja** - zmiana parametrów (k, metryka, głosowanie) natychmiast przelicza klasyfikację wszystkich klikniętych punktów
