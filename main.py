import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import math
import random
import numpy as np


class KNNClassifier:
    def __init__(self):
        self.X_train = None  # dane uczące (cechy)
        self.y_train = None  # etykiety klas
        self.normalized_X = None  # znormalizowane dane
        self.min_vals = None  # wartości minimalne cech (do normalizacji)
        self.max_vals = None  # wartości maksymalne cech (do normalizacji)
        self.categories = set()  # zbiór unikalnych kategorii
        self.color_map = {}  # mapowanie kategorii na kolory

    def load_data(self, filename):
        """Wczytanie danych z pliku tekstowego lub CSV, z obsługą cudzysłowów."""
        try:
            X = []
            y = []

            # Określenie rozszerzenia pliku
            file_extension = filename.lower().split('.')[-1]

            # Dodajemy bardziej szczegółowe informacje diagnostyczne
            debug_info = []
            debug_info.append(f"Próba wczytania pliku: {filename}")
            debug_info.append(f"Rozszerzenie pliku: {file_extension}")

            with open(filename, 'r') as file:
                # Najpierw sprawdzamy zawartość pliku
                file_content = file.readlines()
                debug_info.append(f"Liczba wierszy w pliku: {len(file_content)}")

                if len(file_content) == 0:
                    raise ValueError("Plik jest pusty")

                # Sprawdzenie czy pierwszy wiersz to nagłówek
                first_line = file_content[0].strip()
                values = first_line.split(',')
                debug_info.append(f"Pierwszy wiersz: {first_line}")
                debug_info.append(f"Liczba kolumn: {len(values)}")

                # Usuwamy cudzysłowy z wartości
                values = [v.strip('"\'') for v in values]

                has_header = False
                # Sprawdzamy, czy pierwszy wiersz wygląda jak nagłówek
                try:
                    float(values[0])
                    float(values[1])
                    int(float(values[2]))  # Konwertujemy przez float dla większej elastyczności
                    # Jeśli dotarliśmy tutaj, pierwszy wiersz zawiera dane numeryczne
                    has_header = False
                    debug_info.append("Pierwszy wiersz zawiera dane numeryczne")
                except (ValueError, IndexError):
                    # Pierwszy wiersz to prawdopodobnie nagłówek
                    has_header = True
                    debug_info.append("Pierwszy wiersz to prawdopodobnie nagłówek")

                # Przetwarzamy wiersze danych
                start_idx = 1 if has_header else 0
                for i in range(start_idx, len(file_content)):
                    line = file_content[i].strip()
                    if not line:  # Pomijamy puste linie
                        continue

                    values = line.split(',')
                    if len(values) < 3:
                        debug_info.append(f"Wiersz {i + 1} ma za mało kolumn: {line}")
                        continue  # Za mało kolumn

                    # Usuwamy cudzysłowy z wartości i czyszczenie z białych znaków
                    values = [v.strip().strip('"\'') for v in values]

                    try:
                        x1 = float(values[0])
                        x2 = float(values[1])
                        category = int(float(values[2]))  # Konwertujemy przez float dla większej elastyczności
                        X.append([x1, x2])
                        y.append(category)
                        self.categories.add(category)
                    except (ValueError, IndexError) as e:
                        debug_info.append(
                            f"Błąd w wierszu {i + 1}: {str(e)}, wiersz: {line}, wartości po czyszczeniu: {values}")
                        continue  # Pomijamy nieprawidłowe wiersze

            debug_info.append(f"Wczytano poprawnie {len(X)} punktów danych")
            if not X:
                raise ValueError(
                    f"Nie znaleziono poprawnych danych w pliku.\nInformacje diagnostyczne:\n" + "\n".join(debug_info))

            self.X_train = np.array(X)
            self.y_train = np.array(y)

            # Generujemy mapę kolorów dla kategorii
            colors = ["red", "blue", "green", "purple", "orange", "brown"]
            self.color_map = {cat: colors[i % len(colors)] for i, cat in enumerate(sorted(self.categories))}
            debug_info.append(f"Kategorie: {sorted(self.categories)}")

            # Normalizacja danych
            self._normalize_data()

            print("\n".join(debug_info))  # Wypisujemy informacje diagnostyczne do konsoli
            return True
        except Exception as e:
            error_message = f"Błąd wczytywania danych: {str(e)}"
            print(error_message)  # Wypisujemy błąd do konsoli
            if hasattr(e, '__traceback__'):
                import traceback
                traceback.print_tb(e.__traceback__)  # Wypisujemy pełny traceback błędu
            messagebox.showerror("Błąd", error_message)
            return False

    def _normalize_data(self):
        """Normalizacja danych do zakresu [-1, 1]."""
        if self.X_train is None or len(self.X_train) == 0:
            return

        self.min_vals = np.min(self.X_train, axis=0)
        self.max_vals = np.max(self.X_train, axis=0)

        # Obsługa przypadku, gdy min i max są równe (zapobieganie dzieleniu przez zero)
        range_vals = self.max_vals - self.min_vals
        range_vals[range_vals == 0] = 1

        # Normalizacja do zakresu [-1, 1] zamiast [0, 1]
        self.normalized_X = 2 * (self.X_train - self.min_vals) / range_vals - 1

    def normalize_point(self, point):
        """Normalizacja pojedynczego punktu do zakresu [-1, 1]."""
        if self.min_vals is None or self.max_vals is None:
            return point

        range_vals = self.max_vals - self.min_vals
        range_vals[range_vals == 0] = 1

        # Normalizacja do zakresu [-1, 1]
        return 2 * (np.array(point) - self.min_vals) / range_vals - 1

    def denormalize_point(self, norm_point):
        """Przekształcenie znormalizowanego punktu [-1, 1] na oryginalny."""
        if self.min_vals is None or self.max_vals is None:
            return norm_point

        range_vals = self.max_vals - self.min_vals

        # Przekształcenie z zakresu [-1, 1] do oryginalnego zakresu
        return (norm_point + 1) / 2 * range_vals + self.min_vals

    def euclidean_distance(self, p1, p2):
        """Obliczenie odległości euklidesowej między dwoma punktami."""
        return np.sqrt(np.sum((p1 - p2) ** 2))

    def manhattan_distance(self, p1, p2):
        """Obliczenie odległości miejskiej (Manhattan) między dwoma punktami."""
        return np.sum(np.abs(p1 - p2))

    def predict(self, point, k=3, metric='euklidesowa', voting='proste'):
        """Predykcja kategorii dla nowego punktu."""
        if self.normalized_X is None or self.y_train is None:
            return None

        # Wybór funkcji odległości
        distance_func = self.euclidean_distance if metric == 'euklidesowa' else self.manhattan_distance

        # Obliczenie odległości do wszystkich punktów treningowych
        distances = []
        for i, x in enumerate(self.normalized_X):
            dist = distance_func(x, point)
            distances.append((dist, self.y_train[i], i))

        # Sortowanie według odległości
        distances.sort()

        # Wybór k najbliższych sąsiadów, uwzględniając remisy
        k_neighbors = distances[:k]

        # Sprawdzamy, czy istnieją dodatkowe punkty w tej samej odległości co k-ty sąsiad
        if k < len(distances):
            k_distance = k_neighbors[-1][0]  # Odległość k-tego sąsiada
            i = k
            # Dodajemy wszystkie punkty z tą samą odległością
            while i < len(distances) and distances[i][0] == k_distance:
                k_neighbors.append(distances[i])
                i += 1

        # Głosowanie
        if voting == 'proste':
            # Proste głosowanie - liczy się każdy głos tak samo
            votes = {}
            for dist, category, idx in k_neighbors:
                votes[category] = votes.get(category, 0) + 1

            # Sprawdzamy czy jest remis
            max_votes = max(votes.values())
            candidates = [cat for cat, vote in votes.items() if vote == max_votes]

            if len(candidates) > 1:
                # Jest remis - liczmy częstość kategorii w zbiorze danych
                category_counts = {}
                for category in self.y_train:
                    category_counts[category] = category_counts.get(category, 0) + 1

                # Sprawdzamy, czy kategorie remisujące są również równoliczne w zbiorze danych
                candidate_counts = [category_counts.get(c, 0) for c in candidates]

                if len(set(candidate_counts)) == 1:  # Wszystkie kategorie są równoliczne
                    # Specjalny przypadek: czarny kwadrat, wielokategorialny wynik
                    return "multiple", sorted(candidates), k_neighbors

                # Wybierz kategorię z największą liczbą wystąpień w zbiorze danych
                predicted_category = max(candidates, key=lambda c: category_counts.get(c, 0))
            else:
                # Nie ma remisu - bierzemy jedynego kandydata
                predicted_category = candidates[0]
        else:
            # Głosowanie ważone odwrotnością kwadratu odległości
            votes = {}
            for dist, category, idx in k_neighbors:
                # Unikamy dzielenia przez zero
                weight = 1 / (dist ** 2) if dist > 0 else float('inf')
                votes[category] = votes.get(category, 0) + weight

            # Sprawdzamy czy jest remis (równe wagi)
            max_vote_weight = max(votes.values())
            candidates = [cat for cat, weight in votes.items() if weight == max_vote_weight]

            if len(candidates) > 1:
                # Jest remis - liczmy częstość kategorii w zbiorze danych
                category_counts = {}
                for category in self.y_train:
                    category_counts[category] = category_counts.get(category, 0) + 1

                # Sprawdzamy, czy kategorie remisujące są również równoliczne w zbiorze danych
                candidate_counts = [category_counts.get(c, 0) for c in candidates]

                if len(set(candidate_counts)) == 1:  # Wszystkie kategorie są równoliczne
                    # Specjalny przypadek: czarny kwadrat, wielokategorialny wynik
                    return "multiple", sorted(candidates), k_neighbors

                # Wybierz kategorię z największą liczbą wystąpień w zbiorze danych
                predicted_category = max(candidates, key=lambda c: category_counts.get(c, 0))
            else:
                # Nie ma remisu - bierzemy jedynego kandydata
                predicted_category = candidates[0]

        # Zwracamy przewidywaną kategorię i k najbliższych sąsiadów
        return predicted_category, k_neighbors


class KNNApp:
    def __init__(self, root):
        self.root = root
        self.root.title("K-najbliższych sąsiadów")

        # Konfiguracja okna na pełny ekran
        self.root.state('zoomed')  # Na Windows ustawia okno na maksymalny rozmiar

        # Alternatywnie dla innych systemów
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        self.root.geometry(f"{screen_width}x{screen_height}")

        self.knn = KNNClassifier()

        # Zmienne do śledzenia klikniętych punktów
        self.clicked_points = []  # Lista wszystkich klikniętych punktów: (norm_point, predicted_category)
        self.current_point = None  # Aktualnie zaznaczony punkt
        self.current_neighbors = []  # Sąsiedzi aktualnie zaznaczonego punktu

        # Flaga zapobiegająca niepotrzebnym aktualizacjom
        self.is_updating = False

        self.create_ui()

    def create_ui(self):
        """Utworzenie interfejsu użytkownika."""
        # Górny panel z przyciskami i opcjami
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill=tk.X)

        # Przycisk do wczytywania danych
        load_btn = ttk.Button(top_frame, text="Wczytaj dane", command=self.load_data)
        load_btn.grid(row=0, column=0, padx=5)

        # Wybór liczby sąsiadów k
        ttk.Label(top_frame, text="Liczba sąsiadów k:").grid(row=0, column=1, padx=5)
        self.k_var = tk.IntVar(value=3)
        self.k_var.trace_add("write", self.on_k_change)  # Obserwuj zmiany zmiennej

        k_spinbox = ttk.Spinbox(top_frame, from_=1, to=20, textvariable=self.k_var, width=5)
        k_spinbox.grid(row=0, column=2, padx=5)

        # Wybór metryki
        ttk.Label(top_frame, text="Metryka:").grid(row=0, column=3, padx=5)
        self.metric_var = tk.StringVar(value="euklidesowa")
        self.metric_var.trace_add("write", self.on_parameter_change)  # Obserwuj zmiany zmiennej

        metrics = ttk.Combobox(top_frame, textvariable=self.metric_var, values=["euklidesowa", "miejska"],
                               state="readonly", width=10)
        metrics.grid(row=0, column=4, padx=5)

        # Wybór rodzaju głosowania
        ttk.Label(top_frame, text="Głosowanie:").grid(row=0, column=5, padx=5)
        self.voting_var = tk.StringVar(value="proste")
        self.voting_var.trace_add("write", self.on_parameter_change)  # Obserwuj zmiany zmiennej

        voting = ttk.Combobox(top_frame, textvariable=self.voting_var, values=["proste", "ważone"], state="readonly",
                              width=10)
        voting.grid(row=0, column=6, padx=5)

        # Przycisk do wyczyszczenia punktów
        clear_btn = ttk.Button(top_frame, text="Wyczyść punkty", command=self.clear_clicked_points)
        clear_btn.grid(row=0, column=7, padx=5)

        # Główny kontener na elementy interfejsu
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Panel z wyświetlaczem danych
        self.canvas_frame = ttk.Frame(main_container)
        self.canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Canvas do rysowania punktów - dostosowany do wymagań
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()

        # Szerokość canvasa pomniejszona, aby zostawić miejsce na legendę z prawej strony
        self.canvas_width = int(screen_width * 0.7)  # 70% szerokości ekranu

        # Wydłużamy obszar rysowania w pionie (oś Y)
        self.aspect_ratio = 1.5  # Współczynnik wydłużenia osi Y (1.5 oznacza, że oś Y jest 1.5x dłuższa niż X)
        self.canvas_height = int(screen_height * 0.8 * self.aspect_ratio)  # 80% wysokości ekranu * współczynnik

        # Kontener przewijany, aby obsłużyć powiększony obszar Y
        canvas_container = ttk.Frame(self.canvas_frame)
        canvas_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Paski przewijania
        x_scrollbar = ttk.Scrollbar(canvas_container, orient=tk.HORIZONTAL)
        x_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)

        y_scrollbar = ttk.Scrollbar(canvas_container)
        y_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Canvas z paskami przewijania
        self.canvas = tk.Canvas(canvas_container, width=self.canvas_width, height=int(screen_height * 0.75),
                                bg="white", bd=2, relief=tk.SUNKEN,
                                xscrollcommand=x_scrollbar.set, yscrollcommand=y_scrollbar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        x_scrollbar.config(command=self.canvas.xview)
        y_scrollbar.config(command=self.canvas.yview)

        # Konfiguracja obszaru przewijania
        self.canvas.config(scrollregion=(0, 0, self.canvas_width, self.canvas_height))

        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # Panel z legendą - teraz jako oddzielny panel po prawej stronie
        legend_frame = ttk.Frame(main_container, padding=10, width=int(screen_width * 0.2))
        legend_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))

        ttk.Label(legend_frame, text="Legenda:", font=("Arial", 12, "bold")).pack(anchor=tk.W, pady=(0, 10))

        # Panel legend będzie wypełniany dynamicznie przy wczytywaniu danych
        self.legend_frame = legend_frame

        # Panel z informacjami
        info_frame = ttk.Frame(main_container, padding=10, width=int(screen_width * 0.2))
        info_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))

        ttk.Label(info_frame, text="Informacje o klasyfikacji:", font=("Arial", 12, "bold")).pack(anchor=tk.W,
                                                                                                  pady=(0, 10))

        # Przewijany obszar tekstowy na informacje
        self.info_text = tk.Text(info_frame, width=35, height=30, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(info_frame, orient=tk.VERTICAL, command=self.info_text.yview)
        self.info_text.configure(yscrollcommand=scrollbar.set)
        self.info_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Status bar
        self.status_var = tk.StringVar(value="Gotowy")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def on_k_change(self, *args):
        """Obsługa zmiany wartości k."""
        try:
            # Upewniamy się, że wartość k jest prawidłowa
            k = self.k_var.get()
            if k < 1:
                self.k_var.set(1)
            elif k > 20:
                self.k_var.set(20)

            # Aktualizacja klasyfikacji
            self.on_parameter_change()
        except:
            pass  # Ignorujemy nieprawidłowe wartości

    def on_parameter_change(self, *args):
        """Obsługa zmiany parametrów klasyfikatora."""
        # Zapobiegamy rekurencyjnym wywołaniom
        if self.is_updating:
            return

        # Sprawdzamy, czy mamy jakiekolwiek kliknięte punkty
        if self.clicked_points:
            # Używamy opóźnienia, aby dać czas na aktualizację kontrolek
            self.root.after(10, self.update_all_points)

    def update_all_points(self):
        """Aktualizacja wszystkich klikniętych punktów z nowymi parametrami."""
        # Ustawiamy flagę aktualizacji
        self.is_updating = True

        try:
            # Pobieramy aktualne parametry
            k = self.k_var.get()
            metric = self.metric_var.get()
            voting = self.voting_var.get()

            # Usuwamy zaznaczenia
            self.canvas.delete("current_point_highlight")
            self.canvas.delete("neighbor")
            self.canvas.delete("distance_line")
            self.canvas.delete("distance_text")

            # Usuwamy wszystkie kwadraty punktów
            for i in range(len(self.clicked_points)):
                self.canvas.delete(f"clicked_point_{i}")

            # Aktualizujemy wszystkie punkty
            updated_points = []
            for i, (point, _, _, _, _) in enumerate(self.clicked_points):
                # Wykonujemy klasyfikację z aktualnymi parametrami
                result = self.knn.predict(point, k, metric, voting)

                # Rysujemy punkt na canvasie
                canvas_x, canvas_y = self.get_canvas_coordinates(point)

                # Sprawdzamy czy mamy remis
                if isinstance(result[0], str) and result[0] == "multiple":
                    multiple_categories = result[1]
                    neighbors = result[2]

                    # Rysujemy czarny kwadrat
                    self.canvas.create_rectangle(canvas_x - 10, canvas_y - 10, canvas_x + 10, canvas_y + 10,
                                                 fill="black", outline="black", width=2,
                                                 tags=f"clicked_point_{i}")

                    # Dodajemy zaktualizowany punkt do listy
                    updated_points.append((point, "multiple", k, metric, voting))
                else:
                    predicted_category, neighbors = result

                    # Rysujemy kwadrat w odpowiednim kolorze
                    color = self.knn.color_map.get(predicted_category, "black")
                    self.canvas.create_rectangle(canvas_x - 10, canvas_y - 10, canvas_x + 10, canvas_y + 10,
                                                 fill=color, outline="black", width=2,
                                                 tags=f"clicked_point_{i}")

                    # Dodajemy zaktualizowany punkt do listy
                    updated_points.append((point, predicted_category, k, metric, voting))

            # Zastępujemy starą listę punktów nową, zaktualizowaną listą
            self.clicked_points = updated_points

            # Jeśli mamy aktualnie zaznaczony punkt, aktualizujemy jego zaznaczenie i informacje
            if self.current_point is not None:
                # Znajdujemy indeks bieżącego punktu w zaktualizowanej liście
                current_point_idx = -1
                for i, (point, _, _, _, _) in enumerate(self.clicked_points):
                    if np.array_equal(np.array(point), np.array(self.current_point)):
                        current_point_idx = i
                        break

                if current_point_idx >= 0:
                    # Aktualizujemy informacje o bieżącym punkcie
                    point, category, _, _, _ = self.clicked_points[current_point_idx]

                    # Wykonujemy klasyfikację ponownie, aby uzyskać informacje o sąsiadach
                    result = self.knn.predict(point, k, metric, voting)

                    # Aktualizacja informacji w panelu
                    self.info_text.delete(1.0, tk.END)
                    original_point = self.knn.denormalize_point(np.array(point))
                    self.info_text.insert(tk.END, f"Punkt: ({original_point[0]:.2f}, {original_point[1]:.2f})\n")
                    self.info_text.insert(tk.END, f"Znormalizowany: ({point[0]:.2f}, {point[1]:.2f})\n")

                    if category == "multiple":
                        multiple_categories = result[1]
                        neighbors = result[2]
                        self.info_text.insert(tk.END,
                                              f"REMIS - możliwe kategorie: {', '.join(map(str, multiple_categories))}\n")
                    else:
                        neighbors = result[1]
                        self.info_text.insert(tk.END, f"Przewidywana kategoria: {category}\n")

                    self.info_text.insert(tk.END,
                                          f"Parametry:\n - k: {k}\n - metryka: {metric}\n - głosowanie: {voting}\n\n")

                    self.info_text.insert(tk.END, "Najbliżsi sąsiedzi:\n")
                    for i, (dist, cat, idx) in enumerate(neighbors):
                        self.info_text.insert(tk.END, f"{i + 1}. Kategoria {cat}, odległość: {dist:.4f}\n")

                    # Zaznaczamy obecnie analizowany punkt obramowaniem
                    canvas_x, canvas_y = self.get_canvas_coordinates(point)
                    self.canvas.create_rectangle(canvas_x - 12, canvas_y - 12, canvas_x + 12, canvas_y + 12,
                                                 outline="red", width=2, tags="current_point_highlight")

                    # Aktualizujemy informacje o sąsiadach
                    self.current_neighbors = neighbors

                    # Rysujemy połączenia do sąsiadów
                    self.draw_neighbor_connections(point, neighbors, metric)

            # Aktualizujemy status
            self.status_var.set(f"Zaktualizowano wszystkie punkty (k={k}, metryka={metric}, głosowanie={voting})")
        finally:
            # Resetujemy flagę aktualizacji
            self.is_updating = False

    def draw_neighbor_connections(self, point, neighbors, metric):
        """Rysuje połączenia do sąsiadów z odpowiednim stylem w zależności od metryki."""
        canvas_x, canvas_y = self.get_canvas_coordinates(point)

        # Określamy styl linii w zależności od metryki
        line_style = (4, 4)  # domyślnie przerywana
        if metric == "euklidesowa":
            line_style = (4, 4)  # przerywana dla metryki euklidesowej
        else:  # manhattan
            line_style = (2, 6)  # inna linia przerywana dla metryki Manhattan

        for dist, cat, idx in neighbors:
            neighbor_x, neighbor_y = self.get_canvas_coordinates(self.knn.normalized_X[idx])

            # Zaznaczamy sąsiada przez pogrubienie jego obramowania
            self.canvas.create_oval(neighbor_x - 8, neighbor_y - 8, neighbor_x + 8, neighbor_y + 8,
                                    outline="black", width=3, tags="neighbor")

            # Rysujemy linię od punktu do sąsiada z odpowiednim stylem w zależności od metryki
            if metric == "miejska":
                # Dla metryki Manhattan rysujemy "schody" (najpierw poziomo, potem pionowo)
                self.canvas.create_line(canvas_x, canvas_y, neighbor_x, canvas_y,
                                        fill="gray", dash=line_style, tags="distance_line")
                self.canvas.create_line(neighbor_x, canvas_y, neighbor_x, neighbor_y,
                                        fill="gray", dash=line_style, tags="distance_line")
            else:
                # Dla metryki euklidesowej rysujemy prostą linię
                self.canvas.create_line(canvas_x, canvas_y, neighbor_x, neighbor_y,
                                        fill="gray", dash=line_style, tags="distance_line")

            # Wyświetlamy odległość
            mid_x = (canvas_x + neighbor_x) / 2
            mid_y = (canvas_y + neighbor_y) / 2
            self.canvas.create_text(mid_x, mid_y, text=f"{dist:.4f}",
                                    fill="black", font=("Arial", 9), tags="distance_text")

    def update_classification(self):
        """Aktualizacja klasyfikacji aktualnie zaznaczonego punktu z nowymi parametrami."""
        # Ustawiamy flagę aktualizacji
        self.is_updating = True

        try:
            # Pobieramy aktualne parametry
            k = self.k_var.get()
            metric = self.metric_var.get()
            voting = self.voting_var.get()

            # Sprawdzamy czy mamy punkt do klasyfikacji
            if self.current_point is None or self.knn.normalized_X is None:
                return

            # Wykonujemy klasyfikację z aktualnymi parametrami
            result = self.knn.predict(self.current_point, k, metric, voting)

            # Usuwamy poprzednie zaznaczenia sąsiadów i linii (ale nie punktów!)
            self.canvas.delete("current_point_highlight")
            self.canvas.delete("neighbor")
            self.canvas.delete("distance_line")
            self.canvas.delete("distance_text")

            # Sprawdzamy, czy mamy do czynienia ze specjalnym przypadkiem remisu
            if isinstance(result[0], str) and result[0] == "multiple":
                multiple_categories = result[1]  # Lista możliwych kategorii
                neighbors = result[2]  # k sąsiadów

                # Aktualizacja informacji w panelu
                self.info_text.delete(1.0, tk.END)
                original_point = self.knn.denormalize_point(np.array(self.current_point))
                self.info_text.insert(tk.END, f"Punkt: ({original_point[0]:.2f}, {original_point[1]:.2f})\n")
                self.info_text.insert(tk.END,
                                      f"Znormalizowany: ({self.current_point[0]:.2f}, {self.current_point[1]:.2f})\n")
                self.info_text.insert(tk.END,
                                      f"REMIS - możliwe kategorie: {', '.join(map(str, multiple_categories))}\n")
                self.info_text.insert(tk.END,
                                      f"Parametry:\n - k: {k}\n - metryka: {metric}\n - głosowanie: {voting}\n\n")

                self.info_text.insert(tk.END, "Najbliżsi sąsiedzi:\n")
                for i, (dist, cat, idx) in enumerate(neighbors):
                    self.info_text.insert(tk.END, f"{i + 1}. Kategoria {cat}, odległość: {dist:.4f}\n")

                # Zaznaczamy obecnie analizowany punkt obramowaniem
                canvas_x, canvas_y = self.get_canvas_coordinates(self.current_point)
                self.canvas.create_rectangle(canvas_x - 12, canvas_y - 12, canvas_x + 12, canvas_y + 12,
                                             outline="red", width=2, tags="current_point_highlight")

                # Aktualizujemy informacje o ostatnim punkcie
                self.current_neighbors = neighbors

                # Zaktualizowanie punktu w liście klikniętych punktów
                for i, (point, _, _, _, _) in enumerate(self.clicked_points):
                    if np.array_equal(point, self.current_point):
                        # Zastępujemy informację o kategorii
                        self.clicked_points[i] = (point, "multiple", k, metric, voting)
                        break

            else:
                # Standardowy przypadek - jedna przewidywana kategoria
                predicted_category, neighbors = result

                # Aktualizacja informacji w panelu
                self.info_text.delete(1.0, tk.END)
                original_point = self.knn.denormalize_point(np.array(self.current_point))
                self.info_text.insert(tk.END, f"Punkt: ({original_point[0]:.2f}, {original_point[1]:.2f})\n")
                self.info_text.insert(tk.END,
                                      f"Znormalizowany: ({self.current_point[0]:.2f}, {self.current_point[1]:.2f})\n")
                self.info_text.insert(tk.END, f"Przewidywana kategoria: {predicted_category}\n")
                self.info_text.insert(tk.END,
                                      f"Parametry:\n - k: {k}\n - metryka: {metric}\n - głosowanie: {voting}\n\n")

                self.info_text.insert(tk.END, "Najbliżsi sąsiedzi:\n")
                for i, (dist, cat, idx) in enumerate(neighbors):
                    self.info_text.insert(tk.END, f"{i + 1}. Kategoria {cat}, odległość: {dist:.4f}\n")

                # Zaznaczamy obecnie analizowany punkt obramowaniem
                canvas_x, canvas_y = self.get_canvas_coordinates(self.current_point)
                self.canvas.create_rectangle(canvas_x - 12, canvas_y - 12, canvas_x + 12, canvas_y + 12,
                                             outline="red", width=2, tags="current_point_highlight")

                # Aktualizujemy informacje o ostatnim punkcie
                self.current_neighbors = neighbors

                # Zaktualizowanie punktu w liście klikniętych punktów
                for i, (point, _, _, _, _) in enumerate(self.clicked_points):
                    if np.array_equal(np.array(point), np.array(self.current_point)):
                        # Zastępujemy informację o kategorii
                        self.clicked_points[i] = (point, predicted_category, k, metric, voting)
                        break

            # Zaznaczamy sąsiadów niezależnie od przypadku
            canvas_x, canvas_y = self.get_canvas_coordinates(self.current_point)

            # Określamy styl linii w zależności od metryki
            line_style = (4, 4)  # domyślnie przerywana
            if metric == "euklidesowa":
                line_style = (4, 4)  # przerywana dla metryki euklidesowej
            else:  # manhattan
                line_style = (2, 6)  # inna linia przerywana dla metryki Manhattan

            for dist, cat, idx in neighbors:
                neighbor_x, neighbor_y = self.get_canvas_coordinates(self.knn.normalized_X[idx])

                # Zaznaczamy sąsiada przez pogrubienie jego obramowania
                self.canvas.create_oval(neighbor_x - 8, neighbor_y - 8, neighbor_x + 8, neighbor_y + 8,
                                        outline="black", width=3, tags="neighbor")

                # Rysujemy linię od punktu do sąsiada z odpowiednim stylem w zależności od metryki
                if metric == "miejska":
                    # Dla metryki Manhattan rysujemy "schody" (najpierw poziomo, potem pionowo)
                    self.canvas.create_line(canvas_x, canvas_y, neighbor_x, canvas_y,
                                            fill="gray", dash=line_style, tags="distance_line")
                    self.canvas.create_line(neighbor_x, canvas_y, neighbor_x, neighbor_y,
                                            fill="gray", dash=line_style, tags="distance_line")
                else:
                    # Dla metryki euklidesowej rysujemy prostą linię
                    self.canvas.create_line(canvas_x, canvas_y, neighbor_x, neighbor_y,
                                            fill="gray", dash=line_style, tags="distance_line")

                # Wyświetlamy odległość
                mid_x = (canvas_x + neighbor_x) / 2
                mid_y = (canvas_y + neighbor_y) / 2
                self.canvas.create_text(mid_x, mid_y, text=f"{dist:.4f}",
                                        fill="black", font=("Arial", 9), tags="distance_text")

            # Aktualizujemy status
            self.status_var.set(f"Zaktualizowano klasyfikację (k={k}, metryka={metric}, głosowanie={voting})")
        finally:
            # Resetujemy flagę aktualizacji
            self.is_updating = False

    def load_data(self):
        """Wczytanie danych z pliku."""
        filename = filedialog.askopenfilename(
            title="Wybierz plik ze zbiorem uczącym",
            filetypes=[
                ("Pliki danych", "*.txt;*.csv"),
                ("Pliki tekstowe", "*.txt"),
                ("Pliki CSV", "*.csv"),
                ("Wszystkie pliki", "*.*")
            ]
        )

        if filename:
            if self.knn.load_data(filename):
                self.status_var.set(f"Wczytano dane z {filename}")
                self.draw_data_points()
                self.update_legend()
                self.clear_clicked_points()
            else:
                self.status_var.set("Błąd wczytywania danych")

    def update_legend(self):
        """Aktualizacja legendy w oddzielnym panelu."""
        # Czyścimy istniejące widgety w ramce legendy
        for widget in self.legend_frame.winfo_children():
            if widget.winfo_class() != "TLabel" or widget.cget("text") != "Legenda:":
                widget.destroy()

        # Dodajemy legendę jako oddzielne widgety w ramce legendy
        for i, (category, color) in enumerate(sorted(self.knn.color_map.items())):
            legend_item_frame = ttk.Frame(self.legend_frame)
            legend_item_frame.pack(fill=tk.X, pady=2)

            # Kolorowy kwadrat jako próbka koloru
            color_sample = tk.Canvas(legend_item_frame, width=20, height=20, bg=color, bd=1, relief=tk.RAISED)
            color_sample.pack(side=tk.LEFT, padx=(0, 10))

            # Etykieta z tekstem
            ttk.Label(legend_item_frame, text=f"Kategoria {category}", font=("Arial", 10)).pack(side=tk.LEFT,
                                                                                                anchor=tk.W)

        # Dodajemy czarny kolor dla remisu
        legend_item_frame = ttk.Frame(self.legend_frame)
        legend_item_frame.pack(fill=tk.X, pady=2)
        color_sample = tk.Canvas(legend_item_frame, width=20, height=20, bg="black", bd=1, relief=tk.RAISED)
        color_sample.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(legend_item_frame, text="Remis", font=("Arial", 10)).pack(side=tk.LEFT, anchor=tk.W)

    def draw_data_points(self):
        """Rysowanie punktów danych na płótnie."""
        self.canvas.delete("all")

        if self.knn.normalized_X is None:
            return

        # Margines i skala
        margin = 80
        scale_x = self.canvas_width - 2 * margin
        scale_y = self.canvas_height - 2 * margin

        # Rysowanie osi współrzędnych
        self.draw_coordinate_system(margin, scale_x, scale_y)

        # Rysowanie punktów danych
        for i, (x, y) in enumerate(self.knn.normalized_X):
            # Konwersja z zakresu [-1, 1] na współrzędne płótna
            canvas_x = margin + (x + 1) / 2 * scale_x
            canvas_y = margin + (1 - (y + 1) / 2) * scale_y  # Odwracamy oś Y

            category = self.knn.y_train[i]
            color = self.knn.color_map.get(category, "black")

            # Rysujemy punkt jako kółko
            self.canvas.create_oval(canvas_x - 6, canvas_y - 6, canvas_x + 6, canvas_y + 6,
                                    fill=color, outline="black", tags=f"point_{i}")

    def draw_coordinate_system(self, margin, scale_x, scale_y):
        """Rysowanie układu współrzędnych z podziałkami."""
        # Punkty środkowe osi współrzędnych
        center_x = margin + scale_x / 2
        center_y = margin + scale_y / 2

        # Oś X
        self.canvas.create_line(margin, center_y, margin + scale_x, center_y,
                                fill="black", width=2, arrow=tk.LAST)

        # Oś Y
        self.canvas.create_line(center_x, margin + scale_y, center_x, margin,
                                fill="black", width=2, arrow=tk.LAST)

        # Podziałki na osi X
        num_ticks = 10
        for i in range(num_ticks + 1):
            x_pos = margin + i * (scale_x / num_ticks)
            tick_value = -1 + i * (2 / num_ticks)  # Wartości od -1 do 1

            # Pionowa linia podziałki
            self.canvas.create_line(x_pos, center_y - 5, x_pos, center_y + 5, fill="black", width=1)

            # Etykieta podziałki (zaokrąglona do 1 miejsca po przecinku)
            if i % 2 == 0:  # Pokazujemy co drugą etykietę, aby uniknąć zagęszczenia
                self.canvas.create_text(x_pos, center_y + 20, text=f"{tick_value:.1f}", font=("Arial", 9))

        # Podziałki na osi Y
        for i in range(num_ticks + 1):
            y_pos = margin + i * (scale_y / num_ticks)
            tick_value = 1 - i * (2 / num_ticks)  # Wartości od 1 do -1 (odwrócone)

            # Pozioma linia podziałki
            self.canvas.create_line(center_x - 5, y_pos, center_x + 5, y_pos, fill="black", width=1)

            # Etykieta podziałki (zaokrąglona do 1 miejsca po przecinku)
            if i % 2 == 0:  # Pokazujemy co drugą etykietę
                self.canvas.create_text(center_x - 20, y_pos, text=f"{tick_value:.1f}", font=("Arial", 9))

        # Etykiety osi
        self.canvas.create_text(margin + scale_x + 20, center_y - 10, text="X", font=("Arial", 12, "bold"))
        self.canvas.create_text(center_x + 10, margin - 20, text="Y", font=("Arial", 12, "bold"))

        # Punkt (0,0) - środek układu
        self.canvas.create_text(center_x - 20, center_y + 20, text="(0,0)", font=("Arial", 9))

        # Pomocnicze linie siatki
        for i in range(1, num_ticks):
            if i % 2 == 0:  # Rysujemy co drugą linię siatki
                # Poziome linie siatki
                x_pos = margin + i * (scale_x / num_ticks)
                self.canvas.create_line(x_pos, margin, x_pos, margin + scale_y,
                                        fill="lightgray", dash=(2, 4))

                # Pionowe linie siatki
                y_pos = margin + i * (scale_y / num_ticks)
                self.canvas.create_line(margin, y_pos, margin + scale_x, y_pos,
                                        fill="lightgray", dash=(2, 4))

    def get_canvas_coordinates(self, normalized_point):
        """Konwertuje znormalizowane współrzędne [-1, 1] na współrzędne canvas."""
        margin = 80
        scale_x = self.canvas_width - 2 * margin
        scale_y = self.canvas_height - 2 * margin

        # Przekształcenie z zakresu [-1, 1] na zakres współrzędnych canvasa
        canvas_x = margin + (normalized_point[0] + 1) / 2 * scale_x
        canvas_y = margin + (1 - (normalized_point[1] + 1) / 2) * scale_y  # Odwracamy oś Y

        return canvas_x, canvas_y

    def get_normalized_coordinates(self, canvas_x, canvas_y):
        """Konwertuje współrzędne canvas na znormalizowane współrzędne [-1, 1]."""
        margin = 80
        scale_x = self.canvas_width - 2 * margin
        scale_y = self.canvas_height - 2 * margin

        # Przekształcenie ze współrzędnych canvasa na zakres [-1, 1]
        x = 2 * (canvas_x - margin) / scale_x - 1
        y = 1 - 2 * (canvas_y - margin) / scale_y  # Odwracamy oś Y

        # Ograniczamy do zakresu [-1, 1]
        x = max(-1, min(1, x))
        y = max(-1, min(1, y))

        return [x, y]

    def on_canvas_click(self, event):
        """Obsługa kliknięcia na canvas."""
        if self.knn.normalized_X is None:
            messagebox.showinfo("Informacja", "Najpierw wczytaj dane!")
            return

        # Pobieramy znormalizowane współrzędne klikniętego punktu
        # Uwzględniamy scrollowanie canvas
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)

        norm_point = self.get_normalized_coordinates(canvas_x, canvas_y)

        # Zapamiętujemy aktualny punkt (przed klasyfikacją)
        self.current_point = norm_point

        # Pobieramy aktualne parametry
        k = self.k_var.get()
        metric = self.metric_var.get()
        voting = self.voting_var.get()

        # Wykonujemy klasyfikację
        result = self.knn.predict(self.current_point, k, metric, voting)

        # Rysujemy nowy kwadrat (bez usuwania poprzednich)
        canvas_x, canvas_y = self.get_canvas_coordinates(self.current_point)

        # Sprawdzamy czy mamy remis
        if isinstance(result[0], str) and result[0] == "multiple":
            multiple_categories = result[1]
            neighbors = result[2]

            # Rysujemy czarny kwadrat
            self.canvas.create_rectangle(canvas_x - 10, canvas_y - 10, canvas_x + 10, canvas_y + 10,
                                         fill="black", outline="black", width=2,
                                         tags=f"clicked_point_{len(self.clicked_points)}")

            # Dodajemy punkt do listy klikniętych punktów
            self.clicked_points.append((norm_point, "multiple", k, metric, voting))

            # Wyświetlamy okno dialogowe z informacją o remisie
            message = "Wykryto remis: równa liczba punktów z różnych równolicznych kategorii.\n\n"
            message += f"Możliwe kategorie: {', '.join(map(str, multiple_categories))}\n"
            message += "Punkt zostanie oznaczony kolorem czarnym."
            messagebox.showinfo("Remis w klasyfikacji", message)
        else:
            predicted_category, neighbors = result

            # Rysujemy kwadrat w odpowiednim kolorze
            color = self.knn.color_map.get(predicted_category, "black")
            self.canvas.create_rectangle(canvas_x - 10, canvas_y - 10, canvas_x + 10, canvas_y + 10,
                                         fill=color, outline="black", width=2,
                                         tags=f"clicked_point_{len(self.clicked_points)}")

            # Dodajemy punkt do listy klikniętych punktów
            self.clicked_points.append((norm_point, predicted_category, k, metric, voting))

        # Aktualizujemy zaznaczenie i wyświetlanie informacji
        self.update_all_points()

    def redraw_clicked_points(self):
        """Ponowne narysowanie wszystkich klikniętych punktów."""
        # Usuwamy wszystkie kwadraty punktów
        for i in range(len(self.clicked_points)):
            self.canvas.delete(f"clicked_point_{i}")

        # Rysujemy je ponownie
        for i, (point, category, k, metric, voting) in enumerate(self.clicked_points):
            canvas_x, canvas_y = self.get_canvas_coordinates(point)

            if category == "multiple":
                # Remis - czarny kwadrat
                self.canvas.create_rectangle(canvas_x - 10, canvas_y - 10, canvas_x + 10, canvas_y + 10,
                                             fill="black", outline="black", width=2,
                                             tags=f"clicked_point_{i}")
            else:
                # Standardowy przypadek - kolorowy kwadrat
                color = self.knn.color_map.get(category, "black")
                self.canvas.create_rectangle(canvas_x - 10, canvas_y - 10, canvas_x + 10, canvas_y + 10,
                                             fill=color, outline="black", width=2,
                                             tags=f"clicked_point_{i}")

    def clear_clicked_points(self):
        """Wyczyszczenie klikniętych punktów."""
        # Usuwamy wszystkie kwadraty punktów
        for i in range(len(self.clicked_points)):
            self.canvas.delete(f"clicked_point_{i}")

        # Usuwamy zaznaczenie bieżącego punktu
        self.canvas.delete("current_point_highlight")
        self.canvas.delete("neighbor")
        self.canvas.delete("distance_line")
        self.canvas.delete("distance_text")

        # Czyścimy listę punktów
        self.clicked_points = []
        self.current_point = None
        self.current_neighbors = []
        self.info_text.delete(1.0, tk.END)
        self.status_var.set("Wyczyszczono punkty")

if __name__ == "__main__":
    root = tk.Tk()
    app = KNNApp(root)
    root.mainloop()