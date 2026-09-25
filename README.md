# 1. Przejdź do katalogu projektu

# 2. Uruchom testy jednostkowe
python -m pytest fiber_expander/tests/test_physics.py -v

# 3a. Pełna symulacja (sweep + raport + wykres PNG)
python main.py

# 3b. Z wyświetleniem wykresu interaktywnie
python main.py --show

# 3c. Tylko raport konsolowy (bez wykresu)
python main.py --no-plots

# 3d. Symulacja dla konkretnej długości NCF (np. 1.5 mm)
python main.py --ncf-mm 1.5

# 3e. Testy + wyjście (przez main.py)
python main.py --run-tests
