# Niedobór snu a nawyki z telefonem przed snem

Projekt z przedmiotu SUML. Badamy, jak wieczorne nawyki (czas z telefonem w łóżku, rodzaj
aplikacji, kofeina, chronotyp, praca zmianowa) wiążą się z długiem sennym, i udostępniamy
model klasyfikacyjny w postaci aplikacji webowej w Streamlit.

**Autorzy:** Maciej Dziura, Wiktor Rybakowski, Kuba Stanaszek

**Demo:** https://sleep-debt-predictor.streamlit.app/

## Dane

Zbiór [Sleep Debt and Screen Time: Late-Night Phone Habits](https://www.kaggle.com/datasets/samartalwar/sleep-debt-and-screen-time-late-night-phone-habits)
(Kaggle, samartalwar): 8500 osób, 18 kolumn. Zmienna celu `sleep_debt_category` ma cztery klasy:

| Klasa             | Etykieta w aplikacji | Udział |
| ----------------- | -------------------- | ------ |
| Optimal Recovery  | Pełna regeneracja    | 16,3%  |
| Mild Deficit      | Niewielki niedobór   | 23,6%  |
| Moderate Debt     | Umiarkowany dług     | 52,5%  |
| Severe Sleep Debt | Poważny dług senny   | 7,6%   |

Notatnik pobiera dane automatycznie przez `kagglehub`. Plik CSV nie jest przechowywany w repozytorium.

## Model

Do modelu trafia 10 zmiennych opisujących kontekst i zachowania przed snem oraz 2 cechy pochodne
(`long_phone_use`, `evening_caffeine`). Zmienne opisujące sam sen i jego skutki (np. długość snu,
zmęczenie następnego dnia) są usunięte, bo pozwalają odtworzyć kategorię niemal w 100% (wyciek
informacji).

Porównanie na zbiorze testowym (20%, stratyfikacja):

| Model                        | Accuracy | Balanced acc. | F1-macro  | Recall Severe |
| ---------------------------- | -------- | ------------- | --------- | ------------- |
| Baseline (najczęstsza klasa) | 0,525    | 0,250         | 0,172     | 0,000         |
| **Regresja logistyczna**     | 0,691    | **0,729**     | **0,672** | **0,922**     |
| Random Forest                | 0,701    | 0,685         | 0,668     | 0,760         |
| XGBoost                      | 0,696    | 0,672         | 0,662     | 0,690         |

Wybrana została regresja logistyczna (z wagami klas i standaryzacją), bo ma najlepsze F1-macro,
balanced accuracy i zdecydowanie najwyższy recall najrzadszej klasy Severe Sleep Debt. Potwierdza to
też 5-krotna walidacja krzyżowa (F1-macro 0,656 ± 0,009).

## Aplikacja

Użytkownik podaje swoje nawyki w formularzu, a aplikacja pokazuje przewidywaną kategorię długu
sennego i prawdopodobieństwo każdej z czterech klas.

## Struktura repozytorium

| Plik                        | Opis                                                                      |
| --------------------------- | ------------------------------------------------------------------------- |
| `app.py`                    | aplikacja Streamlit: formularz, przygotowanie cech, predykcja, wykres     |
| `model_sleep_debt.joblib`   | wytrenowany model, scaler i lista kolumn (zapisywany przez notatnik)      |
| `sleep_debt_analysis.ipynb` | EDA, preprocessing, porównanie modeli, zapis modelu oraz GUI w ipywidgets |
| `requirements.txt`          | zależności aplikacji                                                      |
| `requirements-notebook.txt` | zależności aplikacji i notatnika                                          |

## Uruchomienie

Wymagany Python 3.11 lub nowszy.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
```

Aplikacja:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikacja będzie dostępna pod adresem http://localhost:8501.

Notatnik:

```bash
pip install -r requirements-notebook.txt
jupyter notebook sleep_debt_analysis.ipynb
```

Uruchomienie całego notatnika trenuje model od nowa i nadpisuje `model_sleep_debt.joblib`.
