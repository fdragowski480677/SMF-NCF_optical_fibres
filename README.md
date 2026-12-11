# SMF-28 → NCF → powietrze: symulacja propagacji wiązki

Symulacja wiązki wychodzącej z włókna jednomodowego SMF-28 (λ = 1550 nm) przez
odcinek włókna bezrdzeniowego (NCF, *no-core fibre*, r = 62,5 µm) do powietrza.
Dwa niezależne, wzajemnie sprawdzające się modele:

| model | co umie | gdzie |
|---|---|---|
| **ABCD / parametr q** | wiązka gaussowska, wyniki analityczne, sweep długości NCF | `core/abcd.py`, `core/engine.py` |
| **optyka falowa** (widmo kątowe) | **dowolne** pole: gaussowskie, HG, LG (wir), super-gauss, przesunięta / pochylona; ściana NCF, Fresnel na fasecie, return loss | `core/wave.py` |

Dla wiązki gaussowskiej oba modele dają ten sam wynik (testy: `w(z)` z dokładnością
1 %, return loss z dokładnością 0,05 dB).

![analiza](docs/analysis.png)

## Animacje

| Gauss (LP01) | doughnut LG₀₁ | dwupłatowy LP₁₁ (HG₁₀) |
|---|---|---|
| ![](docs/gaussian.gif) | ![](docs/lg01_vortex.gif) | ![](docs/lp11_two_lobe.gif) |

Każda pokazuje: mapę intensywności wzdłuż osi (SMF → NCF → powietrze), przekrój
poprzeczny w bieżącym z (kadr podąża za wiązką), promień drugiego momentu `w(z)` i
natężenie szczytowe.

## Instalacja i uruchomienie

```bash
pip install numpy scipy matplotlib pytest
python -m pytest                      # 44 testy

python main.py                        # sweep + raport + wykres PNG (ABCD)
python main.py --ncf-mm 0.6           # konkretna długość NCF
python main.py --no-plots             # tylko raport w konsoli

# optyka falowa + animacja (GIF albo MP4 jeśli jest ffmpeg)
python main.py --ncf-mm 0.6 --animate beam.gif
python main.py --ncf-mm 0.6 --beam lg:0,1 --animate vortex.gif
python main.py --beam hg:2,1 --wave           # tylko podsumowanie liczbowe
python main.py --beam gaussian --offset-um 15 --tilt-mrad 8 --wave
```

Wiązki (`--beam`): `gaussian`, `lp11`, `hg:M,N`, `lg:P,L`, `supergauss[:rząd]`.
Ściana NCF (`--boundary`): `reflect` (domyślnie, całkowite wewnętrzne odbicie),
`absorb` (moc poza r > R liczona jako strata), `none` (bez płaszcza).

Animacja dużych siatek trwa ok. 1–2 min (FFT 2-D, ~1200² punktów).

## Fizyka — co warto wiedzieć

* Płaski interfejs **nie zmienia promienia przewężenia** wiązki, tylko jego położenie.
  Dlatego kąt dywergencji daleko-polowej `λ/(π w0 n)` **nie zależy od długości NCF** —
  NCF **nie kolimuje**. Daje za to: rozszerzenie wiązki na fasecie (spadek natężenia
  ~90× dla x = 0,75 mm, ochrona przed uszkodzeniem) i silne tłumienie odbicia zwrotnego
  (return loss 14,8 → 34,4 dB).
* Return loss: odbicie z fasety wraca do spawu po drodze 2x, nakładka z modem SMF to
  dokładna całka dwóch gaussów `η = 4/[(w0/w + w/w0)² + (π n w0 w/(λR))²]`.
* Reguła bezpieczeństwa `w < 0,8·R` nie oznacza braku oddziaływania ze ścianą:
  przy `w = 0,8R` ok. 4 % mocy leży poza r = R. W modelu falowym widać to jako
  prążki dyfrakcyjne w powietrzu (obcięcie na krawędzi fasety).
* Model ściany `reflect` to split-step z uciętym skokiem współczynnika załamania —
  jakościowo poprawny, ale to przybliżenie paraksjalne.
* Odcinek SMF traktowany jest jako idealny prowadnik trybu startowego (pole się w nim
  nie zmienia); dla trybów wyższych rzędów oznacza to włókno kilkumodowe.

## Struktura

```
main.py                         wejście (CLI)
fiber_expander/core/            parameters, abcd, engine (ABCD), wave (optyka falowa)
fiber_expander/analysis/        raport, wykresy, animacje
fiber_expander/tests/           testy (fizyka ABCD, optyka falowa)
docs/                           wykres i animacje
```
