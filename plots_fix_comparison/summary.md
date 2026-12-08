# Authors' code vs corrected code (NYC)

± = half-width of the 95% t-interval over seeds.

| method | version | seeds | final coverage (%) | AUC (mean eval return) | seeds ever reaching the goal in evaluation |
|---|---|---|---|---|---|
| NEO | authors' code | 20 | 86.0 ± 6.7 | 54.4 ± 10.3 | 20/20 |
| NEO | corrected code | 20 | 86.3 ± 5.6 | 53.5 ± 11.0 | 20/20 |
| NEO (first ev.) | authors' code | 20 | 81.6 ± 5.9 | 58.8 ± 8.3 | 20/20 |
| NEO (first ev.) | corrected code | 20 | 86.0 ± 6.6 | 36.6 ± 13.9 | 20/20 |
| SP-novelty | authors' code | 20 | 50.2 ± 7.3 | 1.8 ± 2.5 | 4/20 |
| SP-novelty | corrected code | 20 | 59.8 ± 6.4 | 11.6 ± 12.7 | 13/20 |
| Q-learning-novelty | authors' code | 20 | 22.8 ± 2.4 | 0.0 ± 0.0 | 0/20 |
| Q-learning-novelty | corrected code | 20 | 20.2 ± 2.1 | 0.0 ± 0.0 | 0/20 |
