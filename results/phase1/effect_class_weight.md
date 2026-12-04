# Effect of `class_weight='balanced'` (ngram (1,2), C=10)

Per-class F1 computed from the out-of-fold predictions of the same 5 CV folds (each project is predicted once, by the model that did not see it). Rows sorted by class size in train+validation. Macro-F1 of these pooled predictions: None 0.3481, balanced 0.3887 (slightly different from the mean of per-fold macro-F1 reported by GridSearchCV).

Classes that gain with balanced: 28, lose: 7, unchanged: 4.

| class | name | n_train | F1_None | F1_balanced | delta |
|---|---|---|---|---|---|
| 23/49 | biological sciences | 2771 | 0.613 | 0.603 | -0.009 |
| 23/47 | computer and information sciences | 2329 | 0.528 | 0.524 | -0.005 |
| 23/43 | physical sciences | 2090 | 0.625 | 0.624 | -0.001 |
| 25/67 | environmental engineering | 1618 | 0.569 | 0.582 | 0.013 |
| 21/35 | basic medicine | 1531 | 0.56 | 0.566 | 0.006 |
| 25/73 | electrical engineering, electronic engineering, information engineering | 1528 | 0.501 | 0.498 | -0.002 |
| 29/91 | economics and business | 1516 | 0.521 | 0.524 | 0.004 |
| 21/39 | clinical medicine | 1510 | 0.592 | 0.589 | -0.003 |
| 23/53 | chemical sciences | 1269 | 0.489 | 0.494 | 0.005 |
| 29/101 | sociology | 1124 | 0.459 | 0.445 | -0.014 |
| 29/99 | social geography | 918 | 0.582 | 0.606 | 0.024 |
| 23/45 | earth and related environmental sciences | 815 | 0.53 | 0.534 | 0.004 |
| 25/63 | materials engineering | 764 | 0.461 | 0.47 | 0.009 |
| 23/51 | mathematics | 743 | 0.598 | 0.595 | -0.004 |
| 29/97 | political sciences | 678 | 0.486 | 0.487 | 0.002 |
| 21/37 | medical biotechnology | 566 | 0.596 | 0.628 | 0.032 |
| 21/33 | health sciences | 492 | 0.343 | 0.381 | 0.039 |
| 25/75 | mechanical engineering | 453 | 0.34 | 0.397 | 0.058 |
| 27/81 | agriculture, forestry, and fisheries | 366 | 0.318 | 0.388 | 0.07 |
| 31/113 | history and archaeology | 274 | 0.415 | 0.431 | 0.016 |
| 25/77 | civil engineering | 253 | 0.171 | 0.296 | 0.125 |
| 31/107 | languages and literature | 248 | 0.501 | 0.525 | 0.024 |
| 29/93 | psychology | 230 | 0.278 | 0.335 | 0.057 |
| 25/69 | nanotechnology | 200 | 0.283 | 0.349 | 0.067 |
| 31/111 | philosophy, ethics and religion | 188 | 0.55 | 0.569 | 0.019 |
| 25/59 | other engineering and technologies | 177 | 0.312 | 0.363 | 0.05 |
| 31/109 | arts | 156 | 0.309 | 0.4 | 0.091 |
| 29/89 | law | 118 | 0.273 | 0.351 | 0.077 |
| 29/105 | educational sciences | 109 | 0.248 | 0.343 | 0.094 |
| 27/83 | animal and dairy science | 106 | 0.207 | 0.325 | 0.118 |
| 25/65 | chemical engineering | 104 | 0.037 | 0.208 | 0.171 |
| 25/57 | medical engineering | 103 | 0.146 | 0.292 | 0.146 |
| 25/61 | industrial biotechnology | 76 | 0.024 | 0.179 | 0.154 |
| 31/115 | other humanities | 51 | 0.111 | 0.164 | 0.053 |
| 29/103 | media and communications | 33 | 0.0 | 0.0 | 0.0 |
| 27/79 | agricultural biotechnology | 27 | 0.0 | 0.0 | 0.0 |
| 25/71 | environmental biotechnology | 24 | 0.0 | 0.0 | 0.0 |
| 27/87 | veterinary sciences | 20 | 0.0 | 0.095 | 0.095 |
| 21/41 | other medical sciences | 7 | 0.0 | 0.0 | 0.0 |
