# Top-10 positive-weight terms per class (best model refitted on train+validation)

Model: ngram (1,2), C=10, class_weight=balanced. Weights are multinomial logistic-regression coefficients on TF-IDF features; a large positive weight means the term pushes the prediction towards that class. Classes: the 4 largest and the 4 smallest (train+validation counts).

* **23/49 biological sciences** (n=2771): ecosystem (18.00), dna (9.29), epigenetic (9.29), biology (7.60), rna (7.08), protein (5.93), genome (4.66), cell biology (4.47), bacteria (4.11), synthetic biology (3.97)
* **23/47 computer and information sciences** (n=2329): software (12.01), data (9.24), virtual reality (6.96), artificial intelligence (6.15), database (5.61), machine learning (5.60), data analysis (5.46), virtual (5.28), artificial (5.17), data processing (5.16)
* **23/43 physical sciences** (n=2090): acoustic (12.77), semiconductor (9.97), microscopy (9.77), spectroscopy (8.31), planet (6.53), quantum (6.42), laser (5.97), physics (5.38), thermodynamic (5.32), ultrasound (4.56)
* **25/67 environmental engineering** (n=1618): energy (14.76), sustainable energy (7.44), solar (6.75), waste (5.88), fuel (5.84), renewable (5.46), low carbon (5.38), renewable energy (5.30), waste management (4.84), gas (4.79)
* **27/79 agricultural biotechnology** (n=27): biomass (11.50), plant (4.98), sustainability (3.12), olive (2.78), nutrient (2.78), bioenergy (2.59), farmer (2.41), fertilizer (2.40), ceitec (2.38), bio (2.36)
* **25/71 environmental biotechnology** (n=24): bioreactor (4.88), compost (3.64), ore (3.46), bioremediation (2.88), fungus (2.86), mining (2.74), waste (2.72), organic (2.70), biomolecular (2.69), pillar (2.68)
* **27/87 veterinary sciences** (n=20): veterinary (8.78), veterinary medicine (6.80), animal (6.33), medicine (5.74), pollution control (4.31), plasma technology (4.30), horse (3.63), air pollution (3.08), control system (2.84), animal health (2.79)
* **21/41 other medical sciences** (n=7): forensic (6.03), medical knowledge (2.74), attack (2.46), security (2.39), new kind (2.22), medicine (2.22), medical (2.13), epistemic (2.11), scientist use (2.08), explosive (2.07)
