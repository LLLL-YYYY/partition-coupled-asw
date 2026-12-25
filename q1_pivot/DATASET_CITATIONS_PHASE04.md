# Data-source citation audit (2026-12-25)
All data pages below were opened at the official UCI repository. Citation names/years are taken from the repository, not inferred. For records supplying only initials or no creator/year, retain the source format (do not invent an expansion). WDBC has unusual duplicated Street entries in current official citation, retained verbatim as attribution. Archive source hashes and reconstructed binary64 D hashes are separate in the manifest/JSON artifacts.

| Dataset | Official dataset citation, year | DOI |
|---|---|---|
| Ceramic | Chemical Composition of Ceramic Samples (2019), no named creator in citation | https://doi.org/10.24432/C54P5X |
| Wine | S. Aeberhard, M. Forina (1992), Wine | https://doi.org/10.24432/C5PC7J |
| WDBC | W. Wolberg, O. Mangasarian, N. Street, W. Street (1993), Breast Cancer Wisconsin (Diagnostic) | https://doi.org/10.24432/C5DW2B |
| Customers | Margarida Cardoso (2013), Wholesale customers | https://doi.org/10.24432/C5030X |
| Heart | Statlog (Heart), no named creator or date in official citation | https://doi.org/10.24432/C57303 |
| Dermatology | Nilsel Ilter, H. Guvenir (1998), Dermatology | https://doi.org/10.24432/C5FK5P |
| RNA | S. Fiorini (2016), gene expression cancer RNA-Seq | https://doi.org/10.24432/C5R88H |
| Optdigits | E. Alpaydin, C. Kaynak (1998), Optical Recognition of Handwritten Digits | https://doi.org/10.24432/C50P49 |
| Seeds | M. Charytanowicz, J. Niewczas, P. Kulczycki, P. Kowalski, S. Lukasik (2010), Seeds | https://doi.org/10.24432/C5H30K |
| Glass | B. German (1987), Glass Identification | https://doi.org/10.24432/C5WW2P |
| Ionosphere | V. Sigillito, S. Wing, L. Hutton, K. Baker (1989), Ionosphere | https://doi.org/10.24432/C5W01B |
| Libras | Daniel Dias, Sarajane Peres, Helton Bscaro (2009; official spelling), Libras Movement | https://doi.org/10.24432/C5GC82 |
| Segment | Statlog (Image Segmentation) (1990), no named creator | https://doi.org/10.24432/C5P01G |
| Multiple | R. Duin (1998), Multiple Features | https://doi.org/10.24432/C5HC70 |

UCI page IDs: 583,109,17,292,145,33,401,80,236,42,52,181,147,72 respectively. Official pages accessible at https://archive.ics.uci.edu/dataset/<id>. All above are datasets, not scientific-paper citations. Repository citation: Markelle Kelly, Rachel Longjohn, Kolby Nottingham, UCI Machine Learning Repository, https://archive.ics.uci.edu/citation.

Important scope: scikit-learn load_digits 1797x64 is a copy of the UCI Optdigits test set, per https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html . It is not an independent new data source relative to Optdigits; report the near-exact bipartition as a separate mathematical example, not seventh independent dataset. Six independent UCI datasets remain independent from the original 8. Multiple Features source also uses handwritten digits; dataset provenance UCI#72 distinct from UCI#80 (not claim underlying sources explicitly disjoint individuals). 
