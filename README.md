# LMT Phenotype Analytics

Streamlit application for analysing behavioural phenotypes recorded with the **Live Mouse Tracker (LMT)**: group-housed mice identified by RFID, with many behavioural metrics per animal and per time phase (e.g. night 1, night 2…).

The app:
- imports LMT exports (`.txt` or `.csv`, tab separator detected automatically);
- splits the `genotype` column into sex and treatment (e.g. `M_SHAM`, `F_THC`; separator configurable);
- builds file-scoped animal and cage identifiers, because RFID chips (and cage numbers derived from them) are reused between cohorts;
- removes the cage effect with a linear mixed model (cage as random effect), then expresses each metric as a Z-score anchored on the control group at the baseline phase, separately for each sex;
- groups metrics into behavioural domains and plots phenotypic trajectories across phases (treated/mutant vs control);
- exports figures and tables.

A detailed bilingual guide (French/English) explaining each step and its rationale is built into the app ("Mode d'emploi & rationnel mathématique").

## Installation and use

```bash
python -m pip install -r requirements.txt
streamlit run LMT.py
```

## Input format

One row per animal × time phase, with the LMT metric columns (e.g. `MoveisolatedTotalLen`, `Group2TotalLen`, `SAPNb`), the RFID, the cage, the source file and a `genotype` column combining sex and treatment (`M_SHAM`, `F_THC`, …). If groups are named `THC_M` instead of `M_THC`, the sex and the treatment are swapped: check the order before importing.

## Citation

If you use this software, please cite it via `CITATION.cff` (GitHub "Cite this repository" button).

## License

MIT — see [LICENSE](LICENSE).
