# Data, cohort meaning and attribution

Raw and processed observations are not redistributed in this code ZIP. The acquisition/preparation scripts and the measured aggregate results are included. Provider terms and the pinned source provenance remain relevant when acquiring and sharing data.

| Source | Actual study target | Coverage and role |
|---|---|---|
| [CDC NWSS sample dataset](https://data.cdc.gov/d/j9g8-acpt) | log10(1 + copies/L), raw wastewater | 30 pre-2024-coverage-selected assay streams across seven states; 9,888 retained reports; naturally sparse monitoring |
| [Stanford San José deposit](https://doi.org/10.25740/yg713sw8276) | log10(N/PMMoV), settled solids | One plant, one primary series, 670 consecutive daily observations; controlled thinning |
| [EpiSewer study export](https://github.com/adrian-lison/EpiSewer-study) | log10(1 + copies/L), SARS-N2/respv6 | 14 plants, 5,525 site-days; denser irregular sampling, replicates and flow |

CDC selection is not national representativeness. Only19 selected sites have test reports and15 contribute uncensored forecast errors. Ten additional Oregon streams supplied the later same-network check and are not part of the original30. Keeping a fixed assay descriptor reduces obvious mixing but cannot prove unchanged laboratory practice.

CDC non-detects can enter history as LOD/2 proxies; they are not exact scoring targets. Swiss reported zeros lack equivalent censoring intervals and are retained as numeric reports. Technical replicates are averaged within retained same-dilution sample groups; they are not new independent community observations.

San José raw N and PMMoV measurements are available alongside the ratio, but do not create multiple independent sites. Its repository deposit is CC BY4.0; cite Chan, Kennedy, Wolfe and Boehm's deposit and [PLOS Water paper](https://doi.org/10.1371/journal.pwat.0000088). The separate live WastewaterSCAN service is not the acquired source.

CDC acquisition selects State_Territory records rather than WastewaterSCAN-source records. Attribute CDC/NWSS and contributing jurisdictions as described by the source. Swiss code pins EpiSewer-study commit `c0202239d5d25d99aab3f8ccb677198965063350`; retain provider attribution and consult the upstream repository's data notices rather than assuming a code license covers data. The model is acquired separately from its pinned public repository, retaining its model card and license.

Historical source revisions are possible. `requirements-lock.txt` records the study environment, not a guarantee that a future package index or public endpoint is unchanged. No claim is made that the summaries eliminate selection bias or establish infections from concentration.
