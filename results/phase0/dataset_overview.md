# Dataset overview (raw `projects.xlsx`)

* Rows: **35,378** · Columns: **19**
* Kept after label construction: **31,982** · train+validation **25,585** · test **6,397**
* Duplicate abstracts among kept projects (identical after collapsing whitespace and lower-casing):
  **46** projects in **22** groups. **11** groups straddled split_v1;
  **0** straddle the current split_v2, which keeps each group on one side (DATA_LOG D08).

| column | dtype | missing | missing_% | n_unique |
|---|---|---|---|---|
| projectID | int64 | 0 | 0.0 | 35378 |
| acronym | str | 0 | 0.0 | 32965 |
| title | str | 0 | 0.0 | 35103 |
| summary | str | 0 | 0.0 | 35353 |
| startDate | datetime64[us] | 11 | 0.03 | 987 |
| endDate | datetime64[us] | 11 | 0.03 | 1690 |
| totalCost | float64 | 0 | 0.0 | 18444 |
| ecMaxContribution | float64 | 0 | 0.0 | 18178 |
| masterCall | str | 20358 | 57.54 | 375 |
| subCall | str | 0 | 0.0 | 892 |
| fundingScheme | str | 0 | 0.0 | 63 |
| rcn | int64 | 0 | 0.0 | 35378 |
| topic | str | 0 | 0.0 | 3487 |
| topic_title | str | 0 | 0.0 | 3263 |
| countryContr | str | 0 | 0.0 | 20374 |
| coordinatorCountry | str | 0 | 0.0 | 58 |
| euroSciVocCode | str | 3326 | 9.4 | 22797 |
| publicationID | str | 18166 | 51.35 | 17212 |
| patentID | str | 34499 | 97.52 | 874 |

Notes
* `euroSciVocCode` is a string holding a Python list; parsed with `ast.literal_eval` into `codes`.
* `masterCall`, `subCall`, `fundingScheme`, `rcn`, `topic`, `topic_title` are not described in the
  assignment. `topic` / `topic_title` name the call topic and nearly reveal the category, so they are
  **never used as features**; only `summary` is the model input.
