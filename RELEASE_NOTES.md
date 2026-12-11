# Public release changes

- Kept the experimental training, feature, metric, costing, plotting, and workbook source code.
- Replaced the original price workbook with the supplied masked publication sample, unchanged.
- Reduced the SL–Pr CSV to its exact original column headers, with no data rows.
- Added support for the supplied English price headers and explicit errors for empty training data or masked prices.
- Removed archived input-hash and private baseline comparisons from local result verification. They cannot apply to substituted public templates. Other local result reconciliation checks remain.
- Limited `summarize_update.py` to exporting the candidate grid and selected-family summaries, without private baseline comparisons.
- Replaced the Chinese final summary and automatic ZIP packaging with an English local summary. Private-data packaging is no longer automatic.
- Added English documentation and a public release checker. Original-language schema identifiers and product descriptions remain for compatibility with the supplied workbook.

The public release has not retrained the experiment or independently reproduced the paper's numerical results. Full reproduction requires authorized local records, actual prices, and the original billing-item identifiers. Public input checks and source syntax checks are separate from scientific result verification.
