# HAZQ nonlinear monthly factors

The 19 outputs are native stock daily factors registered under
`factor/chn_stock/daily/hazq_nonlinear/`. They are computed at actual SSE
month-ends and the final cross-section is carried until the next month-end.
The `HAZQ` and `nonlinear` tags identify the suite. The earnings gap is a
`fundamental` / `earnings_announcement` factor, not a `price_volume` factor.

- Spline: `div_yield_nl_spline`, `parent_net_profit_nl_spline`,
  `undistr_profit_nl_spline`, `bet_cagr_nl_spline`, `oper_cash_in_nl_spline`,
  `parent_compr_income_nl_spline`, `bp_nl_spline`, `earnings_open_gap_nl_spline`.
- Quadratic: `consensus_roe_fy2_chg_nl_quadratic`, `tax_refund_ttm_nl_quadratic`,
  `consensus_roe_fy3_nl_quadratic`, `taxes_payable_mv_nl_quadratic`,
  `minority_equity_mv_nl_quadratic`, `analyst_coverage_3m_nl_quadratic`.
- Sawtooth: `eps_growth_nl_sawtooth`, `income_tax_nl_sawtooth`,
  `compr_income_yoy_nl_sawtooth`, `fx_cash_ttm_nl_sawtooth`.
- Threshold: `div_yield_nl_threshold`.

Run `metadata` and select any of these IDs with the normal `run --asset stock
--frequency daily --factors ...` command. There is no separate fit command,
parameter artifact, raw output, or Python dependency.

## Training and publication

At month-end T, fit on the 24 preceding month-end feature cross-sections; T is
never a feature date in its own training set. Each historical label goes from
the next session's adjusted open to the following month-end's adjusted close.
The most recent eligible label is thus known at T's close. A missing entry or
exit quote is not filled. Use formal PIT financial statements and the
point-in-time consensus snapshots as originally available on each feature date.

Use at least 60 matched stocks per fitted month and 12 valid months per
model; quadratic/sawtooth and threshold also require at least four significant
months (for quadratic/sawtooth, in the dominant direction). The approximate
two-sided 10% t cutoff is 1.675. Spline coefficients are averaged across months
on common, pooled training-quantile knots; use 1–3 knots and degree 2–3 and
select by absolute monthly Rank ICIR, orienting by mean training Rank IC.
Threshold search uses a shared intercept and two slopes, with at least 10% of
each month's sample on either side, then takes the medians across significant
months. Sawtooth keeps ties together and uses the group's mean X as its center.

Industry-median filling acts only on prepared feature columns; clip bounds are
computed from original observations using 5 raw MAD. Skip clipping when MAD
is zero. Standardize before the first SW L1 + Barra SIZE regression. After the
nonlinear transform, project out the original feature, SW L1 and SIZE together.
Exclude BJ throughout. Missing or insufficient fits yield nulls.

The parent net profit output is an explicit proxy for the unavailable
ex-nonrecurring earnings. BET is static `log1p(g*PE_TTM)/log1p(g)` with
rolling two-year consensus CAGR and valid log domains; it is not the STD
variant. The earnings gap uses the first session strictly after the latest
formal quarterly disclosure, within six calendar months, because the source
does not reliably identify whether an announcement preceded the open.

Cold runs bootstrap the month-end history. A rolling provider state keeps
only 24 settled snapshots, one pending feature snapshot, and the latest held
scores; the engine then narrows subsequent source lookbacks. Market data is
projected to the two label fields and needed month endpoints/entries, except
for announcements, which also need daily open and previous close. The
industry, balance sheet, income, cash-flow and consensus dependencies are
shared only where requested.
