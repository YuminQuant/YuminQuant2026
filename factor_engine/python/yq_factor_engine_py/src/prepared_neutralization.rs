use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use yq_factor_engine::operators::cross_sectional::cs_neutralize_regression;

#[pyfunction]
pub fn percentile_by_group(
    py: Python<'_>, scores: Vec<Option<f64>>, groups: Vec<i32>,
) -> PyResult<Vec<Option<f64>>> {
    if scores.len() != groups.len() {
        return Err(PyValueError::new_err("scores and industry groups must have the same length"));
    }
    Ok(py.allow_threads(|| {
        let mut sections: BTreeMap<i32, Vec<(usize, f64)>> = BTreeMap::new();
        for (index, (value, group)) in scores.iter().zip(groups).enumerate() {
            if let Some(value) = value.filter(|v| v.is_finite() && group >= 0) {
                sections.entry(group).or_default().push((index, value));
            }
        }
        let mut output = vec![None; scores.len()];
        for mut rows in sections.into_values().filter(|rows| rows.len() > 1) {
            rows.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
            let mut start = 0;
            while start < rows.len() {
                let end = start + rows[start..].partition_point(|row| row.1 == rows[start].1);
                let rank = (start + end - 1) as f64 / (2.0 * (rows.len() - 1) as f64);
                for &(index, _) in &rows[start..end] {
                    output[index] = Some(rank);
                }
                start = end;
            }
        }
        output
    }))
}

#[pyfunction]
#[pyo3(signature = (scores, exposures, groups = None, keep_industry_on_constant_size = false))]
pub fn neutralize_cross_section(
    py: Python<'_>,
    scores: Vec<Option<f64>>,
    exposures: Vec<Vec<Option<f64>>>,
    groups: Option<Vec<Option<i32>>>,
    keep_industry_on_constant_size: bool,
) -> PyResult<Vec<Option<f64>>> {
    let size = scores.len();
    if exposures.iter().any(|column| column.len() != size)
        || groups.as_ref().is_some_and(|column| column.len() != size)
    {
        return Err(PyValueError::new_err(
            "neutralization scores, exposures and groups must have the same length",
        ));
    }
    if keep_industry_on_constant_size && (groups.is_none() || exposures.len() != 1) {
        return Err(PyValueError::new_err(
            "industry fallback requires one size exposure and industry groups",
        ));
    }
    Ok(py.allow_threads(|| {
        // Public Rust regression accepts categorical codes as strings.
        let groups = groups.map(|column| {
            column
                .into_iter()
                .map(|group| group.filter(|code| *code >= 0).map(|code| code.to_string()))
                .collect::<Vec<_>>()
        });
        let exposures = exposures.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let residual = cs_neutralize_regression(&scores, &exposures, groups.as_deref(), None);
        if !keep_industry_on_constant_size || residual.iter().any(Option::is_some) {
            return residual;
        }
        // Prepared model targets have historically retained industry demeaning
        // when SIZE supplies no independent variation.
        let observed = scores
            .iter()
            .zip(exposures[0])
            .map(|(score, size)| score.filter(|_| size.is_some_and(f64::is_finite)))
            .collect::<Vec<_>>();
        cs_neutralize_regression(&observed, &[], groups.as_deref(), None)
    }))
}
