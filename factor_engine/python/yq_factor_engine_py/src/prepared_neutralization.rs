use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use yq_factor_engine::operators::cross_sectional::cs_neutralize_regression;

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
