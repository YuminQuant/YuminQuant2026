use rayon::prelude::*;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::symmetric_eigen::jacobi_eigen_symmetric;
use crate::factor::common::vector::clean;
use crate::factor::common::{ClassificationLevel, ClassificationMap};
use crate::factor::Factor;
use crate::operators::{cs_neutralize_regression, cs_zscore};

const WINDOW: usize = 20;
const MIN_OBS: usize = 14;
const MIN_PC1_EXPLAINED: f64 = 0.20;
const MIN_SUM_SQUARES: f64 = 1e-24;

struct PcaIdiosyncraticComposite;

pub fn create() -> Box<dyn Factor> {
    Box::new(PcaIdiosyncraticComposite)
}

impl Factor for PcaIdiosyncraticComposite {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: "pca_idiosyncratic_composite".into(),
            aliases: vec!["PCA_compound".into()],
            name: "PCA Idiosyncratic Composite".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["GXZQ", "price_volume", "volatility", "pca", "composite", "neutralize", "daily"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            description: "GXZQ latent-factor composite, not instrumented PCA. Use a 20-session return covariance PCA on non-BJ stocks with at least 14 observations. Center each stock's observed returns and put zeros in missing centered entries for PCA only. Fit realized observations only. IVR uses PC1; residual volatility and skew use PC2 as well when PC1 explains less than 20%. Equal-weight the three cross-sectional z-scores and neutralize the composite by SW L1 and Barra SIZE. Keep the paper's raw direction (lower is preferred).".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["close", "pre_close", "vol"])
                    .with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: WINDOW - 1 },
        }
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let closes = panel.column("close")?;
        let previous = panel.column("pre_close")?;
        let volume = panel.column("vol")?;
        let target = panel.slice_dates(
            &panel
                .dates()
                .iter()
                .copied()
                .filter(|&date| panel.is_target_date(date))
                .collect::<Vec<_>>(),
        );
        let size =
            target.column_from_panel(data.daily_panel(DatasetId::StockBarraDaily)?, "SIZE")?;
        let sector = ClassificationMap::from_table(
            data.daily(DatasetId::StockSwClassification)?,
            ClassificationLevel::Sector,
        )?;
        let instruments = panel.instruments();
        let n = instruments.len();
        let mut output = vec![None; target.shape_len()];
        if n == 0 {
            return Ok(target
                .column_from_values(output)?
                .to_factor_series(self.spec()));
        }
        let eligible: Vec<_> = instruments.iter().map(|code| !is_bj_stock(code)).collect();
        let returns: Vec<_> = (0..panel.shape_len())
            .into_par_iter()
            .map(|i| {
                clean(volume.values()[i]).filter(|v| *v > 0.0)?;
                let close = clean(closes.values()[i]).filter(|v| *v > 0.0)?;
                let previous = clean(previous.values()[i]).filter(|v| *v > 0.0)?;
                clean(Some(close / previous - 1.0))
            })
            .collect();
        output
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(target_i, row)| {
                let date = target.dates()[target_i];
                let end = panel
                    .dates()
                    .binary_search(&date)
                    .expect("target date comes from panel");
                if end + 1 < WINDOW {
                    return;
                }
                let start = end + 1 - WINDOW;
                let samples: Vec<_> = (0..n)
                    .map(|j| {
                        if !eligible[j] || !panel.is_present_offset(end * n + j) {
                            return None;
                        }
                        Sample::new(std::array::from_fn(|day| returns[(start + day) * n + j]))
                    })
                    .collect();
                let Some((pc1, pc2)) = components(&samples) else {
                    return;
                };
                let mut legs = [
                    Vec::with_capacity(n),
                    Vec::with_capacity(n),
                    Vec::with_capacity(n),
                ];
                for sample in samples {
                    let metrics =
                        sample.map_or([None; 3], |sample| sample.metrics(&pc1, pc2.as_deref()));
                    for (leg, value) in legs.iter_mut().zip(metrics) {
                        leg.push(value);
                    }
                }
                let [vol_z, ratio_z, skew_z] = legs.map(|leg| cs_zscore(&leg));
                let composite = (0..n)
                    .map(|i| Some((vol_z[i]? + ratio_z[i]? + skew_z[i]?) / 3.0))
                    .collect::<Vec<_>>();
                let groups = sector.groups_for(date, instruments);
                let exposure = &size.values()[target_i * n..(target_i + 1) * n];
                row.copy_from_slice(&cs_neutralize_regression(
                    &composite,
                    &[exposure],
                    Some(&groups),
                    None,
                ));
            });
        Ok(target
            .column_from_values(output)?
            .to_factor_series(self.spec()))
    }
}

struct Sample {
    centered: [f64; WINDOW],
    observed: [bool; WINDOW],
    count: usize,
}

impl Sample {
    fn new(values: [Option<f64>; WINDOW]) -> Option<Self> {
        let count = values.iter().flatten().count();
        if count < MIN_OBS {
            return None;
        }
        let mean = values.iter().flatten().sum::<f64>() / count as f64;
        Some(Self {
            centered: values.map(|value| value.map_or(0.0, |value| value - mean)),
            observed: values.map(|value| value.is_some()),
            count,
        })
    }

    fn basis(&self, component: &[f64]) -> [f64; WINDOW] {
        let mean = component
            .iter()
            .zip(self.observed)
            .filter_map(|(&v, valid)| valid.then_some(v))
            .sum::<f64>()
            / self.count as f64;
        std::array::from_fn(|i| {
            if self.observed[i] {
                component[i] - mean
            } else {
                0.0
            }
        })
    }

    fn metrics(self, pc1: &[f64], pc2: Option<&[f64]>) -> [Option<f64>; 3] {
        let total = dot(&self.centered, &self.centered);
        if total <= MIN_SUM_SQUARES {
            return [None; 3];
        }
        let first = self.basis(pc1);
        let mut residual = self.centered;
        remove_projection(&mut residual, &first);
        let ratio = clean(Some((dot(&residual, &residual) / total).clamp(0.0, 1.0)));
        if let Some(pc2) = pc2 {
            let mut second = self.basis(pc2);
            // Masking missing dates can break the orthogonality of the two PCs.
            remove_projection(&mut second, &first);
            remove_projection(&mut residual, &second);
        }
        let squares = dot(&residual, &residual);
        let std = (squares / self.count as f64).sqrt();
        let skew = (squares > MIN_SUM_SQUARES).then(|| {
            residual.iter().map(|x| x.powi(3)).sum::<f64>() / self.count as f64 / std.powi(3)
        });
        [clean(Some(std)), ratio, clean(skew)]
    }
}

fn components(samples: &[Option<Sample>]) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
    let mut gram = vec![0.0; WINDOW * WINDOW];
    // The time-domain Gram matrix shares the nonzero spectrum of the stock covariance.
    for sample in samples.iter().flatten() {
        for i in 0..WINDOW {
            for j in 0..=i {
                gram[i * WINDOW + j] += sample.centered[i] * sample.centered[j];
            }
        }
    }
    let trace: f64 = (0..WINDOW).map(|i| gram[i * WINDOW + i]).sum();
    if !trace.is_finite() || trace <= MIN_SUM_SQUARES {
        return None;
    }
    for i in 0..WINDOW {
        for j in 0..=i {
            gram[i * WINDOW + j] /= trace;
            gram[j * WINDOW + i] = gram[i * WINDOW + j];
        }
    }
    let mut eigen = jacobi_eigen_symmetric(gram, WINDOW).into_iter();
    let first = eigen.next()?;
    let second = if first.value < MIN_PC1_EXPLAINED {
        eigen
            .next()
            .filter(|pair| pair.value > f64::EPSILON)
            .map(|pair| pair.vector)
    } else {
        None
    };
    Some((first.vector, second))
}

fn dot(a: &[f64; WINDOW], b: &[f64; WINDOW]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn remove_projection(values: &mut [f64; WINDOW], basis: &[f64; WINDOW]) {
    let norm = dot(basis, basis);
    if norm > MIN_SUM_SQUARES {
        let beta = dot(values, basis) / norm;
        for (value, x) in values.iter_mut().zip(basis) {
            *value -= beta * x;
        }
    }
}
