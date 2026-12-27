use std::{collections::BTreeSet, sync::Arc};

use super::minute_input::{compute_future_minute_many, future_minute_request, FutureMinuteField};
use crate::core::{FactorContext, FactorSeries, FactorSpec, Lookback};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::Factor;

pub(super) const WINDOWS: [usize; 9] = [5, 10, 15, 30, 60, 90, 120, 180, 360];
const MIN_SESSION_BARS: usize = 225;
const MAX_PRIOR_SESSIONS: usize = 4;

pub(super) struct WindowVariant {
    pub n: usize,
    /// Required bars preceding the output bar, including anchors for differences.
    pub history_bars: usize,
    pub detail: String,
}

type Evaluate = dyn Fn(&[Vec<Option<f64>>], &[usize]) -> Vec<Vec<Option<f64>>> + Send + Sync;

struct Variant {
    n: usize,
    history_bars: usize,
    spec: FactorSpec,
}

struct Formula {
    id: String,
    fields: &'static [FutureMinuteField],
    variants: Vec<Variant>,
    evaluate: Box<Evaluate>,
}

struct Output {
    formula: Arc<Formula>,
    variant: usize,
}

pub(super) fn variant_spec(
    template: &FactorSpec,
    fields: &[FutureMinuteField],
    variant: &WindowVariant,
) -> FactorSpec {
    let id = &template.id;
    assert!(
        variant.history_bars < (MAX_PRIOR_SESSIONS + 1) * MIN_SESSION_BARS,
        "lookback exceeds five minimum-length sessions for {} at n={}",
        id,
        variant.n,
    );
    let mut spec = template.clone();
    spec.dependencies = vec![future_minute_request(fields)];
    if variant.n != 0 {
        spec.id = format!("{id}_{}", variant.n);
        spec.name = spec.id.clone();
        spec.aliases.extend(
            template
                .aliases
                .iter()
                .map(|alias| format!("{alias}_{}", variant.n)),
        );
        spec.aliases.push(id.clone());
    }
    spec.lookback = Lookback {
        trading_days: variant
            .history_bars
            .div_ceil(MIN_SESSION_BARS)
            .min(MAX_PRIOR_SESSIONS),
    };
    spec.description = format!(
        "{} Window parameters | {} | Prior bars: {} | Prior trading days: {}",
        template.description, variant.detail, variant.history_bars, spec.lookback.trading_days,
    );
    spec
}

/// Register one formula and expose its parameterized output columns to the existing engine.
pub(super) fn register(
    factors: &mut Vec<Box<dyn Factor>>,
    template: FactorSpec,
    fields: &'static [FutureMinuteField],
    variants: Vec<WindowVariant>,
    evaluate: impl Fn(&[Vec<Option<f64>>], &[usize]) -> Vec<Vec<Option<f64>>> + Send + Sync + 'static,
) {
    let windows: Vec<_> = variants.iter().map(|variant| variant.n).collect();
    assert!(
        windows == [0]
            || (!windows.is_empty()
                && windows.iter().all(|&n| n > 0)
                && windows.iter().collect::<BTreeSet<_>>().len() == windows.len()),
        "invalid windows for {}",
        template.id
    );
    let id = template.id.clone();
    let variants = variants
        .into_iter()
        .map(|variant| {
            let spec = variant_spec(&template, fields, &variant);
            Variant {
                n: variant.n,
                history_bars: variant.history_bars,
                spec,
            }
        })
        .collect();
    let formula = Arc::new(Formula {
        id,
        fields,
        variants,
        evaluate: Box::new(evaluate),
    });
    factors.extend((0..formula.variants.len()).map(|variant| {
        Box::new(Output {
            formula: Arc::clone(&formula),
            variant,
        }) as Box<dyn Factor>
    }));
}

impl Factor for Output {
    fn spec(&self) -> FactorSpec {
        self.formula.variants[self.variant].spec.clone()
    }

    fn compute_provider_key(&self) -> String {
        format!("future-minute-formula-{}", self.formula.id)
    }

    fn can_split_provider_batch(&self) -> bool {
        true
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.compute_many(&[self.spec().id], context, data)?
            .pop()
            .ok_or_else(|| err("missing futures formula output"))
    }

    fn compute_many(
        &self,
        requested_ids: &[String],
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        let selected: Vec<_> = self
            .formula
            .variants
            .iter()
            .filter(|variant| requested_ids.contains(&variant.spec.id))
            .collect();
        let Some(history_bars) = selected.iter().map(|variant| variant.history_bars).max() else {
            return Ok(Vec::new());
        };
        let windows: Vec<_> = selected.iter().map(|variant| variant.n).collect();
        let specs: Vec<_> = selected
            .iter()
            .map(|variant| variant.spec.clone())
            .collect();
        compute_future_minute_many(
            &specs,
            context,
            data,
            self.formula.fields,
            history_bars,
            |inputs| (self.formula.evaluate)(inputs, &windows),
        )
    }
}

/// A set of formulas with identical inputs and history, evaluated together
/// for each window. The scheduler may split the requested columns into batches.
pub(super) struct Panel {
    pub first_id: usize,
    pub tag: &'static str,
    pub alias_prefix: &'static str,
    pub fields: &'static [FutureMinuteField],
    pub formulas: &'static [(&'static str, &'static str)],
    pub variant: fn(usize) -> WindowVariant,
    pub evaluate: fn(&[Vec<Option<f64>>], usize, &[usize]) -> Vec<Vec<Option<f64>>>,
}

struct PanelOutput {
    panel: &'static Panel,
    history: usize,
    n: usize,
    specs: Arc<Vec<FactorSpec>>,
    kind: usize,
}

pub(super) fn register_panel(factors: &mut Vec<Box<dyn Factor>>, panel: &'static Panel) {
    use crate::core::{AssetClass, Frequency};
    for n in WINDOWS {
        let variant = (panel.variant)(n);
        let specs = Arc::new(
            panel
                .formulas
                .iter()
                .enumerate()
                .map(|(kind, &(alias, description))| {
                    let id = format!("yq_{:03}", panel.first_id + kind);
                    let template = FactorSpec {
                        name: id.clone(),
                        id,
                        aliases: vec![format!("{}_{alias}", panel.alias_prefix)],
                        asset_class: AssetClass::Future,
                        frequency: Frequency::Minute1,
                        version: "0.1.0".into(),
                        tags: vec![panel.tag.into()],
                        description: description.into(),
                        dependencies: Vec::new(),
                        intraday_raw_dependencies: Vec::new(),
                        lookback: Lookback::default(),
                    };
                    variant_spec(&template, panel.fields, &variant)
                })
                .collect::<Vec<_>>(),
        );
        for kind in 0..specs.len() {
            factors.push(Box::new(PanelOutput {
                panel,
                history: variant.history_bars,
                n,
                specs: specs.clone(),
                kind,
            }));
        }
    }
}

impl Factor for PanelOutput {
    fn spec(&self) -> FactorSpec {
        self.specs[self.kind].clone()
    }

    fn compute_provider_key(&self) -> String {
        format!("future-{}-{}", self.panel.tag, self.n)
    }
    fn can_split_provider_batch(&self) -> bool {
        true
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.compute_many(&[self.spec().id], context, data)?
            .pop()
            .ok_or_else(|| err("missing panel output"))
    }

    fn compute_many(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        let kinds = ids
            .iter()
            .map(|id| {
                self.specs
                    .iter()
                    .position(|s| &s.id == id)
                    .ok_or_else(|| err(format!("unknown panel output {id}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let specs: Vec<_> = kinds.iter().map(|&k| self.specs[k].clone()).collect();
        compute_future_minute_many(
            &specs,
            context,
            data,
            self.panel.fields,
            self.history,
            |inputs| (self.panel.evaluate)(inputs, self.n, &kinds),
        )
    }
}
