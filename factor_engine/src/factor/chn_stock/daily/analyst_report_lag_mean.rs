use crate::factor::common::hazq_analyst_report_lag::{AnalystReportLag, Output};
use crate::factor::Factor;

pub fn create() -> Box<dyn Factor> {
    Box::new(AnalystReportLag(Output::Mean))
}
