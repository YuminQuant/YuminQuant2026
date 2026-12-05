use crate::factor::common::hazq_nonlinear::Output;
use crate::factor::Factor;

pub fn create() -> Box<dyn Factor> {
    Box::new(Output::ParentComprehensive)
}
