use crate::factor::common::gdzq_momentum_spring::Output;
use crate::factor::Factor;

pub fn create() -> Box<dyn Factor> {
    Box::new(Output::Morning)
}
