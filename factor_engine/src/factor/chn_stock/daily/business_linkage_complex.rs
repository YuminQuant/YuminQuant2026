use crate::factor::common::business_similarity::Output;
use crate::factor::Factor;

pub fn create() -> Box<dyn Factor> {
    Box::new(Output::LinkageComplex)
}
