use super::hczq_triplebarrier::HczqTripleBarrier;
use crate::label::Label;

pub fn create() -> Box<dyn Label> {
    Box::new(HczqTripleBarrier { horizon: 20 })
}
