use crate::factor::Factor;
use crate::factor::common::hazq_turnover_acceleration::TurnoverAcceleration;

pub fn create() -> Box<dyn Factor> {
    Box::new(TurnoverAcceleration::HighAmplitude)
}
