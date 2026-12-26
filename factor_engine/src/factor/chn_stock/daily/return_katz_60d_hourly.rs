use crate::factor::common::xnzq_hourly_network::HourlyNetwork;
use crate::factor::Factor;

pub fn create() -> Box<dyn Factor> {
    Box::new(HourlyNetwork::Katz)
}
