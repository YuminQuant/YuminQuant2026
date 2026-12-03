use crate::factor::Factor;
use crate::factor::common::hazq_return_volatility::ReturnVolatility;

pub fn create() -> Box<dyn Factor> {
    Box::new(ReturnVolatility::Concurrent)
}
