const JACOBI_TOL: f64 = 1e-12;
const JACOBI_MAX_ITER: usize = 20_000;

#[derive(Clone)]
pub(crate) struct EigenPair {
    pub(crate) value: f64,
    pub(crate) vector: Vec<f64>,
}

pub(crate) fn jacobi_eigen_symmetric(mut matrix: Vec<f64>, dim: usize) -> Vec<EigenPair> {
    let mut vectors = vec![0.0; dim * dim];
    for idx in 0..dim {
        vectors[idx * dim + idx] = 1.0;
    }

    for _ in 0..JACOBI_MAX_ITER {
        let Some((p, q, offdiag)) = largest_offdiag(&matrix, dim) else {
            break;
        };
        if offdiag < JACOBI_TOL {
            break;
        }
        let app = matrix[p * dim + p];
        let aqq = matrix[q * dim + q];
        let apq = matrix[p * dim + q];
        let theta = 0.5 * (2.0 * apq).atan2(aqq - app);
        let c = theta.cos();
        let s = theta.sin();

        for k in 0..dim {
            if k == p || k == q {
                continue;
            }
            let akp = matrix[k * dim + p];
            let akq = matrix[k * dim + q];
            let new_kp = c * akp - s * akq;
            let new_kq = s * akp + c * akq;
            matrix[k * dim + p] = new_kp;
            matrix[p * dim + k] = new_kp;
            matrix[k * dim + q] = new_kq;
            matrix[q * dim + k] = new_kq;
        }

        matrix[p * dim + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        matrix[q * dim + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        matrix[p * dim + q] = 0.0;
        matrix[q * dim + p] = 0.0;

        for k in 0..dim {
            let vip = vectors[k * dim + p];
            let viq = vectors[k * dim + q];
            vectors[k * dim + p] = c * vip - s * viq;
            vectors[k * dim + q] = s * vip + c * viq;
        }
    }

    let mut output = (0..dim)
        .map(|idx| EigenPair {
            value: matrix[idx * dim + idx],
            vector: (0..dim).map(|row| vectors[row * dim + idx]).collect(),
        })
        .collect::<Vec<_>>();
    output.sort_by(|left, right| right.value.total_cmp(&left.value));
    output
}

fn largest_offdiag(matrix: &[f64], dim: usize) -> Option<(usize, usize, f64)> {
    let mut best = None;
    let mut best_abs = 0.0;
    for left in 0..dim {
        for right in left + 1..dim {
            let value = matrix[left * dim + right].abs();
            if value > best_abs {
                best_abs = value;
                best = Some((left, right, value));
            }
        }
    }
    best
}
