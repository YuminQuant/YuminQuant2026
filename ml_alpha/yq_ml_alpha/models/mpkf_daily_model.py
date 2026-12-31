"""Five independent information filters on non-overlapping VWAP return phases."""
import math

from yq_ml_alpha.models.online_calibration import CalibratedTransformer


class MpkfDailyModel(CalibratedTransformer):
    recursive = True

    @staticmethod
    def final_head(torch, nn, params):
        class Noise(nn.Module):
            def __init__(self):
                super().__init__()
                self.persistence = nn.Parameter(torch.zeros(()))
                self.log_q = nn.Parameter(torch.zeros(()))
                self.log_r = nn.Parameter(torch.tensor(math.log(params["initial_observation_noise"])))
                self.modulation = nn.Linear(8, params["hidden_size"] + 1, bias=False)
                nn.init.zeros_(self.modulation.weight)

            def forward(self, state):
                z = self.modulation(state)
                return self.log_q + z[:-1], self.log_r + z[-1]

        return Noise()

    def initialize(self, engine, data, anchors):
        """Initialize daily persistence and process noise from disjoint training returns."""
        t, net = engine.torch, engine.net
        p = engine.p
        if p["phases"] != engine.lag - 1 or p["query_days"] > p["bptt_days"]:
            raise ValueError("invalid MPKF phase count or query length")
        net.eval()
        with t.no_grad():
            estimates = {}
            for i in anchors:
                if len(data[i].rows):
                    gram, rhs = engine.information(data[i], engine.encode(data[i].x[data[i].rows]))
                    estimates[i] = t.linalg.solve(gram + net.log_ridge.exp() * engine.eye, rhs)
            pairs = [(estimates[i - p["phases"]], v) for i, v in estimates.items() if i - p["phases"] in estimates]
            if not pairs:
                raise ValueError("no disjoint observations for MPKF initialization")
            prev, cur = [t.stack(v) for v in zip(*pairs)]
            rho = ((prev * cur).sum() / prev.square().sum().clamp_min(1e-12)).clamp(.001, .999)
            net.head.persistence.copy_(t.logit(rho.pow(1 / p["phases"])))
            net.head.log_q.copy_((cur - rho * prev).square().mean().clamp_min(1e-8).log())

    @staticmethod
    def update(engine, states, s, observation, market):
        t, eye, head = engine.torch, engine.eye, engine.net.head
        k = s % engine.p["phases"]
        if k in states:
            last, mean, cov = states[k]
        else:
            last, mean, cov = s - engine.p["phases"], eye[0] * 0, engine.p["initial_covariance"] * eye
        a = head.persistence.sigmoid().pow(s - last)
        log_q, log_r = head(market)
        prior = a * mean
        variance = a.square() * cov + log_q.exp().diag()
        gram, rhs = observation
        precision = t.linalg.solve(variance, eye) + gram / log_r.exp()
        posterior = t.linalg.solve(precision, eye)
        posterior = (posterior + posterior.T) / 2
        updated = prior + posterior @ (rhs - gram @ prior) / log_r.exp()
        states[k] = s, updated, posterior
        return log_q

    @staticmethod
    def offset(engine, states, date):
        a = engine.net.head.persistence.sigmoid()
        return engine.torch.stack([a.pow(date - s) * mean for s, mean, _ in states.values()]).mean(0)

    def episode(self, engine, data, end):
        p = engine.p
        start = end - p["episode_days"] + 1
        last = end - engine.lag
        boundary = last - p["bptt_days"] + 1
        states = {}
        with engine.torch.no_grad():
            warm = engine.support(range(start, boundary))
            for s, obs in warm.items():
                self.update(engine, states, s, obs, engine.market[s - engine.origin])
        # No gradient crosses the warm-up boundary. Score each query immediately
        # after its own last eligible observation, never with the final state.
        observations = engine.support(range(boundary, last + 1))
        losses, noise = [], []
        for s, obs in observations.items():
            noise.append(self.update(engine, states, s, obs, engine.market[s - engine.origin]))
            i = s + engine.lag
            if i > end - p["query_days"]:
                losses.append(engine.objective(data[i], self.offset(engine, states, i)))
        smooth = engine.torch.stack(noise).diff(dim=0).square().sum() / (p["hidden_size"] * len(noise))
        return engine.torch.stack(losses).mean() + p["smooth_weight"] * smooth
