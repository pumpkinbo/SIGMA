import math
import torch
import torch.nn.functional as F
from scipy.special import erf, comb

class Mechanism:
    def __init__(self, eps, input_range, **kwargs):
        self.eps = eps
        self.alpha, self.beta = input_range

    def __call__(self, x):
        raise NotImplementedError

class Laplace(Mechanism):
    def __call__(self, x):
        d = x.size(1)
        sensitivity = (self.beta - self.alpha) * d
        scale = torch.ones_like(x) * (sensitivity / self.eps)
        out = torch.distributions.Laplace(x, scale).sample()

        return out

class MultiBit(Mechanism):
    def __init__(self, *args, m='best', **kwargs):
        super().__init__(*args, **kwargs)
        self.m = m

    def __call__(self, x):
        n, d = x.size()
        if self.m == 'best':
            m = int(max(1, min(d, math.floor(self.eps / 2.18))))
        elif self.m == 'max':
            m = d
        else:
            m = self.m

        BigS = torch.rand_like(x).topk(m, dim=1).indices
        s = torch.zeros_like(x, dtype=torch.bool).scatter(1, BigS, True)
        del BigS

        em = math.exp(self.eps / m)
        p = (x - self.alpha) / (self.beta - self.alpha)
        p = (p * (em - 1) + 1) / (em + 1)
        t = torch.bernoulli(p)
        x_star = s * (2 * t - 1)
        del p, t, s

        x_prime = d * (self.beta - self.alpha) / (2 * m)
        x_prime = x_prime * (em + 1) * x_star / (em - 1)
        x_prime = x_prime + (self.alpha + self.beta) / 2
        return x_prime

class OneBit(MultiBit):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, m='max', **kwargs)

class Gaussian(Mechanism):
    def __init__(self, *args, delta=1e-10, **kwargs):
        super().__init__(*args, **kwargs)
        self.delta = delta
        self.sigma = None
        self.sensitivity = None

    def __call__(self, x):
        len_interval = self.beta - self.alpha
        if torch.is_tensor(len_interval) and len(len_interval) > 1:
            self.sensitivity = torch.norm(len_interval, p=2)
        else:
            d = x.size(1)
            self.sensitivity = len_interval * math.sqrt(d)

        self.sigma = self.calibrate_gaussian_mechanism()
        out = torch.normal(mean=x, std=self.sigma)

        return out

    def calibrate_gaussian_mechanism(self):
        return self.sensitivity * math.sqrt(2 * math.log(1.25 / self.delta)) / self.eps

class AnalyticGaussian(Gaussian):
    def calibrate_gaussian_mechanism(self, tol=1.e-12):

        delta_thr = self._case_a(0.0)
        if self.delta == delta_thr:
            alpha = 1.0
        else:
            if self.delta > delta_thr:
                predicate_stop_DT = lambda s: self._case_a(s) >= self.delta
                function_s_to_delta = lambda s: self._case_a(s)
                predicate_left_BS = lambda s: function_s_to_delta(s) > self.delta
                function_s_to_alpha = lambda s: math.sqrt(1.0 + s / 2.0) - math.sqrt(s / 2.0)
            else:
                predicate_stop_DT = lambda s: self._case_b(s) <= self.delta
                function_s_to_delta = lambda s: self._case_b(s)
                predicate_left_BS = lambda s: function_s_to_delta(s) < self.delta
                function_s_to_alpha = lambda s: math.sqrt(1.0 + s / 2.0) + math.sqrt(s / 2.0)
            predicate_stop_BS = lambda s: abs(function_s_to_delta(s) - self.delta) <= tol
            s_inf, s_sup = self._doubling_trick(predicate_stop_DT, 0.0, 1.0)
            s_final = self._binary_search(predicate_stop_BS, predicate_left_BS, s_inf, s_sup)
            alpha = function_s_to_alpha(s_final)
        sigma = alpha * self.sensitivity / math.sqrt(2.0 * self.eps)
        return sigma

    @staticmethod
    def _phi(t):
        return 0.5 * (1.0 + erf(t / math.sqrt(2.0)))

    def _case_a(self, s):
        return self._phi(math.sqrt(self.eps * s)) - math.exp(self.eps) * self._phi(-math.sqrt(self.eps * (s + 2.0)))

    def _case_b(self, s):
        return self._phi(-math.sqrt(self.eps * s)) - math.exp(self.eps) * self._phi(-math.sqrt(self.eps * (s + 2.0)))

    @staticmethod
    def _doubling_trick(predicate_stop, s_inf, s_sup):
        while not predicate_stop(s_sup):
            s_inf = s_sup
            s_sup = 2.0 * s_inf
        return s_inf, s_sup

    @staticmethod
    def _binary_search(predicate_stop, predicate_left, s_inf, s_sup):
        s_mid = s_inf + (s_sup - s_inf) / 2.0
        while not predicate_stop(s_mid):
            if predicate_left(s_mid):
                s_sup = s_mid
            else:
                s_inf = s_mid
            s_mid = s_inf + (s_sup - s_inf) / 2.0
        return s_mid

class PiecewiseMechanism(Mechanism):
    def __init__(self, *args, m='best', **kwargs):
        super().__init__(*args, **kwargs)
        self.m = m
        if not (math.isclose(self.alpha, -1.0) and math.isclose(self.beta, 1.0)):
            raise ValueError("PiecewiseMechanism 假设 input_range 必须是 (-1, 1). "
                             f"但收到了 ({self.alpha}, {self.beta})。")

    def __call__(self, x):
        n, d = x.size()
        minor = 1e-10

        if self.m == 'best':
            m = int(max(1, min(d, math.floor(self.eps / 2.5))))
        elif self.m == 'max':
            m = d
        else:
            m = self.m

        print('m: ', m)

        eps_m = self.eps / m
        e_eps = math.exp(eps_m)

        z = math.exp(eps_m / 2)
        C = (z + 1) / (z - 1)

        print("max value: ", 0 - C * d)

        t = x

        L = (C + 1) / 2 * t - (C - 1) / 2
        R = L + C -1

        x_star = torch.zeros_like(x)

        if math.isinf(z):
            x_star = t
        else:
            p = (e_eps - z) / (2 * z + 2)
            p_h = (p - p / e_eps) * (C + minor - 1)

            rnd_prob = torch.rand_like(x)

            is_high = (rnd_prob < p_h)
            is_low = ~is_high

            val_high = (torch.rand_like(x) * (R - L)) + L
            val_low = (torch.rand_like(x) * (2 * C)) - C

            x_star[is_high] = val_high[is_high]
            x_star[is_low] = val_low[is_low]

        BigS = torch.rand_like(x).topk(m, dim=1).indices
        s = torch.zeros_like(x, dtype=torch.bool).scatter(1, BigS, True)

        t_prime = (d / m) * (s * x_star)

        return t_prime

class DuchiMultidimensional(Mechanism):

    def __init__(self, eps, input_range, **kwargs):
        super().__init__(eps, input_range, **kwargs)
        if not (math.isclose(self.alpha, -1.0) and math.isclose(self.beta, 1.0)):
            raise ValueError("DuchiMultidimensional (SR) 假设 input_range 必须是 [-1, 1].")
        self.B = None

    def _log_comb(self, n, k):

        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    def _calculate_C_d(self, d):

        if d % 2 != 0:

            k = (d - 1) // 2

            log_cd = (d - 1) * math.log(2) - self._log_comb(d - 1, k)
            return math.exp(log_cd)
        else:

            k = d // 2

            log_term = (d - 1) * math.log(2) - self._log_comb(d - 1, k)
            return math.exp(log_term) + 1

    def _calculate_B(self, d):
        if math.isinf(self.eps):
            return 1.0

        B_factor = (math.exp(self.eps) + 1) / (math.exp(self.eps) - 1)
        C_d = self._calculate_C_d(d)

        B_val = B_factor * C_d
        return B_val

    def __call__(self, x):
        n, d = x.size()
        self.B = self._calculate_B(d)

        prob_v_eq_1 = 0.5 + 0.5 * x
        v = (2 * torch.bernoulli(prob_v_eq_1) - 1).to(x.device)

        prob_u_eq_1 = math.exp(self.eps) / (math.exp(self.eps) + 1)
        u = torch.bernoulli(torch.full((n, 1), prob_u_eq_1, device=x.device)).bool()

        r = (2 * torch.bernoulli(torch.full_like(x, 0.5)) - 1) * self.B

        inner_product = torch.sum(r * v, dim=1, keepdim=True)

        is_t_plus = (inner_product >= 0)

        t_star_plus_candidate = torch.where(is_t_plus, r, -r)
        t_star_minus_candidate = torch.where(is_t_plus, -r, r)

        t_star = torch.where(u, t_star_plus_candidate, t_star_minus_candidate)

        return t_star

class RandomizedResopnse:
    def __init__(self, eps, d):
        self.d = d
        self.q = 1.0 / (math.exp(eps) + self.d - 1)
        self.p = self.q * math.exp(eps)

    def __call__(self, y):
        pr = y * self.p + (1 - y) * self.q
        out = torch.multinomial(pr, num_samples=1)
        return F.one_hot(out.squeeze(), num_classes=self.d)

supported_feature_mechanisms = {
    'mbm': MultiBit,
    '1bm': OneBit,
    'lpm': Laplace,
    'agm': AnalyticGaussian,
    'pm': PiecewiseMechanism,
    'sr': DuchiMultidimensional,
}
