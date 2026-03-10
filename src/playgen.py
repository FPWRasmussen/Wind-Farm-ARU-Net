import numpy as np
from scipy.stats import truncnorm


class PLayGen:
    def __init__(
        self,
        layout_style=None,
        N_turbs=None,
        D=130.0,
        spacing=None,
        spacing_units="D",
        angle=None,
        angle_units="degrees",
        breaks=None,
        noise=None,
    ):
        super().__init__()
        self.layout_style = layout_style
        self.N_turbs = N_turbs
        self.spacing = spacing
        self.spacing_units = spacing_units
        self.angle = angle
        self.angle_units = angle_units
        self.breaks = breaks
        self.noise = noise
        self.D = D

    def __call__(self):
        if self.layout_style is None:
            style = np.random.choice(["cluster", "single string", "multiple string", "parallel string"])
        else:
            style = self.layout_style

        if style == "cluster":
            return self.random_cluster_layout()
        if style == "single string":
            return self.random_single_string_layout()
        if style == "multiple string":
            return self.random_multiple_string_layout()
        if style == "parallel string":
            return self.random_parallel_string_layout()
        raise AssertionError("Bad wind plant layout style.")

    def _truncated_lognormal_(self, a, b, mu, sigma, size=1):
        mu_norm = 0.5 * np.log(mu**4 / (mu**2 + sigma**2))
        sigma_norm = np.sqrt(np.log(sigma**2 / mu**2 + 1))
        a, b = (np.log(a) - mu_norm) / sigma_norm, (np.log(b) - mu_norm) / sigma_norm
        return np.exp(truncnorm.ppf(np.random.uniform(size=size), a, b, loc=mu_norm, scale=sigma_norm))

    def _interturbine_spacing_(self, x, y):
        distances = (
            (np.expand_dims(x, axis=0) - np.expand_dims(x, axis=1)) ** 2
            + (np.expand_dims(y, axis=0) - np.expand_dims(y, axis=1)) ** 2
            + np.diag(np.nan * np.ones((x.size,)))
        )
        d_turb = np.sqrt(np.nanmin(distances, axis=1))
        if self.spacing_units == "D":
            d_turb /= self.D
        return d_turb

    def _random_breaks_(self, N_turbs, N_breaks=None):
        if N_breaks is None:
            N_breaks = np.random.randint(int(np.sqrt(N_turbs))) if N_turbs >= 5 else 0
        if N_breaks > 0:
            return np.random.randint(low=1, high=int(np.sqrt(N_turbs)), size=N_breaks)
        return []

    def _distribute_turbines_(self, N_turbs, N_string):
        max_turbs = int(0.75 * N_turbs)
        N_turbs_per_string = 2 * np.ones((N_string,), dtype=int)
        while np.sum(N_turbs_per_string) < N_turbs:
            idx = np.random.randint(0, N_string)
            if N_turbs_per_string[idx] >= max_turbs:
                continue
            N_turbs_per_string[idx] += 1
        return np.flip(np.sort(N_turbs_per_string))

    def _generate_string_(self, N_turbs, R, theta, breaks, noise):
        break_idx = np.ones((N_turbs,), dtype=bool)
        for break_i in breaks:
            break_idx = np.insert(break_idx, np.random.randint(break_idx.size), np.zeros((break_i,), dtype=bool))
        N_turbs = break_idx.size
        noise = np.random.choice(a=noise * np.array([-0.01, 0.0, 0.01]), size=(10 * N_turbs,)).cumsum(0)[::10]
        noise -= noise[0]
        noise -= np.linspace(0, 1, noise.size) * noise[-1]
        x, y = np.linspace(-1.0, 1.0, N_turbs), np.ones((N_turbs,))
        phi = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        xy = R * (phi @ np.concatenate((x.reshape((1, N_turbs)), (noise * y).reshape((1, N_turbs))), axis=0))
        return xy[0, break_idx], xy[1, break_idx]

    def random_single_string_layout(self):
        N = int(round(self._truncated_lognormal_(25, 100, 50, 20)[0])) if self.N_turbs is None else self.N_turbs
        string_breaks = self._random_breaks_(N) if self.breaks is None else self.breaks
        if self.spacing is None:
            d_turb = self.D * np.random.uniform(low=2.5, high=7.0)
        else:
            d_turb = self.spacing if self.spacing_units == "m" else self.D * self.spacing
        if self.angle is None:
            theta = np.random.uniform(low=0.0, high=2.0 * np.pi)
        else:
            theta = self.angle if self.angle_units == "radians" else (np.pi / 180.0) * self.angle
        noise_level = np.random.uniform(low=0.25, high=0.5) if self.noise is None else self.noise
        R = 0.48 * d_turb * (N + np.sum(string_breaks))
        x, y = self._generate_string_(N, R, theta, string_breaks, noise_level)
        return np.concatenate((x.reshape((N, 1)) - np.mean(x), y.reshape((N, 1)) - np.mean(y)), axis=1)

    def random_multiple_string_layout(self):
        N = int(round(self._truncated_lognormal_(25, 200, 125, 50)[0])) if self.N_turbs is None else self.N_turbs
        N_string = int(np.random.normal(loc=np.sqrt(N), scale=1))
        N_string = 2 if N_string < 2 else N_string
        if self.spacing is None:
            d_turb = self.D * np.random.uniform(low=2.5, high=7.0)
        else:
            d_turb = self.spacing if self.spacing_units == "m" else self.D * self.spacing
        if self.angle is None:
            theta = np.random.uniform(low=0.0, high=2.0 * np.pi)
        else:
            theta = self.angle if self.angle_units == "radians" else (np.pi / 180.0) * self.angle
        N_per_string = self._distribute_turbines_(N, N_string)
        d_x = np.random.uniform(low=d_turb, high=8 * self.D)
        d_y = np.random.uniform(low=d_turb, high=8 * self.D)
        domain = 0.8 * np.sqrt(N) * np.sqrt(N_string) * np.array([[-d_x, d_x], [-d_y, d_y]])
        x, y, min_d_turb_by_str = np.zeros((0,)), np.zeros((0,)), []
        for N_i in N_per_string:
            count = 0
            string_breaks = self._random_breaks_(N_i) if self.breaks != [] else self.breaks
            noise_level = np.random.uniform(low=0.25, high=0.75) if self.noise is None else self.noise
            R = 0.46 * d_turb * (N_i + np.sum(string_breaks))
            theta_i = truncnorm.ppf(np.random.uniform(), -1.12, 1.12, loc=theta, scale=0.5)
            x_i, y_i = self._generate_string_(N_i, R, theta_i, string_breaks, noise_level)
            x_c = np.random.uniform(low=domain[0, 0] + R, high=domain[0, 1] - R)
            y_c = np.random.uniform(low=domain[1, 0] + R, high=domain[1, 1] - R)
            x_i_c, y_i_c = x_i + x_c, y_i + y_c
            min_d_turb_by_str.append(np.min(self._interturbine_spacing_(x_i, y_i)))
            d_turb_all = self._interturbine_spacing_(np.concatenate((x, x_i_c)), np.concatenate((y, y_i_c)))
            while x.size > 0 and any(d_turb_all < (np.min(min_d_turb_by_str) - 1e-6)):
                count += 1
                x_c = np.random.uniform(low=domain[0, 0] + R, high=domain[0, 1] - R)
                y_c = np.random.uniform(low=domain[1, 0] + R, high=domain[1, 1] - R)
                x_i_c, y_i_c = x_i + x_c, y_i + y_c
                d_turb_all = self._interturbine_spacing_(np.concatenate((x, x_i_c)), np.concatenate((y, y_i_c)))
                if count > 100:
                    d_x += self.D
                    d_y += self.D
                    domain = 0.8 * np.sqrt(N) * np.sqrt(N_string) * np.array([[-d_x, d_x], [-d_y, d_y]])
                    count = 0
            x, y = np.concatenate((x, x_i_c), axis=0), np.concatenate((y, y_i_c), axis=0)
        return np.concatenate((x.reshape((N, 1)) - np.mean(x), y.reshape((N, 1)) - np.mean(y)), axis=1)

    def random_parallel_string_layout(self):
        N = int(round(self._truncated_lognormal_(25, 200, 125, 50)[0])) if self.N_turbs is None else self.N_turbs
        N_string = int(np.random.normal(loc=np.sqrt(N) / 2.0, scale=1))
        N_string = 2 if N_string < 2 else N_string
        if self.spacing is None:
            d_turb = self.D * np.random.uniform(low=2.5, high=7.0)
        else:
            d_turb = self.spacing if self.spacing_units == "m" else self.D * self.spacing
        if self.angle is None:
            theta = np.random.uniform(low=0.0, high=2.0 * np.pi)
        else:
            theta = self.angle if self.angle_units == "radians" else (np.pi / 180.0) * self.angle
        N_per_string = self._distribute_turbines_(N, N_string)
        np.random.shuffle(N_per_string)
        if self.breaks == []:
            string_breaks = [[] for _ in N_per_string]
        else:
            string_breaks = [self._random_breaks_(N_i) for N_i in N_per_string]
        longest_string = int(np.max([N_i + np.sum(breaks_i) for N_i, breaks_i in zip(N_per_string, string_breaks)]))
        R = 0.48 * d_turb * longest_string
        offset_step = np.random.uniform(low=1.0, high=3.5)
        x, y = np.zeros((0,)), np.zeros((0,))
        for i, (N_i, breaks_i) in enumerate(zip(N_per_string, string_breaks)):
            noise_level = np.random.uniform(low=0.25, high=0.75) if self.noise is None else self.noise
            R_i = 0.48 * d_turb * (N_i + np.sum(breaks_i))
            x_i, y_i = self._generate_string_(N_i, R_i, 0.0, breaks_i, noise_level)
            x_i += np.random.uniform(low=R_i / 2 - R, high=R - R_i / 2)
            if i > 0:
                y_i -= np.max(y_i) + d_turb * (offset_step + abs(np.random.normal(loc=0, scale=0.5)))
            x, y = np.concatenate((x, x_i), axis=0), np.concatenate((y, y_i), axis=0)
            y -= np.min(y)
        phi = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        wind_plant = (phi @ np.concatenate((x.reshape((1, N)) - np.mean(x), y.reshape((1, N)) - np.mean(y)), axis=0)).T
        wind_plant[:, 0] -= np.mean(wind_plant[:, 0])
        wind_plant[:, 1] -= np.mean(wind_plant[:, 1])
        return wind_plant

    def random_cluster_layout(self):
        N = int(round(self._truncated_lognormal_(25, 200, 125, 50)[0])) if self.N_turbs is None else self.N_turbs
        N_extra = abs(int(np.random.normal(loc=np.sqrt(N), scale=np.sqrt(N))))
        if self.spacing is None:
            d_turb = self.D * np.random.uniform(low=2.5, high=7.0)
        else:
            d_turb = self.spacing if self.spacing_units == "m" else self.D * self.spacing
        d_turb_min, d_turb_max = 0.95 * d_turb, 1.05 * d_turb
        x, y = np.zeros((N + N_extra,)), np.zeros((N + N_extra,))
        for i in range(1, N + N_extra):
            count = 0
            idx = np.random.randint(0, i) if i % 3 == 1 else i
            alpha = np.random.uniform(0, 2 * np.pi)
            R = np.random.uniform(d_turb_min, d_turb_max)
            x_i, y_i = x[idx] + R * np.cos(alpha), y[idx] + R * np.sin(alpha)
            while np.min((x[:i] - x_i) ** 2 + (y[:i] - y_i) ** 2) < d_turb_min**2:
                alpha = np.random.uniform(0, 2 * np.pi)
                R = np.random.uniform(d_turb_min, d_turb_max)
                x_i, y_i = x[idx] + R * np.cos(alpha), y[idx] + R * np.sin(alpha)
                count += 1
                if count > 10:
                    idx = np.random.randint(0, i)
            x[i], y[i] = x_i, y_i
        if N_extra > 0:
            idx_keep = np.random.permutation(N + N_extra)[:N]
            x, y = x[idx_keep], y[idx_keep]
        return np.concatenate((x.reshape((N, 1)) - np.mean(x), y.reshape((N, 1)) - np.mean(y)), axis=1)
