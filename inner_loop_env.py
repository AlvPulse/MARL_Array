"""
Phased-array inner-loop environment (Gym/PettingZoo-style) — HPBW + modular weights/config

File: inner_loop_phased_array_env.py

This update adds HPBW computation and integrates a modular, user-configurable
reward weighting scheme and other tunable parameters into the class
signature instead of scattering magic numbers around the code.

Highlights
---------
- New HPBW computation (azimuth and elevation) returned in `metrics` and used
  in reward computation. HPBW is reported as `hpbw_az_deg`, `hpbw_el_deg` and
  `hpbw_deg` (we use the max of the two as the scalar beamwidth metric).
- Reward terms and all tuning knobs are now dataclass fields so you can set
  them when creating the environment:
    - `reward_w_main_db`, `reward_w_sll_db`, `reward_w_beam_err`, `reward_w_hpbw`, `reward_w_rl`
    - `az_min/az_max/az_step`, `el_min/el_max/el_step` define default scanning grids
    - `sll_halfwidth_deg`, `exclusion_deg` for SLL search behavior
    - `render_vmin`, `render_vmax` for plotting
- Added helper `set_reward_weights(...)` to change reward weights at runtime.
- Refactored `step()` and `evaluate_metrics()` to use instance-level tunables
  rather than hard-coded values.

Notes on reward design
----------------------
The default reward is a linear combination of interpretable terms (all units
are explicit):

    reward = w_main_db * main_db
           + w_sll_db * sll_db_rel
           - w_beam_err * beam_err_deg
           - w_hpbw * hpbw_deg
           - w_rl * mean_rl_penalty

You can tune these weights at env creation or later by calling
`env.set_reward_weights(...)`. I chose to work in dB for main and SLL, and in
degrees for the error and HPBW, so you should scale weights accordingly.

"""

from dataclasses import dataclass
import numpy as np
import math
from typing import Optional, Dict, Any, Tuple, List
import copy

try:
    import gym
    from gym import spaces
except Exception:
    gym = None
    spaces = None

import matplotlib.pyplot as plt


# ----------------------------- Utility helpers -----------------------------

def db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-12))


def deg2rad(x):
    return np.deg2rad(x)


def az_el_to_unit(az_deg: float, el_deg: float) -> np.ndarray:
    az = deg2rad(az_deg)
    el = deg2rad(el_deg)
    u = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)
    return u


def angular_separation_deg(az1: float, el1: float, az2: float, el2: float) -> float:
    u1 = az_el_to_unit(az1, el1)
    u2 = az_el_to_unit(az2, el2)
    cosang = np.dot(u1, u2) / (np.linalg.norm(u1) * np.linalg.norm(u2))
    cosang = np.clip(cosang, -1.0, 1.0)
    ang = math.degrees(math.acos(cosang))
    return ang


def _az_window_mask(azs: np.ndarray, target_az: float, halfwidth: float = 90.0) -> np.ndarray:
    diff = ((azs - target_az + 180.0) % 360.0) - 180.0
    return np.abs(diff) <= halfwidth


def _local_maxima_2d(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return np.zeros_like(arr, dtype=bool)
    pad = np.pad(arr, pad_width=1, mode='constant', constant_values=-np.inf)
    center = pad[1:-1, 1:-1]
    neighbors = [pad[0:-2, 0:-2], pad[0:-2, 1:-1], pad[0:-2, 2:],
                 pad[1:-1, 0:-2],                  pad[1:-1, 2:],
                 pad[2:,   0:-2], pad[2:,   1:-1], pad[2:,   2:]]
    is_max = np.ones_like(center, dtype=bool)
    for nb in neighbors:
        is_max &= (center > nb)
    return is_max


# ----------------------------- Main Env Class -------------------------------

@dataclass
class PhasedArrayInnerEnv:
    # geometry
    nx: int = 8
    ny: int = 8
    dx: float = 0.5
    dy: float = 0.5
    wavelength: float = 1.0

    # phase/voltage
    bits: Optional[int] = 6
    voltage_clip: Tuple[float, float] = (-1.0, 1.0)

    # scanning grid defaults (used if azs/els are not provided to step)
    az_min: float = -180.0
    az_max: float = 180.0
    az_step: float = 1.0
    el_min: float = 0.0
    el_max: float = 90.0
    el_step: float = 1.0

    # SLL config
    sll_halfwidth_deg: float = 90.0
    exclusion_deg: float = 5.0

    # rendering
    render_vmin: float = -50.0
    render_vmax: float = 0.0

    # reward weights (tunable)
    reward_w_main_db: float = 1.0
    reward_w_sll_db: float = 0.5
    reward_w_beam_err: float = 0.1
    reward_w_hpbw: float = 0.05
    reward_w_rl: float = 0.01

    seed: Optional[int] = None
    neighbor_radius: int = 1

    def __post_init__(self):
        xs = (np.arange(self.nx) - (self.nx - 1) / 2.0) * self.dx
        ys = (np.arange(self.ny) - (self.ny - 1) / 2.0) * self.dy
        X, Y = np.meshgrid(xs, ys, indexing='xy')
        self.pos = np.stack([X.ravel(), Y.ravel()], axis=1)  # (N,2)
        self.N = int(self.nx * self.ny)
        self.k = 2.0 * np.pi / self.wavelength

        # runtime state
        self.mask = np.ones(self.N, dtype=bool)
        self.last_voltage = np.zeros(self.N, dtype=float)
        self.last_phase = np.zeros(self.N, dtype=float)
        self.target_az_deg = 0.0
        self.target_el_deg = 0.0
        self.use_analytic_steering = True

        self.rng = np.random.default_rng(self.seed)

        if spaces is not None:
            self.action_space = spaces.Box(low=np.array([self.voltage_clip[0]] * self.N, dtype=np.float32),
                                           high=np.array([self.voltage_clip[1]] * self.N, dtype=np.float32),
                                           dtype=np.float32)
            obs_spaces = {
                'mask': spaces.Box(low=0, high=1, shape=(self.N,), dtype=np.int8),
                'last_voltage': spaces.Box(low=self.voltage_clip[0], high=self.voltage_clip[1], shape=(self.N,), dtype=np.float32),
                'last_phase': spaces.Box(low=-np.pi, high=np.pi, shape=(self.N,), dtype=np.float32),
                'local_rl': spaces.Box(low=-100.0, high=100.0, shape=(self.N,), dtype=np.float32),
                'target_az_el': spaces.Box(low=np.array([-180.0, -90.0]), high=np.array([180.0, 90.0]), shape=(2,), dtype=np.float32)
            }
            self.observation_space = spaces.Dict(obs_spaces)
        else:
            self.action_space = None
            self.observation_space = None

    # ------------------------- voltage -> phase mapping ------------------------
    def voltage_to_phase(self, voltages: np.ndarray) -> np.ndarray:
        v = np.clip(voltages, self.voltage_clip[0], self.voltage_clip[1])
        phases = v * np.pi
        return phases

    def quantize_phases(self, phases: np.ndarray, bits: Optional[int]) -> np.ndarray:
        if bits is None:
            return phases
        levels = 2 ** bits
        scaled = (phases + np.pi) / (2.0 * np.pi)
        q = np.round(scaled * (levels - 1)) / (levels - 1)
        phases_q = q * (2.0 * np.pi) - np.pi
        return phases_q

    # ------------------------------- return loss --------------------------------
    def simple_return_loss(self, phase: float) -> float:
        phi0 = 0.0
        base_db = -20.0
        alpha = 3.0
        rl_db = base_db - alpha * np.cos(phase - phi0)
        penalty = -rl_db
        return float(penalty)

    # ------------------------------- steering rule -------------------------------
    def analytic_linear_phase(self, target_az_deg: float, target_el_deg: float) -> np.ndarray:
        az = deg2rad(target_az_deg)
        el = deg2rad(target_el_deg)
        ux = math.cos(el) * math.cos(az)
        uy = math.cos(el) * math.sin(az)
        phases = -self.k * (self.pos[:, 0] * ux + self.pos[:, 1] * uy)
        phases = (phases + np.pi) % (2.0 * np.pi) - np.pi
        return phases

    # ------------------------------- array factor (memory-friendly) --------------------------------
    def _compute_AF_incremental(self, phases: np.ndarray, mask: np.ndarray, azs_deg: np.ndarray, els_deg: np.ndarray) -> np.ndarray:
        azs = deg2rad(np.array(azs_deg))
        els = deg2rad(np.array(els_deg))
        NAz = len(azs); NEl = len(els)
        AF = np.zeros((NEl, NAz), dtype=np.complex128)
        excit = mask.astype(float) * np.exp(1j * phases)
        for i in range(self.N):
            if not mask[i]:
                continue
            x_i = self.pos[i, 0]; y_i = self.pos[i, 1]
            for j_el, el in enumerate(els):
                ux = np.cos(el) * np.cos(azs)
                uy = np.cos(el) * np.sin(azs)
                steering_row = np.exp(1j * self.k * (x_i * ux + y_i * uy))
                AF[j_el, :] += excit[i] * steering_row
        return AF

    # ------------------------------- HPBW computation --------------------------------
    def _compute_hpbw_from_pattern(self, pattern2d_norm: np.ndarray, azs_deg: np.ndarray, els_deg: np.ndarray) -> Dict[str, float]:
        # pattern2d_norm: normalized linear power (not dB)
        pat_db = db(pattern2d_norm)
        # global peak indices
        peak_idx_global = np.unravel_index(np.argmax(pattern2d_norm), pattern2d_norm.shape)
        peak_el_idx, peak_az_idx = int(peak_idx_global[0]), int(peak_idx_global[1])

        # AZ cut at peak elevation
        azs = np.array(azs_deg)
        els = np.array(els_deg)
        cut_az_db = pat_db[peak_el_idx, :]
        main_db = cut_az_db[peak_az_idx]
        thr = main_db - 3.0
        # find contiguous region around peak where cut >= thr
        # move left
        left = peak_az_idx
        while True:
            left_prev = (left - 1) % len(azs)
            if cut_az_db[left_prev] >= thr and left_prev != peak_az_idx:
                left = left_prev
            else:
                break
        # move right
        right = peak_az_idx
        while True:
            right_next = (right + 1) % len(azs)
            if cut_az_db[right_next] >= thr and right_next != peak_az_idx:
                right = right_next
            else:
                break
        # compute width carefully handling wrap-around
        if right >= left:
            hpbw_az = azs[right] - azs[left]
        else:
            # wrap-around
            hpbw_az = (azs[-1] - azs[left]) + (azs[right] - azs[0])

        # EL cut at peak azimuth
        cut_el_db = pat_db[:, peak_az_idx]
        main_db_el = cut_el_db[peak_el_idx]
        thr_el = main_db_el - 3.0
        top = peak_el_idx
        while top - 1 >= 0 and cut_el_db[top - 1] >= thr_el:
            top -= 1
        bot = peak_el_idx
        while bot + 1 < len(els) and cut_el_db[bot + 1] >= thr_el:
            bot += 1
        hpbw_el = els[bot] - els[top]

        # scalar HPBW: use the max of az/el widths (conservative)
        hpbw_deg = max(hpbw_az, hpbw_el)

        return {
            'hpbw_az_deg': float(hpbw_az),
            'hpbw_el_deg': float(hpbw_el),
            'hpbw_deg': float(hpbw_deg),
            'peak_indices': (peak_el_idx, peak_az_idx)
        }

    # ------------------------------- evaluation (normalized & insertion loss) ----------------------------------
    def evaluate_metrics(self, phases: np.ndarray, mask: np.ndarray,
                         azs_deg: np.ndarray, els_deg: np.ndarray,
                         target_az_deg: Optional[float] = None, target_el_deg: Optional[float] = None,
                         quant_bits: Optional[int] = None, compute_insertion_loss: bool = True) -> Dict[str, Any]:
        phases_eval = np.array(phases)
        if quant_bits is not None:
            phases_eval = self.quantize_phases(phases_eval, quant_bits)

        azs = np.array(azs_deg); els = np.array(els_deg)
        AF = self._compute_AF_incremental(phases_eval, mask, azs_deg, els_deg)  # complex AF total

        n_active = int(np.sum(mask))
        denom_total = max(1, n_active)
        AF_norm = AF / denom_total
        pattern2d_norm = np.abs(AF_norm) ** 2

        if target_az_deg is None:
            target_az_deg = azs_deg[len(azs_deg) // 2]
        if target_el_deg is None:
            target_el_deg = els_deg[len(els_deg) // 2]

        idx_az = int(np.argmin(np.abs(azs - target_az_deg)))
        idx_el = int(np.argmin(np.abs(els - target_el_deg)))
        main_gain = float(pattern2d_norm[idx_el, idx_az])

        # SLL search region
        az_grid, el_grid = np.meshgrid(azs_deg, els_deg)
        ang_sep = np.vectorize(angular_separation_deg)(az_grid, el_grid, target_az_deg * np.ones_like(az_grid), target_el_deg * np.ones_like(el_grid))
        az_mask = _az_window_mask(az_grid, target_az_deg, halfwidth=self.sll_halfwidth_deg)
        exclusion_mask = ang_sep <= self.exclusion_deg
        search_mask = (~exclusion_mask) & (az_mask)

        sll_peak = 0.0
        sll_peak_idx = None
        if np.any(search_mask):
            local_max_mask = _local_maxima_2d(pattern2d_norm)
            candidate_mask = local_max_mask & search_mask
            if np.any(candidate_mask):
                sll_peak = float(np.max(pattern2d_norm[candidate_mask]))
                rel_idx = np.argmax(pattern2d_norm * candidate_mask)
                peak_idx = np.unravel_index(rel_idx, pattern2d_norm.shape)
                sll_peak_idx = (int(peak_idx[0]), int(peak_idx[1]))
            else:
                sll_peak = float(np.max(pattern2d_norm[search_mask]))
                rel_idx = np.argmax(pattern2d_norm * search_mask)
                peak_idx = np.unravel_index(rel_idx, pattern2d_norm.shape)
                sll_peak_idx = (int(peak_idx[0]), int(peak_idx[1]))
        else:
            sll_peak = 0.0
            sll_peak_idx = None

        if sll_peak <= 0.0:
            sll_db_rel = -999.0
        else:
            sll_db_rel = db(main_gain) - db(sll_peak)

        # peak location and beam-pointing error
        peak_idx_global = np.unravel_index(np.argmax(pattern2d_norm), pattern2d_norm.shape)
        peak_el_idx, peak_az_idx = peak_idx_global
        peak_az = azs_deg[peak_az_idx]; peak_el = els_deg[peak_el_idx]
        beampoint_error_deg = angular_separation_deg(target_az_deg, target_el_deg, peak_az, peak_el)

        # compute HPBW and add to metrics
        hpbw_info = self._compute_hpbw_from_pattern(pattern2d_norm, azs_deg, els_deg)

        insertion_loss_db = np.zeros(self.N)
        summed_ins_loss = np.zeros(self.N)
        if compute_insertion_loss:
            excit = mask.astype(float) * np.exp(1j * phases_eval)
            for i in range(self.N):
                if not mask[i]:
                    insertion_loss_db[i] = 0.0
                    summed_ins_loss[i] = 0.0
                    continue
                x_i = self.pos[i, 0]; y_i = self.pos[i, 1]
                contrib = np.zeros_like(AF)
                for j_el, el in enumerate(els):
                    ux = np.cos(el) * np.cos(azs)
                    uy = np.cos(el) * np.sin(azs)
                    steering_row = np.exp(1j * self.k * (x_i * ux + y_i * uy))
                    contrib[j_el, :] = excit[i] * steering_row
                AF_without = AF - contrib
                denom_without = max(1, n_active - 1)
                AF_without_norm = AF_without / denom_without
                pat_without_norm = np.abs(AF_without_norm) ** 2
                main_without = pat_without_norm[idx_el, idx_az]
                insertion_loss_db[i] = db(main_gain) - db(max(main_without, 1e-12))
                summed_ins_loss[i] = float(np.sum(pattern2d_norm - pat_without_norm))

        rl_penalties = np.array([self.simple_return_loss(phases_eval[i]) if mask[i] else 0.0 for i in range(self.N)])

        metrics = {
            'pattern2d_norm': pattern2d_norm,
            'AF_complex': AF,
            'azs_deg': azs.copy(),
            'els_deg': els.copy(),
            'main_gain': main_gain,
            'main_gain_db': db(main_gain),
            'sll_peak': sll_peak,
            'sll_db_rel': sll_db_rel,
            'sll_peak_idx': sll_peak_idx,
            'beampoint_error_deg': beampoint_error_deg,
            'insertion_loss_db': insertion_loss_db,
            'summed_insertion_loss': summed_ins_loss,
            'rl_penalties': rl_penalties,
            'n_active': int(mask.sum()),
            'peak_az_deg': float(peak_az),
            'peak_el_deg': float(peak_el),
            'hpbw_az_deg': hpbw_info['hpbw_az_deg'],
            'hpbw_el_deg': hpbw_info['hpbw_el_deg'],
            'hpbw_deg': hpbw_info['hpbw_deg'],
            'peak_indices': hpbw_info['peak_indices']
        }
        return metrics

    # ------------------------------- Gym API ------------------------------------
    def reset(self, mask: Optional[np.ndarray] = None,
              target_az_deg: float = 0.0, target_el_deg: float = 0.0,
              use_analytic_steering: bool = True) -> Dict[str, Any]:
        if mask is None:
            self.mask = np.ones(self.N, dtype=bool)
        else:
            assert len(mask) == self.N
            self.mask = mask.astype(bool).copy()
        self.target_az_deg = float(target_az_deg)
        self.target_el_deg = float(target_el_deg)
        self.use_analytic_steering = bool(use_analytic_steering)

        if self.use_analytic_steering:
            phases = self.analytic_linear_phase(self.target_az_deg, self.target_el_deg)
            self.last_phase = phases
            self.last_voltage = np.clip(self.last_phase / np.pi, self.voltage_clip[0], self.voltage_clip[1])
        else:
            self.last_voltage = np.zeros(self.N)
            self.last_phase = np.zeros(self.N)

        local_rl = np.array([self.simple_return_loss(self.last_phase[i]) if self.mask[i] else 0.0 for i in range(self.N)])

        obs = {
            'mask': self.mask.astype(np.int8),
            'last_voltage': self.last_voltage.copy(),
            'last_phase': self.last_phase.copy(),
            'local_rl': local_rl,
            'target_az_el': np.array([self.target_az_deg, self.target_el_deg], dtype=np.float32),
            'positions': self.pos.copy()
        }
        return obs

    def set_reward_weights(self, weights: Dict[str, float]):
        """Update reward weights at runtime. Keys accepted:
        'reward_w_main_db', 'reward_w_sll_db', 'reward_w_beam_err', 'reward_w_hpbw', 'reward_w_rl'
        """
        for k, v in weights.items():
            if hasattr(self, k):
                setattr(self, k, float(v))

    def step(self, action: np.ndarray, azs_deg: Optional[np.ndarray] = None, els_deg: Optional[np.ndarray] = None,
             quantize: bool = True, render: bool = False, compute_insertion_loss: bool = True) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        if azs_deg is None:
            azs_deg = np.arange(self.az_min, self.az_max + 1e-9, self.az_step)
        if els_deg is None:
            els_deg = np.arange(self.el_min, self.el_max + 1e-9, self.el_step)

        if self.use_analytic_steering:
            phases = self.analytic_linear_phase(self.target_az_deg, self.target_el_deg)
            voltages = np.clip(phases / np.pi, self.voltage_clip[0], self.voltage_clip[1])
        else:
            assert len(action) == self.N
            voltages = np.clip(np.array(action, dtype=float), self.voltage_clip[0], self.voltage_clip[1])
            phases = self.voltage_to_phase(voltages)

        quant_bits = self.bits if quantize else None
        phases_eval = self.quantize_phases(phases, quant_bits)

        metrics = self.evaluate_metrics(phases_eval, self.mask, azs_deg, els_deg,
                                        target_az_deg=self.target_az_deg, target_el_deg=self.target_el_deg,
                                        quant_bits=None, compute_insertion_loss=compute_insertion_loss)

        # compose reward using configured weights; convert main and SLL to dB
        main_db = float(metrics['main_gain_db'])
        sll_db_rel = float(metrics['sll_db_rel']) if metrics['sll_db_rel'] > -900 else -100.0
        beam_err = float(metrics['beampoint_error_deg'])
        hpbw = float(metrics['hpbw_deg'])
        rl_pen = float(np.mean(metrics['rl_penalties'][self.mask])) if self.mask.sum() > 0 else 0.0

        reward = (self.reward_w_main_db * main_db
                  + self.reward_w_sll_db * sll_db_rel
                  - self.reward_w_beam_err * beam_err
                  - self.reward_w_hpbw * hpbw
                  - self.reward_w_rl * rl_pen)

        self.last_voltage = voltages
        self.last_phase = phases_eval

        obs = {
            'mask': self.mask.astype(np.int8),
            'last_voltage': self.last_voltage.copy(),
            'last_phase': self.last_phase.copy(),
            'local_rl': np.array([self.simple_return_loss(self.last_phase[i]) if self.mask[i] else 0.0 for i in range(self.N)]),
            'target_az_el': np.array([self.target_az_deg, self.target_el_deg], dtype=np.float32),
            'positions': self.pos.copy()
        }

        info = metrics
        done = True

        if render:
            self.render_metrics(metrics)

        return obs, float(reward), done, info

    # ------------------------------- visualization --------------------------------
    def render_metrics(self, metrics: Dict[str, Any], cmap: str = 'viridis') -> None:
        pat_norm = metrics['pattern2d_norm']
        azs = metrics['azs_deg']; els = metrics['els_deg']
        pat_db = db(pat_norm)

        # reorder azimuth around target
        azs = np.array(azs)
        relative = ((azs - self.target_az_deg + 180.0) % 360.0) - 180.0
        azs_shifted = self.target_az_deg + relative
        order = np.argsort(relative)
        pat_db_ordered = pat_db[:, order]
        azs_ordered = azs_shifted[order]

        window_mask = np.abs(relative[order]) <= self.sll_halfwidth_deg
        if np.any(window_mask):
            cols = np.where(window_mask)[0]
            pat_crop = pat_db_ordered[:, cols]
            azs_crop = azs_ordered[cols]
        else:
            pat_crop = pat_db_ordered
            azs_crop = azs_ordered

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        im = axes[0].imshow(pat_crop, origin='lower', extent=[azs_crop[0], azs_crop[-1], els[0], els[-1]], aspect='auto', cmap=cmap, vmin=self.render_vmin, vmax=self.render_vmax)
        axes[0].set_title('2D Radiation pattern (dB, normalized) — cropped ±window around target az')
        axes[0].set_xlabel('Azimuth (deg)'); axes[0].set_ylabel('Elevation (deg)')
        fig.colorbar(im, ax=axes[0], label='Power (dB)')

        # az cut through nearest elevation index to target_el_deg
        idx_el = int(np.argmin(np.abs(els - self.target_el_deg)))
        cut_db_full = pat_db[idx_el, :]
        cut_db_ordered = cut_db_full[order]
        if np.any(window_mask):
            cut_db = cut_db_ordered[cols]
            az_plot = azs_crop
        else:
            cut_db = cut_db_ordered
            az_plot = azs_ordered

        axes[1].plot(az_plot, cut_db)
        axes[1].set_title(f'Az cut at el={els[idx_el]:.1f}°')
        axes[1].set_xlabel('Azimuth (deg)'); axes[1].set_ylabel('Power (dB)')
        axes[1].set_ylim(self.render_vmin, self.render_vmax)
        plt.tight_layout()

        n_active = metrics['n_active']
        main_db = float(metrics['main_gain_db'])
        sll_db_rel = float(metrics.get('sll_db_rel', float('nan')))
        ideal_coherent_db = 20.0 * math.log10(max(1, n_active))
        print(f"n_active={n_active}, main_gain(dB)={main_db:.2f}, SLL_rel(dB)={sll_db_rel:.2f}, HPBW(az,el)={(metrics['hpbw_az_deg'], metrics['hpbw_el_deg'])}, ideal_coherent_gain(dB)~{ideal_coherent_db:.2f}, beam_err_deg={metrics['beampoint_error_deg']:.2f}")
        plt.show()

    # ------------------------ helper for MARL frameworks ------------------------
    def get_agent_observations(self, include_neighbors: bool = False) -> Dict[int, np.ndarray]:
        az = deg2rad(self.target_az_deg)
        el = deg2rad(self.target_el_deg)
        cos_az, sin_az = math.cos(az), math.sin(az)
        cos_el, sin_el = math.cos(el), math.sin(el)
        obs = {}
        idx_grid = np.arange(self.N).reshape((self.ny, self.nx))
        for i in range(self.N):
            x, y = float(self.pos[i, 0]), float(self.pos[i, 1])
            base = [x, y, float(self.mask[i]), float(self.last_voltage[i]), float(self.last_phase[i]),
                    float(self.simple_return_loss(self.last_phase[i]) if self.mask[i] else 0.0),
                    cos_az, sin_az, cos_el, sin_el]
            if include_neighbors:
                r = self.neighbor_radius
                coords = np.argwhere(idx_grid == i)[0]
                gy, gx = int(coords[0]), int(coords[1])
                xmin = max(0, gx - r); xmax = min(self.nx - 1, gx + r)
                ymin = max(0, gy - r); ymax = min(self.ny - 1, gy + r)
                neigh_idx = idx_grid[ymin:ymax+1, xmin:xmax+1].ravel()
                neigh_mask = self.mask[neigh_idx]
                if len(neigh_idx) > 0:
                    avg_phase = float(np.mean(self.last_phase[neigh_idx]))
                    avg_voltage = float(np.mean(self.last_voltage[neigh_idx]))
                    active_frac = float(np.mean(neigh_mask.astype(float)))
                else:
                    avg_phase = 0.0; avg_voltage = 0.0; active_frac = 0.0
                base += [avg_phase, avg_voltage, active_frac]
            obs[i] = np.array(base, dtype=np.float32)
        return obs


# -------------------- Lightweight Parallel MARL wrapper (PettingZoo-like) ------------------
class PhasedArrayParallelWrapper:
    def __init__(self, env: PhasedArrayInnerEnv):
        self.env = env
        self.agents = [i for i in range(self.env.N)]
        self.action_spaces = {i: copy.deepcopy(self.env.action_space) for i in self.agents}
        self.observation_spaces = {i: copy.deepcopy(self.env.observation_space) for i in self.agents}

    def reset(self, mask: Optional[np.ndarray] = None, target_az_deg: float = 0.0, target_el_deg: float = 0.0, use_analytic_steering: bool = True):
        obs = self.env.reset(mask=mask, target_az_deg=target_az_deg, target_el_deg=target_el_deg, use_analytic_steering=use_analytic_steering)
        agent_obs = self.env.get_agent_observations()
        obs_dict = {i: agent_obs[i] for i in range(self.env.N)}
        return obs_dict

    def step(self, action_dict: Dict[int, np.ndarray], azs_deg: Optional[np.ndarray] = None, els_deg: Optional[np.ndarray] = None, quantize: bool = True, render: bool = False):
        action_vec = np.zeros(self.env.N, dtype=float)
        for i in range(self.env.N):
            if i in action_dict:
                a = action_dict[i]
                action_vec[i] = float(a) if np.isscalar(a) else float(np.asarray(a).ravel()[0])
            else:
                action_vec[i] = 0.0

        obs, reward, done, info = self.env.step(action_vec, azs_deg=azs_deg, els_deg=els_deg, quantize=quantize, render=render)
        rewards = {i: reward for i in range(self.env.N)}
        dones = {i: done for i in range(self.env.N)}
        agent_obs = self.env.get_agent_observations()
        obs_dict = {i: agent_obs[i] for i in range(self.env.N)}
        infos = {i: info for i in range(self.env.N)}
        return obs_dict, rewards, dones, infos


# ------------------------------- Demo / sanity test --------------------------------
if __name__ == '__main__':
    env = PhasedArrayInnerEnv(nx=8, ny=8, bits=6, seed=0)
    rng = np.random.default_rng(1)
    mask = np.zeros(env.N, dtype=bool)
    k = 10
    mask[rng.choice(env.N, size=k, replace=False)] = True

    wrapper = PhasedArrayParallelWrapper(env)
    obs = wrapper.reset(mask=mask, target_az_deg=30.0, target_el_deg=20.0, use_analytic_steering=True)
    print('Reset: example agent obs len:', len(obs[0]))

    action_dict = {i: 0.0 for i in range(env.N)}
    next_obs, rewards, dones, infos = wrapper.step(action_dict, render=True)
    info0 = infos[0]
    print('Sanity metrics: n_active=', info0['n_active'], 'main_gain(dB)=', db(info0['main_gain']), 'SLL(dB)=', db(info0['sll_peak']), 'beam_err_deg=', info0['beampoint_error_deg'])

    obs2 = wrapper.reset(mask=mask, target_az_deg=30.0, target_el_deg=20.0, use_analytic_steering=False)
    ran_actions = {i: float(rng.uniform(-1.0, 1.0)) for i in range(env.N)}
    obs3, rewards3, dones3, infos3 = wrapper.step(ran_actions, render=True)
    info_rand = infos3[0]
    print('Random action metrics: reward=', list(rewards3.values())[0], 'main_gain(dB)=', db(info_rand['main_gain']))

    agent_obs = env.get_agent_observations(include_neighbors=True)
    print('Agent 0 obs len:', len(agent_obs[0]), 'example slice:', agent_obs[0][:10])

    print('Demo complete')
