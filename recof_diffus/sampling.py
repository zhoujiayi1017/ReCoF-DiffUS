"""
Observation-consistent reverse sampling (Section 3.5, Algorithm 1).
"""

import torch

from guided_diffusion import gaussian_diffusion as gd
from guided_diffusion.respace import SpacedDiffusion, space_timesteps


def create_diffusion():
    """
    Linear beta schedule from 1e-4 to 0.02 over T = 1000 steps, clean-image
    (x0) prediction, and learned-range variance (Table 4; Nichol and Dhariwal,
    2021). The loss type is used only for training.
    """
    steps = 1000
    return SpacedDiffusion(
        use_timesteps=space_timesteps(steps, [steps]),
        betas=gd.get_named_beta_schedule("linear", steps),
        model_mean_type=gd.ModelMeanType.START_X,
        model_var_type=gd.ModelVarType.LEARNED_RANGE,
        loss_type=gd.LossType.RESCALED_MSE,
        rescale_timesteps=True,
    )


def posterior_sample_from_x0(diffusion, x_t, t, pred_x0, log_variance):
    """Draw from N(mu_t(x_t, x0), sigma_t^2) with the predicted (learned-range) variance."""
    mean, _, _ = diffusion.q_posterior_mean_variance(x_start=pred_x0, x_t=x_t, t=t)
    noise = torch.randn_like(x_t)
    nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))
    return mean + nonzero_mask * torch.exp(0.5 * log_variance) * noise


@torch.no_grad()
def observation_consistent_sample(
    model,
    diffusion,
    y,
    mask,
    clip_denoised=True,
    consistency_start=250,
    use_stepwise_projection=True,
):
    """
    Algorithm 1.

    :param model: denoiser taking [x_t, y, M] (7 channels) and timesteps.
    :param diffusion: diffusion process from create_diffusion().
    :param y: masked observation [N, 3, H, W] in [-1, 1] (withheld pixels = -1).
    :param mask: binary observation mask [N, 1, H, W] (1: observed).
    :param consistency_start: clean-image consistency is applied for timestep
        indices t <= consistency_start, i.e., the final 251 of 1,000 steps.
    :param use_stepwise_projection: at every step, replace the observed region
        of the reverse state by observations noised to the current timestep
        (following RePaint, without resampling jumps).
    :return: the restoration M * y + (1 - M) * u_0 (Eq. 7).
    """
    shape = y.shape
    x = torch.randn(shape, device=y.device)

    def cond_model(x_t, ts, **model_kwargs):
        return model(torch.cat([x_t, y, mask], dim=1), ts, **model_kwargs)

    for i in list(range(diffusion.num_timesteps))[::-1]:
        t = torch.tensor([i] * shape[0], device=y.device)
        out = diffusion.p_mean_variance(
            cond_model,
            x,
            t,
            clip_denoised=clip_denoised,
            model_kwargs={},
        )
        pred_x0 = out["pred_xstart"]  # clipped to [-1, 1] when clip_denoised=True
        sample = posterior_sample_from_x0(
            diffusion=diffusion,
            x_t=x,
            t=t,
            pred_x0=pred_x0,
            log_variance=out["log_variance"],
        )

        if i <= consistency_start:
            # Clean-image consistency: observed pixels of the clean-image
            # prediction are replaced by acquired values; the reverse draw
            # uses the corrected posterior mean with the unchanged predicted
            # variance. (The uncorrected draw above keeps the random number
            # stream of the experiments.)
            pred_x0 = (mask * y + (1.0 - mask) * pred_x0).clamp(-1.0, 1.0)
            sample = posterior_sample_from_x0(
                diffusion=diffusion,
                x_t=x,
                t=t,
                pred_x0=pred_x0,
                log_variance=out["log_variance"],
            )

        x = sample

        if use_stepwise_projection:
            known_noisy = diffusion.q_sample(y, t)
            x = mask * known_noisy + (1.0 - mask) * x

    return mask * y + (1.0 - mask) * x
