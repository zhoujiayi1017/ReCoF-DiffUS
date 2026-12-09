# ReCoF-DiffUS

Core implementation for **ReCoF-DiffUS: Reliability-Conditioned Frequency-Adaptive Diffusion for Structure-Preserving Ultrasound Inpainting** (MIDL 2027 submission).

Paper: https://openreview.net/forum?id=Mprv2JV9x6

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of ReCoF-DiffUS">
</p>

*Overview of ReCoF-DiffUS. (a) Mask-conditioned inputs. (b) Hierarchical observation-conditioned U-Net with nine RG-FRA modules. (c) RG-FRA applies mask-conditioned spatial gains to Haar-derived bands before residual feature fusion.*

This repository provides the implementation of the core modules described in the paper. Data, model weights, and the data loading, training, and evaluation pipelines are not included.

## Code

| Paper | File |
|---|---|
| Hierarchical observation-conditioned U-Net (Sec. 3.2, Eq. 3) | `recof_diffus/unet.py` |
| Reliability-Guided Frequency Refinement Adapter, RG-FRA (Sec. 3.3, Eqs. 4–5) | `recof_diffus/rgfra.py` |
| Ultrasound-aware restoration objectives (Sec. 3.4, Appendix C) | `recof_diffus/losses.py` |
| Observation-consistent reverse sampling (Sec. 3.5, Algorithm 1) | `recof_diffus/sampling.py` |

`guided_diffusion/` contains unmodified modules from [openai/guided-diffusion](https://github.com/openai/guided-diffusion) (diffusion process and network utilities) used by the code above.

## Interface

```python
from recof_diffus.unet import create_model
from recof_diffus.sampling import create_diffusion, observation_consistent_sample

model = create_model().eval()   # configuration of Table 4
diffusion = create_diffusion()  # T = 1000, linear schedule, x0 prediction, learned variance

# y: masked observation [N, 3, 256, 256] in [-1, 1] (withheld pixels = -1)
# mask: binary observation mask [N, 1, 256, 256] (1 = observed)
restoration = observation_consistent_sample(model, diffusion, y, mask)
```

## License

Copyright (c) 2026 The ReCoF-DiffUS Authors. All rights reserved. This code is provided solely for the peer review of the MIDL 2027 submission; no permission is granted to use, copy, modify, or distribute it without prior written permission from the authors. See [LICENSE](LICENSE).

Portions derived from openai/guided-diffusion remain under the MIT License; see [LICENSE-guided-diffusion](LICENSE-guided-diffusion).
