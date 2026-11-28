"""Location and Hydra overrides of the trained CRPS ensemble.

Set by run.sh through environment variables; the defaults are the settings of the original experiment.
  ENS_CKPT        checkpoint/<run_id>/last.ckpt of the ensemble run
  ENS_NOISE_L     noise correlation length [km] (graphs/noise_L<km>.npz)
  ENS_NOISE_CH    number of noise channels
  ENS_NOISE_GAIN  initial weight of the noise
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENS_CKPT = Path(os.environ.get("ENS_CKPT") or ROOT / "checkpoint/9e87b0291dca4071b9565adddd450c84/last.ckpt").resolve()
NOISE_MATRIX = str(ROOT / f"graphs/noise_L{os.environ.get('ENS_NOISE_L', '600')}.npz")
ENS_OVERRIDES = [f"model.noise_injector.noise_matrix={NOISE_MATRIX}",
                 f"model.noise_injector.noise_channels_dim={os.environ.get('ENS_NOISE_CH', '16')}",
                 f"model.noise_injector.init_noise_gain={os.environ.get('ENS_NOISE_GAIN', '0.5')}"]
